# GAUGE — results + program adjudication (LIVING; finalized at closeout)

**Status:** COMPLETE — all 6 probes (P0–P6) landed and adjudicated; program tally + §11 grid filled.
Numbers are recomputed from each probe's `metrics.json` artifact in
`s3://pg-lineage-769063704696/results/gauge_{full,cs_sealed,dist,fun}/out/`; never quoted from prose.
Frozen at `cd96496` (P1–P4) / re-freeze `gauge-cs-freeze2-2026-07-05` (cs sealed); attention scope
(q/k/v/o) for the weight-space probes; 24-FT roster, deterministic 12/12 split. Caveats follow each
claim; nulls are reported in the same register as positives.

## Numbered results (Allen-Zhu register: quotable, one claim each)

**R1 (P2 GAUGE-FIX — H_coordinates-physical).** Aligning each fine-tune to PG1 over the exact Gemma-1
symmetry group (GQA head permutations + RMSNorm↔matrix positive-scale transfers; MLP-hidden UNALIGNED
by budget cap, §5.4) removes **γ_attn = 0.0** of ‖ΔW‖² — on the discovery 12 **and** the sealed 12,
with the overfit-null half-width δ_GF = 0.0. *The fine-tunes carry no architecture-gauge component:
ΔW is entirely physical change, and every prior ‖ΔW‖-based read in the program is validated against
the gauge confound.* Caveat: attention+norm scope; the 16384-wide MLP-hidden permutation is a
disclosed staged extension. **Matches prediction G3.**

**R2 (P3 GAUGE-RMT — H_non-MP, not a noise pile).** The Marchenko–Pastur bulk fit is **rejected on
100% of discovery cells** (KS beyond the permutation-calibrated bound) → the frozen fit-quality gate
fires **abort-to-descriptive**: the ΔW singular spectra are *not* an MP noise-pile-plus-outliers, so
the bulk/outlier decomposition is not interpreted. *"Full-rank" (W1) is not "noise bulk + a few
signal directions" — the whole spectrum is structured.* **However**, the top-singular-subspace
**reproducibility beats the Haar floor** (left-overlap 0.23–0.46 vs p95 0.18–0.30 across the promoted
q/o/k rows) — the dominant ΔW directions are shared across fine-tunes more than chance. Caveat: the
MP framing of prediction **G5 does not apply** (no MP bulk to host outliers); the reproducibility is a
*different* readout than G5's "outlier family above a bulk."

**R3 (P4 GAUGE-TREE — detection-grade ultrametricity, exploratory-strong, likely shared-component).**
The 24-FT pairwise-distance geometry is more tree-like than matched nulls: pooled **CCC = 0.904**,
beating the matched-Gaussian-cloud null (δ_UM = 0.717, ≈5σ above the cloud mean) and the
label-permutation null (0.130); the excess persists within the largest task cluster. *The fine-tune
family is hierarchically organized beyond a matched cloud* — but three load-bearing caveats gate the
reading: (i) **single-shot n = 24** (no confirmation half; exploratory-strong by design); (ii) the
task-cluster control is **near-useless** (23/24 FTs share the `near` label — one `distant`), so
H_task-cluster-trivial is *not* adjudicated; (iii) the **triple statistic ≈ 0.0016** (near-perfect
ultrametric) + the shared-base context point to a **star topology from a dominant shared ΔW
component** — trivially ultrametric — rather than a rich hierarchy. **Contradicts prediction G6
(H_flat-family)** on the letter, but the mechanism is most parsimoniously the same shared component
R2 and (pending) R4 detect, not a genuine tree. Scrutinized *harder* precisely because it is elegant.

**R4 (P1 GAUGE-CS — the MDE) — LANDED (discovery + sealed).** The MDE's own question — *is ΔW sparse
in an INCOHERENT basis the energy instruments missed?* — is answered **NO**: the incoherent probes
(**random-K 0/72 cleared, median gini-excess −0.003**) and the neuron/**entry basis (0/72, −0.008**)
are FLAT. *There is no basis-hidden sparsity in an incoherent basis; "distributed" survives the
compressed-sensing incoherence test.* **Matches prediction G1.** Weak concentration exists in the
base-model SVD basis (45/72, +0.016; not promoted → sealed-untested).

**BUT a real shared structure IS confirmed out-of-sample.** The family-**consensus** basis concentrates
strongly (72/72 discovery, +0.24) AND **survives the sealed leakage test**: on the held-out sealed 12
FTs the consensus Gini-excess is **+0.15…+0.26 (p=0.000)** with the secondary participation-ratio
excess hugely **negative** (~−10⁵…−10⁶) — *both statistics agree, out-of-sample, that the sealed
fine-tunes concentrate in the discovery-derived consensus directions*. This is **not** discovery-half
leakage: the family shares a coherent set of ΔW directions (the "shared component" R2's reproducible
subspaces and R3's ultrametricity also see). **Caveat — this is NOT the MDE's "hidden basis":** the
consensus basis is the family's own ENERGY basis (energy-coherent, already visible to
invariant_core), so a detection there re-confirms a known shared-energy structure; it does not reveal
a structure hidden from the energy instruments (which is what H_hidden-basis means). The incoherent
axis stays dark (random-K flat), so the MDE verdict **H_no-hidden-basis** is robust independent of
the consensus reading.

**Disclosed instrument bug (caught + corrected, does not move the MDE conclusion).** The sealed
job's secondary-agreement check was coded `PR-excess > 0`, but concentration RAISES Gini and LOWERS
the participation ratio (they anti-correlate), so the check was **degenerate** — it could never fire
for any real concentration, mechanically yielding 0 detections. The banked sealed **excesses are
unchanged**; re-adjudicating them with the corrected rule (PR-excess ci_hi < 0) makes the 3 consensus
cells detections — but see the caveat above: they are the shared-**energy**-basis, not a hidden
incoherent basis. Fixed in code (commit); the science (the banked Gini/PR excesses) is untouched.

**R5 (P5 GAUGE-FUN — H_deflation-deepens).** The correctly-typed function-space attack on the RELAW
deflation FAILS. Over the 15-unit SAV pool, all four frozen menu metrics show large *apparent*
ΔLOO-R²(M | R_dist) — **D_KL +0.70, D_rep +1.03, D_fisher +2.18, D_ntk +2.13** (perm-p 0.002–0.042,
all BH-pass at q=0.10) — but **none is LOO-stable** (dropping a single fine-tune flips the sign), so
by the frozen RELAW law-verdict (perm-p<.05 ∧ FDR ∧ lift>0 ∧ **LOO-stable**) **all four fail**. The
apparent power is single-unit-driven overfitting at n=15, not a law. The range gate does **not** fire
(SNR = std(G) 0.109 / σ_G 0.030 = 3.65, range intact) so the verdict is meaningful — G was powered.
*Reachability is not cheaply predictable in EITHER weight-space (RELAW) or function-space (here): the
practical reuse-triage leg stays closed, now with a wider certificate spanning both spaces.* Caveats:
n=15 LOO is fragile (that fragility IS the finding — no stable law survives it); σ_G is a disclosed
conservative proxy (S_boot unbanked, GATE-0) but the range conclusion is robust (SNR 3.65 ≫ 1); the
probe stream is the banked one (prompt_sha asserted). **Matches G8** — the row the author most wanted
to be wrong about, and was not.

**R6 (P6 GAUGE-DIST — H_no-premium).** The minimal function-changing edit is strongly
**direction-specific but not locality-specific**. Adversarial ε* is far below random ε* at every
support (ε*_adv/ε*_rand = 0.005 single-matrix, 0.022 single-layer, 0.001 band3, 0.004 global) — the
function collapses under a tiny *targeted* edit but resists a random one, replicating the program's
direction-specificity in the edit-norm currency. But the **locality premium** π(S)=ε*_adv(S)/ε*_adv
(global) is **not** robust: only single_layer (π≈44.8) is 3-seed-consistent; single_matrix (π≈7.7)
and band3 (π≈1.0) are not — 1 of 3 localized supports, below the frozen ≥2 rule → **no premium
detected**. *Un-editability is not a locality phenomenon; the QEC / "locality premium" frame is
retired from the vocabulary (a real pruning of the theory space).* **Matches G9.** Caveats: gemma-2b
bf16 forward floors sub-bf16 edits (a resolution limit on small ε*, disclosed); single model / this
stream; single_layer's lone (seed-consistent) premium is a texture the ≥2 rule correctly does not
promote.

## §10 program tally + the H_instrument-bound vs H_intrinsic call

**Detection count over P1, P2, P3, P5, P6 = 0** structures *hidden from the current instruments*
(P4 is exploratory-strong by design, excluded from the tally). P2/P3/P5/P6 are outright nulls
(coordinates-physical / non-MP / deflation-deepens / no-premium). P1's consensus cells *do* fire the
frozen detection rule (corrected), and P3/P4 corroborate them — but all three name the **same
shared, energy-coherent component that invariant_core already sees**, i.e. *not* "something no
current instrument could see by construction" (the §1 bar for H_instrument-bound). So:

**→ H_intrinsic over the covered scope.** The weight-space "distributed / full-rank / entangled"
reading is a property of the object, not of the instruments, across every larger-invariance axis we
could probe: basis-incoherence (P1 random-K flat), the neuron/entry basis (flat), the exact
architecture gauge (P2 γ=0), spectral bulk/outlier (P3 non-MP, no reproducible outlier family beyond
the shared top directions), hierarchical family geometry (P4 — tree-like only as a star around the
shared component), the correctly-typed function-space rulers (P5 no stable predictor), and edit
locality (P6 no premium). The one real structure — a shared, low-index, heavy-tailed **energy**
component the family moves along — is confirmed out-of-sample (P1-sealed) but is energy-coherent and
already instrument-visible. **Net:** the residual labels are re-issued as *measured properties with a
named coverage list*, upgrading every prior "distributed" verdict from "our tools saw nothing" to
"tools with invariance groups {incoherence, entry, architecture-gauge, RMT bulk/outlier, ultrametric
geometry, function-space divergence, edit-locality} see nothing hidden" — the materially stronger,
honestly-scoped claim §1 sought. No GAUGE output is asserted at the predictive∧novel∧practical bar
(the program is explore-arm by construction); the certificate de-funds weight-space basis-hunting and
keeps function-space / replacement interventions as the frontier.

## §11 prediction grid (filled 1:1 from artifacts; a null is a finding in the same register)

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| G0 | P0 audit | ≥1 uncovered axis (scale/coarse-graining) named | scale/coarse-graining parked §13 | ✓ |
| G1 | P1 basis scan | NO hidden(incoherent) basis; base-SVD largest sub-threshold; random-K flat | random-K + entry FLAT ✓; base-SVD largest of the model-external classes ✓; consensus (energy basis) concentrates + survives sealed | ✓ (incoherent axis) |
| G2 | P1 permutation control | trips ≤1 cell (heavy-tail texture) | entry/random-K flat → no trivial-concentration triggered | ✓ |
| G3 | P2 gauge fraction | H_coordinates-physical (γ inside overfit band) | γ=0 exactly, disc+sealed | ✓ |
| G4 | P2 π0-hop row | γ small there too | [not run — exploratory row] | — |
| G5 | P3 | DETECTION: reproducible small-energy outlier family above MP bulk | H_non-MP (no MP bulk); subspaces reproducible (different readout) | ✗ (framing void) |
| G6 | P4 | H_flat-family | detection-grade ultrametricity (CCC 0.90); exploratory, likely star | ✗ (caveated) |
| G7 | P5 range gate | range intact | SNR 3.65 (intact); disclosed σ_G proxy | ✓ (proxy) |
| G8 | P5 | no metric clears ΔLOO-R² (deflation deepens) | all 4 metrics loo-UNSTABLE → H_deflation-deepens | ✓ |
| G9 | P6 | adversarial ≪ random; NO locality premium | adv/rand 0.001–0.02 ✓; premium 1/3 supports → no premium ✓ | ✓ |
| G10 | program tally | exactly 1 detection (P3) | 0 hidden-structure detections (P3 = H_non-MP, not the predicted MP-outlier) | ✗ |

## Emerging synthesis (hypothesis-to-kill, not yet asserted)

P1-consensus (R4), P3-reproducibility (R2), and P4-ultrametricity (R3) are **three views of one
fact: the 24-FT family shares a dominant common ΔW component/subspace** — and R4's **sealed
confirmation settles it: the shared component is REAL** (the held-out sealed FTs concentrate in the
discovery-derived consensus directions out-of-sample, p=0.000, both statistics agreeing). It is not
leakage.

But this does **not** flip the program to H_instrument-bound, and the creed's premature-unification
alarm is the reason to state it carefully: the shared component lives in the family's own **energy**
basis — it is exactly what invariant_core (a *current* instrument) already sees, and what P4's
near-zero triple statistic flags as a **star topology** (one shared direction), not a rich hidden
structure. No larger-invariance probe found a structure *hidden from the energy instruments*: the
incoherent bases are flat (R4 random-K), the architecture gauge is null (R1), and the spectrum is
non-MP with no reproducible outlier family beyond the shared top directions (R2). So over the covered
axes — basis-incoherence, entry, architecture-gauge, spectral bulk/outlier, hierarchical geometry —
the weight-space "distributed / full-rank" reading is a **property of the object**, refined to: *the
distribution is heavy-tailed and organized around one shared low-index component, but that component
is energy-coherent and already instrument-visible; nothing is hidden in the incoherent/gauge/outlier
directions.* Program tally + the H_instrument-bound-vs-H_intrinsic call for the weight-space arm =
**H_intrinsic over the covered scope**; the function-space (R5) and edit-locality (R6) legs are still
out and can still move the tally.
