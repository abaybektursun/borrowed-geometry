# GAUGE — results + program adjudication (LIVING; finalized at closeout)

**Status:** IN PROGRESS. P0 (audit) + P2/P3/P4 landed and adjudicated; P1 sealed-confirmation
re-running; P5/P6 (GPU) running. Numbers are recomputed from each probe's `metrics.json` artifact in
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

**R4 (P1 GAUGE-CS — MDE) — DISCOVERY landed; SEALED re-running.** In the incoherent bases the darkness
does not lift: **random-K 0/72 cells cleared** (median gini-excess CI-lo −0.003, flat — the incoherent
floor) and **entry 0/72** (−0.008). Weak concentration appears in the **base-model SVD basis
(43/72 cleared, +0.016)** and strong concentration in the **family-consensus basis (72/72, +0.24)** —
but consensus is the family's *own* basis, so its discovery value is leakage-suspect. The frozen
detection requires **sealed-half confirmation** (the consensus basis fit on the discovery 12, the
concentration re-measured on the held-out sealed 12 — a direct out-of-sample leakage test). [SEALED
VERDICT PENDING — the decisive test of whether the shared-component signal is real.]

**R5 (P5 GAUGE-FUN).** [PENDING — GPU eval-only over the SAV pool. Range gate uses a disclosed
conservative σ_G proxy, GATE-0: S_boot unbanked; robust since the observed G spread std 0.106 on
[0.52, 0.90] dwarfs any accuracy-SE noise.]

**R6 (P6 GAUGE-DIST).** [PENDING — GPU; gemma-2b next-token-NLL edit-distance profile.]

## §11 prediction grid (filled 1:1 from artifacts; a null is a finding in the same register)

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| G0 | P0 audit | ≥1 uncovered axis (scale/coarse-graining) named | scale/coarse-graining parked §13 | ✓ |
| G1 | P1 basis scan | NO detection; base-SVD largest sub-threshold; random-K flat | discovery: random-K flat ✓, base-SVD largest sub-threshold ✓; **sealed pending** | pending |
| G2 | P1 permutation control | trips ≤1 cell | entry/random-K perm-controls flat (no trivial-concentration) | pending |
| G3 | P2 gauge fraction | H_coordinates-physical (γ inside overfit band) | γ=0 exactly, disc+sealed | ✓ |
| G4 | P2 π0-hop row | γ small there too | [not run — exploratory row] | — |
| G5 | P3 | DETECTION: reproducible small-energy outlier family above MP bulk | H_non-MP (no MP bulk); subspaces reproducible (different readout) | ✗ (framing void) |
| G6 | P4 | H_flat-family | detection-grade ultrametricity (CCC 0.90); exploratory, likely star | ✗ (caveated) |
| G7 | P5 range gate | range intact | G spread std 0.106 (intact) — proxy noise band | ✓ (proxy) |
| G8 | P5 | no metric clears ΔLOO-R² (deflation deepens) | [PENDING] | pending |
| G9 | P6 | adversarial ≪ random; NO locality premium | [PENDING] | pending |
| G10 | program tally | exactly 1 detection (P3) | [PENDING full tally] | pending |

## Emerging synthesis (hypothesis-to-kill, not yet asserted)

P1-consensus (R4 discovery), P3-reproducibility (R2), and P4-ultrametricity (R3) are plausibly **three
views of one fact: the 24-FT family shares a dominant common ΔW component/subspace** (consistent with
invariant_core). This is a unifying reading — therefore held as a *hypothesis-to-kill*, not a result.
The decisive test is **R4's sealed confirmation**: if the consensus concentration survives out-of-
sample on the sealed 12, the shared component is real (a named structure — H_instrument-bound,
partial); if it collapses, it was discovery-half leakage and the "distributed" label stands over the
incoherent/entry/gauge/spectral axes (H_intrinsic over the covered scope). The program tally (§10) and
the final H_instrument-bound vs H_intrinsic call wait on R4-sealed + R5 + R6.
