# SPECTER — result: the susceptibility operator, measured — it predicts sealed cells where energy carries zero information, its spikes are real but are not the carriers, and the extremes belong to the boundary

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**One sentence.** We computed the behavioural susceptibility operator of PaliGemma-1 directly
(matrix-free Fisher/GGN at residual sites, resolved by sequence mode and readout), and the
measurement splits the world cleanly: the operator is predictive machinery on the primary
readout at sealed grade (Δρ = +0.649 over energy, which carries literally zero rank information
on the adversarial cells) and its spikes are causally real — while the lineage's unnamed
carriers remain unnamed by it, the sequence-axis reversal is non-quadratic, and the worst case
sits a factor ~7×10² to 9×10³ above matched-energy typical, i.e. the extremes are governed by
boundary structure the quadratic form does not see.

**Status.** CONFIRMATORY where marked (sealed / pre-registered rules); DISCOVERY elsewhere.
Spec frozen at tags `specter-freeze-<arm>-2026-07-12` (all at commit `90dfba4`, spec sha256
`03c80852…`); journal `2026-07-11_specter_journal.md` (E1–E13); every number below recomputed
from its named artifact under `s3://pg-lineage-769063704696/results/specter_*`.

---

## Question

What is the measured quadratic structure of behavioural susceptibility at PG1 residual sites —
kernel, bulk, and spikes, by sequence mode and site — and does that structure (a) name the
lineage's unnamed carriers, (b) predict never-run sealed cells better than energy, (c) coincide
with the conserved core?

## Setup (one paragraph)

The object is F̄ = E[Jᵀ(diag p − ppᵀ)J] at the residual entering layers[L], L ∈ {0, 8, 14},
restricted to sequence-mode probes δ_t = env_ω(t)·v, ω ∈ {dc, sin1, sin4, white(2 sign-sets)},
per readout (blank-image wikitext mean-CE "ppl"; teacher-forced VQA-CE "vqa"), measured
matrix-free (torch.func jvp → streaming Fisher product at V≈257k → vjp; certified at Gate-0 by
a fp32 finite-difference check, max rel 8.9e-3 on the gated leg) with Lanczos m=72, full
reorthogonalization, split-half A1/A2 (12+12 items) + held-out B (12); a spike exists only if
split-half cluster-span overlap ≥ 0.7 AND held-out Rayleigh ∈ [0.5, 2]. Behavioural arms use
the house battery (VQA soft-acc dead-floor convention + n_seq=120 ppl gate, saturation-safe
readout). All GPU on ephemeral pg instances; ≈ 9.3 realized single-GPU-hours (L40S class)
across the program (per-stage gpu_seconds in every artifact — the §0 mandate).

## Results (numbered; verdicts are the FROZEN rules' outputs)

**R1 — instrument.** The operator is measurable on this stack: both differentiation paths match
a dense GGN on the D-suite; live FD wiring (fp32) max rel 8.9e-3 (ppl, gated at 1e-2); the
zero-delta injector is a bit-level no-op; ppl anchor 22.42583 vs 22.4258. One full H_dc matvec
peaks at 12.04 GiB. [results/specter_gate0]

**R2 — the exact gauge, verified at quadratic order (R-O2 key-coherent = H_theorem-verified).**
The counter-rotated post-RoPE-coherent key slice reads 2.3e-5 × bulk (ppl; 4.1e-5 vqa) — 4.6
orders below the construction-matched Haar-dc bulk at k_proj. The theorem the architecture
guarantees is recovered by the instrument end-to-end (P1 hit). [specter_o metrics: ro2]

**R3 — the radial family is NOT a kernel: the skip share is 19.6% (R-O2 radial =
H_skip-share-measured).** 0.196 × the coherence-matched tangential bulk (0.144 on vqa) — the
gauge picture is bounded at quadratic order and the skip-path share enters M4 as a measured
constant (P2 miss, informatively). [specter_o metrics: ro2]

**R4 — the ppl operator has stable extreme structure; the vqa operator does not (R-O1).**
L0/ppl: 2 (dc), 1 (sin1), 3 (sin4), 3 (white) stable spikes; top eigenvalue λ₁(H_dc) = 6.19e-5
per unit per-token energy ≈ 154× the mean direction (trace/d = 4.0e-7); spectrum participation
ratios 68–147. L0/vqa: ZERO stable spikes in any mode (split-half top values disagree ~4×; PR
collapses to 7.3–8.9) → H_field on the vqa metric: it is item-conditional. [specter_o]

**R5 — the depth map: spikes live at the ends, and L14's are band-1 objects.** L8 has NO stable
spike in any mode with near-flat ladders (PR 498–980 ppl) despite 2.4× L0's trace; L14 recovers
stable spikes (3 at dc, λ₁ = 6.6e-6). In the census (R-C4), all 5 identified probes are L14
spikes identifying with the **band-1 projector** of Σ (overlaps 0.29–0.43 = 3.0–4.5× the
matched-rank Haar p95) while unaligned with u_dc (≤ 0.072); every L0 spike is NEW structure
(zero identifications against {U_unt, U_wr, v₁, e₁, mean dir, γ dir, W_k/W_v rowspaces,
dormant gates, band projectors, B*-union, task footprint}). [specter_o_l8l14; specter_c]

**R6 — the MDE kills the carrier claim (R-C1 = H_spike-not-carrier).** u_dc — a stable,
held-out-generalizing spike — does not order the banked coherent-draw damage spread:
τ_ppl = 0.200 (6 unique vectors, exact p = 0.360), τ_vqa = −0.087 (9 draws, exact p = 0.660);
span guard passed (banked span ratio 63.0× — the critic caught an earlier prose value of 15.8×,
which was the benign-level-only span). Favourite #1 dead at its pre-named killer (P4 miss).
[specter_c]

**R7 — the S3 reversal is wholly non-quadratic (R-C2 = H_reversal-nonquadratic).** band1
white/dc per-direction ratio 0.56 (the quadratic account required ≥ 30×); band4 dc/white 2.54
(< 3). A clean bound on every quadratic account of the sequence axis (P5 miss). [specter_c]

**R8 — the coherence dial misses at both sites (R-C3 = H_dial-miss).** R = tr(H_dc)/tr(H_white)
= 2.51 (L0) and 1.42 (L14) vs behavioural ratios 1.30 and 0.98 (recomputed from the parents on
log(1+Δppl)): the quadratic dial OVER-predicts coherent damage at both sites (P6 miss; the
non-quadratic transport damps coherence behaviourally). [specter_c; parents recomputed]

**R9 — the spikes are causally real and quadratically lawless (R-S1 as frozen).** 5/8 promoted
spikes behaviourally real on ppl at the matched-energy adjudication rung: the five real rows
read log(1+Δppl) ∈ [37.7, 688] against Bingham em-null bands ≤ 1.003 and rotated controls
≤ 1.27 (P9 hit; the full 8-row damage range is [4.8, 1182]). r_quad = 0 for 7/8 under the
frozen 2×-band rule (spike7: 0.05; P10 hit): the measured/predicted ratio at the CALIBRATED
rungs spans 0.5×–400× across spikes — spikes 4 and 6 exceed their own quadratic predictions by
2+ orders while spikes 0 and 7 land at or below theirs — the quadratic-validity radius is
strongly spike-dependent and below the smallest sampled rung for 7 of 8. Saturation at the
inherited 0.05·rms grid rung is real but also spike-dependent: spikes 2/4/6 read mean NLL
799–972 there (dead model), spike0 reads 37.3. (Run 1 crashed with exp-overflow — mean NLL
> 709 — on an early inherited-grid cell before its log line printed; the E6 journal
over-attributed the crash to spike0/+0.05 specifically, corrected in E14.) Caveats, reported
not re-ruled: the three ppl "not-direction-specific" rows fire on the strict
rotated-inside-band clause against a 4-draw band while two of the three carry spike/rotated
damage ratios of 1.3–2.2×10³ (the third, spike7, is 3.8×); and the banked s_family BH emission
is defective — its normal-approximation p-values underflowed to exactly 0 and the parent
bh_pass boundary voids such families (E11's convention repair post-dates this arm); the R-S1
verdicts do not depend on that family, and BH at q = 0.10 over 16 p-values each ≤ 1e-16 passes
at any positive floor. [specter_s]

**R10 — the worst case is boundary-dominated at G ≈ 7×10²–9×10³ (R-H1 = H_boundary-dominated;
witnesses banked).** Projected ascent at fixed per-token energy finds directions whose
standard-battery damage (the number of record) is 1388–1603 log-units vs matched-energy
Bingham-typical 0.15–1.97 (G ∈ [745, 9033]) and 171–512× their own quadratic predictions
(P11 hit). The exceptional set is constructive: witness_directions.pt. [specter_h]

**R11 — conservation is not curvature-positioned; the WRITES are (R-K1 = H_core-generic).**
U_unt's stiffness quantile q̄ = 0.601 vs matched-rank Haar band [0.459, 0.541] — significantly
above (p ≈ 0.001) but nowhere near the top quartile the stiff-core hypothesis required
(favourite #2 dead; P8 miss; p = 0.001 by the (c+1)/(n+1) convention). The inversion: the
consensus WRITE subspaces are strongly stiff
(U_wr o_proj q̄ = 0.802, down_proj 0.750, both BH-pass at p = 0.001); task footprint (0.397)
and v₁ (0.916 in its wide rank-1 band, p = 0.16) generic. Instrument result: K-FAC's Kronecker
independence FAILS here (fidelity ρ = 0.103 vs direct weight-GGN products → the pre-specified
direct-subsample de-scope); the spectral completion itself validates (ρ = 0.927 vs direct
quadforms). [specter_k]

**R12 — SEALED (CONFIRMATORY): the operator predicts; energy does not (R-M1 ppl =
H_operator-predicts).** On 20 valid never-run cells selected adversarially to maximize
|M4 − M0| rank disagreement (1 VOID from the registered 30; sealed half touched once):
Δρ = +0.649, 10k-bootstrap CI [+0.341, +0.802], ρ_M4 = 0.649 (perm p = 0.0013, BH-pass),
ρ_M0 = 0.000 — M0's predictions are CONSTANT on the scored set, on both readout links (the
scored set spans both grammar amplitudes — 17 cells at 0.1, 3 at 0.2, a 4× energy spread — and
the isotone energy link assigns the two levels one pooled value: within the guard-clean corpus
this entire energy range sits inside a single effective level set of the energy law), so the energy law carries zero
rank information where the measured operator orders the cells at ρ = 0.65 (P12 hit). The vqa
leg lands H_neither (ρ_M4 = 0.267, p = 0.120, BH-fail) — the vqa anomaly set, consistent with
R4's H_field. M4 has zero fitted directional parameters: every directional claim in it is a
measurement. [specter_m_fit v2 freeze; specter_m_sealed rows; specter_m_unblind statistics]

**R13 — the R10 invariant does not extend; λ₁-dominance is the responsible feature; and a
common sublinear whitening law fits all sites (Arm B, curiosity slice).** Under the frozen
convention (rank-25 level-set energy dispersion), the 18-layer family does NOT collapse
(pairwise max|Δ| = 0.172 on L4–17; tol 0.05; P13 miss with the deviation at the TOP of the
stack: L17 vs L14 = 0.116, L0 vs L14 = 0.040). The hybrid-spectrum swap names the feature:
moving λ₁ alone from L14 into L17 cuts the deviation 0.116 → 0.049. Whitening: F̄ ≈ Σ^β with
β = 0.797 [0.66, 1.08] (L0), 0.638 [0.45, 1.29] (L8), 0.834 [0.67, 1.31] (L14) — the CIs
overlap on a common sublinear exponent ≈ 3/4 (P14 miss, positively). [specter_b]

**Instrument results (each caught by a fail-loud gate, fixed, and replayed):** the KL
finite-difference at bf16 carries an additive rounding floor (~1e-3/token) that exceeds the
quadratic signal ~25× at probe amplitudes — wiring must be certified at fp32 (E3b–E3d); an
obliterated model is a MEASUREMENT (mean-NLL readout; log(1+Δppl) → nll exactly for nll ≥ 30),
not an exception (E6); a 1-D isotone link calibrated on a corpus containing saturated cells is
degenerate — the frozen guard-clean rule has teeth (E8); a constant predictor is a reachable
corner of rank statistics (ρ := 0, E13); `atlas_fit.bh_pass` voids families containing exact
p = 0 (use (c+1)/(n+1); E11).

## The prediction grid (P1–P14, filled 1:1; misses are information)

| # | prediction (credence) | outcome |
|---|---|---|
| P1 | key-coherent ≤ 1e-3×bulk (high) | **HIT** (2.3e-5) |
| P2 | radial ≤ 0.05×bulk (med-high) | MISS — 0.196, the skip share is real and measured |
| P3 | ≥1 stable spike at (L0,dc,ppl); d_eff(H_dc) ≤ 3 (med-high) | half-HIT — 2 stable spikes; PR = 147 (≫3) |
| P4 | C-1 carrier named (med; favourite #1) | **MISS — killed** (τ 0.20 / −0.09) |
| P5 | R-C2 both sides reproduce (med) | MISS — wholly non-quadratic |
| P6 | R-C3 both sites within ±0.4 (low-med) | MISS — both miss, dial over-predicts |
| P7 | u_dc ~ mean/γ; ≥1 spike ~ U_unt (low-med) | MISS — L0 spikes are NEW; L14 spikes are band-1 |
| P8 | H_core-stiff (med-low; favourite #2) | **MISS — H_core-generic** (weak enrichment only) |
| P9 | ≥5/8 spikes behaviourally real (med) | **HIT** (5/8 ppl) |
| P10 | r_quad < 0.2·rms majority (med-high) | HIT, for a stronger reason (r_quad ≈ 0) |
| P11 | G > 2, H_boundary-dominated (med) | **HIT** (G up to 9033) |
| P12 | Δρ CI-lo > 0, ρ_M4 ≥ 0.6 (med) | **HIT** (Δρ +0.649 [0.341, 0.802], ρ_M4 0.649) |
| P13 | collapse 4–17; peel ≤ 3 (med-high) | MISS — no collapse; deviation at the TOP |
| P14 | no single whitening exponent (med) | MISS — a common β ≈ 3/4 fits all sites |

## What we do not know

1. Why the coherent-draw damage spread (the banked 110×) is ordered by NEITHER u_dc nor energy —
   the alternative-regressor reading (top-8 subspace energy) is banked but unadjudicated; the
   spread's carrier remains unnamed (now with two more exclusions).
2. What the L0 spikes ARE — they identify with nothing named; the eigvec bank ships as the
   successor's starting material.
3. Whether the boundary structure Arm H constructs (witnesses banked) is low-dimensional,
   layer-local, or shared with the spike set — G ≈ 10³⁻⁴ says it dominates; nothing yet says
   what it is.
4. Whether M4's sealed win generalizes off-L0 or to per-item (vqa-style) readouts — the vqa leg
   is H_neither and the vqa operator is item-conditional; the per-item operator (token-field)
   is the pre-specified successor object there.
5. Why fine-tuning WRITES into stiff directions while its conserved core is barely enriched —
   measured here, mechanism not.

## Caveats (after the claims, in one place)

One model (PG1); operator claims are batch-averaged quadratic statements at three sites from
12+12-item halves; the vqa FD rows are reported at their measured composite floor (max 0.124),
gated on the ppl leg; Arm S's "not-direction-specific" rows ride a 4-draw null band; the sealed
adjudication uses the disclosed ρ(all-tied) := 0 domain completion (M0 constant on the
scored set — itself a finding about energy's flatness there); Arm K reports at the
direct-subsample scope (K-FAC gate failed at ρ = 0.103); Arm B's convention is NOT ATLAS-R10's
(rank-25 level-set dispersion vs their two-site statistic) — R13 bounds our convention only;
Arm H's G is a lower bound on the worst case by construction. The E6/E8/E13 instrument
completions were decided pre-unblind for their arms and are journaled with dates.

## Provenance

Critic fold: an independent artifact-vs-doc verification ran before belief (journal E14); its
10 findings are folded above (R6 span 63.0×, R9 rewritten from the artifact rows, R10/header
G-range 7×10²–9×10³, u_dc alignment ≤ 0.072, 4.6 orders in R2, the S-family BH defect
disclosed, K's corrected family confirmed on S3). Cosmetic: specter_m_fit v2's metrics object
string still reads "…_v1"; its `corpus_excluded` field (40 guard-dirty cells) identifies it as
the post-E8 v2 refit.

Freeze: tags `specter-freeze-{gate0,o,c,k,s,h,m_fit,m_sealed,b}-2026-07-12` @ `90dfba4`;
spec sha256 `03c80852712898e691ad62a0cfe2831e13a10122964d724f3adc5159f8bab75b`; D-suite 21/21
green (results/specter_dryrun). Artifacts: results/specter_{gate0,o,o_l8l14,c,k,s,h,m_fit,
m_sealed,m_unblind,b,figures} — each with per-stage gpu_seconds, controls, per-comparison
p-values, and the operator/library/witness banks (content-hashed). Base: PG1
`google/paligemma-3b-pt-224` @ the invcore-FUNC pinned sha, eager, bf16 (fp32 for the FD
certification). Compute: ≈ 9.3 realized single-GPU hours (L40S class; ≈ 5 H100-h-equivalent)
+ r7i CPU jobs — under the ≈ 40 H100-h budget; the protected curiosity slice (Arm B +
whitening) ran in full.

*Figures: `results/specter_figures/out/` (F-O1…F-G1, null overlays, provenance footers);
regenerated post-critic if any verdict-adjacent number moves.*
