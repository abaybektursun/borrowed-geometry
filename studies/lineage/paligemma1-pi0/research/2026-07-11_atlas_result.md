# ATLAS — results: the exact symmetries verify, the max-ent and boundary hypotheses die, and
# per-token energy survives its adversarial kill-test as the predictive law

**Status:** COMPLETE. Every arm landed; every number below is recomputed from its `metrics.json`
and cited inline. Spec `2026-07-10_atlas_spec.md` (+ §0.5.1 amendments AM-1..6); journal
`2026-07-10_atlas_journal.md` (E0–E13); branch `science/atlas`, based on `science/bispec`
@ `96de843`. Freeze tags `atlas-freeze-{gate0,d0}-2026-07-10` @ `e6c7257b`,
`atlas-freeze-{t,b,w,x,m-fit,m-sealed}-2026-07-10` @ `530d07cc` (T/B/W/X/M tagged only after
Gate-0d certified the RoPE convention, per AM-4). Spec sha256 `0e2a439ce0de…` asserted by every
driver against the manifest shipped in its own code tarball.

Model: PaliGemma-1 (`google/paligemma-3b-pt-224`, 18 L, d = 2048, MQA num_kv_heads = 1,
head_dim = 256, rope_θ = 10⁴), **eager**, sha `35e4f464…` (invcore-FUNC pin, re-asserted at
Gate-0). Primary site: the residual entering `layers[0]`; L14/L8 where stated. Readouts:
blank-image wikitext Δppl at n_seq = 120 scored as log(1+Δppl) (primary), VQA soft-acc effect on
the dead-floor convention (secondary). Items re-salted `atlas|` (1168 reassigned vs `bispec|`;
sealed half touched by exactly one job). Realized compute: ≈ 6–8 L40S instance-hours (estimated
from artifact upload spans; per-stage GPU-h logging was not implemented — disclosed) +
≈ 1.5 CPU-instance-hours across 12 result prefixes — far under the ≈ 46 H100-h budget; the arms
are capture/eval-dominated, not train-dominated.

---

## Question

Is behavioural susceptibility at a PG1 residual site organized by the architecture's exact
symmetries composed with one estimable quadratic form — and is that composite object *predictive*
of perturbation cells that have never been run?

Three program-level hypotheses made opposite predictions on one sealed readout (Δρ, §2 of the
spec): **H_gauge** (symmetries + banded metric predict better than energy), **H_energy** (the
REGRAIN-R1b incumbent: per-token energy is sufficient at this grain), **H_local** (nothing
transfers).

## Answer, in one paragraph

The symmetries are real — two of them verify LIVE as exact invariances (Results 1, 2), and the
transport connection they imply closes 95 % of a previously-measured identity gap (Result 3). But
composing them with a banded quadratic metric does **not** buy sealed predictive power: on 20
never-run cells **chosen adversarially to maximize the gauge model's disagreement with
energy-only**, the energy model ranks damage at ρ_S = 0.70 while the gauge-quotient model reads
0.18 (Δρ = −0.52, CI [−0.99, −0.09]) — **`H_energy-sufficient`**, the strongest form of the
energy law this lineage has measured (Result 7). The informative failure is *where* the gauge
model loses: banked band-grain sensitivities do not distribute over the band's interior energy
shells (Result 8). Two proposed mechanisms — the one-sided boundary as ⟨δ̄,v₁⟩₊ and its
dormant-gate substrate — are refuted cleanly (Results 5, 6), and the coherence transport factor
turns out to be neither √n_eff nor a site constant across depth while being pooling-ordered
within a site (Result 4).

---

## Results

**R1 — The RMSNorm radial gauge is load-bearing at the residual site, with a sign-asymmetric
boundary at large inward amplitude.** (`results/atlas_t/out/metrics.json`, F-T1.)
Radial-outward injection (δ_t = +ε√d·rms·x̂_t, per-token norm matched exactly to every twin) is
inert at EVERY amplitude probed: Δppl = −0.23/−0.26/**+0.21** at ε = 0.1/0.2/0.4, while the
coherence-matched tangential twin (AM-6) does +0.25…+6.8 Δppl at ε ≤ 0.2 and saturates (+21…+649)
at 0.4. Radial-INWARD tracks outward at ε ≤ 0.2 (+0.44/+0.88) and obliterates at ε = 0.4
(Δppl ~10¹⁶⁵): at ε√d·rms above a token's norm the injection *inverts the token's direction* —
a boundary the gauge says nothing about, carried by norm shrinkage, never by growth. The frozen
R-T1 verdict of record is `VOID-no-range` — its range guard measured the tangential draws'
direction-spread (1.37→6.83 Δppl, the Arm-K spread phenomenon) as "seed noise" and missed its own
3× floor by 0.02. Both readings are reported under the no-swap discipline; the disclosed second
reading (ratio 0.100/0.115 at ε = 0.1/0.2 against every-tangential-draw > every-radial-cell) sits
in the pre-registered `H_radial-gauge` region.

**R2 — The softmax key gauge is exact on the live forward.** (Same artifact; theorem check
designed to be able to fail.) A coherent post-RoPE key shift — injected exactly, as the
counter-rotated pre-RoPE vector, licensed by Gate-0d's convention certification (attention-pattern
reproduction max err 0.0158 < 0.02; cos-table exact at bf16 ULP) — moves the readout by ≈ 0
(|Δppl| ≤ 0.05, within V-channel seed noise). The RoPE frequency ladder is `H_graded`
(ρ_S(ω, damage) = 0.408): damage rises with ω as the live-energy fraction ε²(1−retention²)
predicts, but not monotonically enough for the zero-parameter Dirichlet curve to clear the frozen
0.8 bar. Caveat after the claim: at the channel amplitude (κ = 0.2·rms_ch) K and Q sit within
±0.01 Δppl of zero and V's three seeds read +0.14/+0.32/−0.05 — inside its own seed band — so
the K/V/Q ordering (V ≥ Q > K) is a no-range observation; only the K ≈ 0 theorem check is
load-bearing at this amplitude.

**R3 — Interventions transport by conjugation: 95.4 % of the V1r identity gap closes.**
(`results/atlas_x/out/metrics.json`, F-X1; grid P10 HIT.) The V1r event reproduces exactly
(frame-carry gap 0.35503 live vs 0.35503 banked; native pos-corr 0.1173, baseline 0.9329). The
closed-form constrained-least-squares carry through the RMSNorm Jacobian
(Δ = argmin_{Δ⊥x̂}‖J(x)Δ + UUᵀφ(x)‖, two Newton steps) lands at pos-corr 0.1009 —
**gap 0.0163 ≤ 0.10, closure 0.954** — while removing span(U) at the post-norm point to 7×10⁻⁴
energy and costing +123 Δppl where the frame deletion cost +95 337. The per-token off-manifold
residual (0.13 mean relative) is disclosed: (I−P)φ(x) leaves the RMSNorm image manifold, so the
carry reaches its projection, and that sufficed. Every "carry a named subspace to another site"
move in this lineage now has a licensed transport operator.

**R4 — The coherence transport factor is not √n_eff and not a site constant; within a site it is
pooling-ordered.** (F-T4; grid P4 MISS, P5 HIT.) With n_eff(L14) = 2.30 measured and both
predictions journaled *before* any L14 cell ran (§9.3): the L14 shared-vs-per-token rank-128
removal ratio is **0.981** (window-bootstrap CI 0.965–0.998), excluding both √n_eff = 1.517 and
the L0 sealed constant 2.028 — the coherence premium vanishes at L14. Yet within L0 the
per-window shared-minus-iid gap is ordered by the window's own n_eff (ρ_S = 0.283, permutation
p = 0.0011, n = 120; AM-2's statistic — the spec's 3-tercile ordering test had minimum attainable
p = 1/6 and could not fire). What sets the cross-site factor is the named open question.

**R5 — The one-sided boundary is not ⟨δ̄,v₁⟩₊ on the banked draws.** (`results/atlas_d0`,
F-B1; grid P6 MISS; zero forwards.) All nine banked fully-coherent draws (AM-3; regenerated from
the seed formula and verified against the banked realized-R² to <10⁻⁶ on the parent's own fp64
row path) land with ⟨δ̄,v₁⟩₊ = 0 — every draw is on the boundary's dead side — so the boundary
term cannot carry Arm K's 110× spread; |⟨δ̄,e₁⟩| does not order it either (τ = −0.15). The
spread's carrier is outside both candidate directions; the residual decomposition is banked for
the successor. Two evidence-scope disclosures: the nine pairs are effectively SIX on the ppl
readout (the three sealed-pass rows re-measure the same wikitext windows and are bit-identical
to their discovery-mid twins — AM-3's "independent measurements" holds only on the VQA readout);
and a parent inconsistency is documented — `bispec_k`'s hook injected the fp32 draw of each seed
while its realized-R² row used the fp64 draw, Δr² up to 8.5×10⁻³ (mid draw 2; benign max
2.1×10⁻³).

**R6 — The dormant-gate reservoir exists, v₁ flips it, and it is NOT the boundary's substrate.**
(`results/atlas_b/out/metrics.json`, F-B2; grid P7 MISS.) Census over the full eval set
(54 280 rows/layer): **450/96/27/109** strictly-dormant GeGLU gates at L0–L3, of which
**125/12/6/10 flip under +3σ₁·v₁** (the VOIDed 13 008-row run-1 census read 947/…/372/… —
a smaller census sees fewer positives and over-counts "dormant"; run-1 numbers are audit-only).
Capping the flipped population at zero — identity-at-α=0 exact (dev 0.000) after the
pre-specified census repair, random-clamp control ≈ 0.04 — recovers only **0.107** of the
collapse: `H_elsewhere`. The substrate hypothesis is refuted by the clamp built to confirm it;
the reservoir map is the deliverable.

**R7 — THE HEADLINE. Energy-only survives 20 adversarially-chosen never-run cells; the gauge
metric does not add predictive power at this grain.** (`results/atlas_m_sealed/out/metrics.json`,
F-M1; grid P12 MISS on the author's favourite.) All four models frozen
(`m_freeze.json` sha256 `a053151b…`) with per-cell numeric predictions before any sealed forward;
selection maximized |M2−M0| under coverage caps; 21 cells run once on the sealed half, 1 VOID
replaced, 20 scored. ppl readout: **ρ_S(M0) = 0.695, ρ_S(M1) = 0.161, ρ_S(M2) = 0.179,
ρ_S(M3) = 0.179; Δρ(M2−M0) = −0.517, 10k pair-bootstrap CI [−0.994, −0.090] →
`H_energy-sufficient`.** VQA readout: `H_neither` (ρ 0.24/0.29) — at these amplitudes the sealed
VQA effects sit near the readout's floor (intact 0.575, scrambled floor 0.515), a range
disclosure, not a model claim. M3's sealed predictions differ from M2's by ≤ 0.031 log-damage
per cell — identical in RANK, so Δρ(M3−M2) = 0.000 with bootstrap CI [0, 0] — the P13 coupled
prediction, frozen pre-unblind, hits on the registered statistic. Disclosure: the single VOIDed
cell (rank 0, dead/saturated) was M2's highest-predicted cell (11.43); its 11 sibling cells with
M2 ≈ 10–11 measured ≤ 1.81, so the verdict is robust to the replacement, and the direction of
the one saturation is noted.

**R8 — Where the gauge model loses is the finding: band sensitivity does not distribute over a
band's interior energy shells.** (Same artifact, per-cell table.) M2 carried band1's banked
catastrophe (white-noise full-band cells at +2236 Δppl) onto band1's interior sub-bands,
predicting log-damage ≈ 10–11 where the measured cells do −0.02–1.81. The banked band-grain effect
is carried by structure *finer than* an energy-shell refinement — direction-specific within the
band, the same phenomenon as Arm K's 110× coherent-draw spread and R5's un-ordered carrier. The
20 sealed cells with all four models' residuals are banked as the lineage's best-characterized
anomaly set, each tagged by descriptor.

**R9 — The write law's mechanism premise verifies while the law itself adds nothing.**
(`results/atlas_w/out/metrics.json`, F-W1; grid P8 MISS with its premise confirmed.) The top
data mode's error-coefficient correlation is ρ₁ ∈ [2×10⁻⁶, 1.8×10⁻³] across all 5 layers ×
{q_proj, gate_proj} × both proxy losses — the batch-mean gradient starvation T6 derived, measured
directly. But λρ fits the banked Ω profiles no better than λ (Δfit = −0.021 ppl-proxy / −0.027
vqa-proxy; shuffled-ρ control +0.09/+0.06), and both correlations are *negative* (ρ_S ≈ −0.72):
the write's ordering anti-tracks data variance — the H_offset displacement, now measured against
the gradient's own visibility. Scope: ρ from proxy losses on the frozen base (disclosed in the
estimand). Ω/λ is the named residual object; the per-mode ρ map (`rho_bank.pt`) is the first
task-visibility map of PG1's input modes.

**R10 — The max-entropy ensemble does not reproduce the house level-set sampler; mid-stack
dispersion curves are site-stable.** (`results/atlas_d0`, F-N1; grid P9 MISS.) The Bingham
prediction of L8's dispersion curve — journaled and uploaded before L8's curve was sampled —
misses by 0.302 (> 0.10) while the "null's null" constant baseline (L0/L14 site-average) lands at
0.030. The measured surprise behind the constant's win: **L8's house curve is within 0.015 of
L14's everywhere** (L8 band ranks [57, 264, 654, 686, 387], top-1 share 0.165 — spectrally
between L0 and L14, yet its curve is L14's). The per-site level-set geometry appears mid-stack
stable, sharpening BISPEC R5's site-leg question. Caveats after the claim: near-ceiling rungs are
where the MH-within-Gibbs chain mixes slowest (sweep-doubling guard passed at D-suite scale;
tilt-uncertified rungs flagged and excluded with counts); the verification legs at L0/L14 show
gaps of the same order, so H_deviates is not an L8-specific artifact. The exact sampler
(projected-ACG Metropolis-within-Gibbs, moment-checked two independent ways) upgrades every
future em-null regardless.

**R11 — A9's mechanism class: fine-grained error–token dependence, not lattice landing.**
(`results/atlas_b`, F-C1; curiosity slice; grid P14 MISS on its registered reading.) At
Δ = 0.8·rms: true e(x) 0.519, sign-flipped −e(x) 0.915, within-⟨x⟩-quantile shuffle 2.680, fully
permuted 2.204 (log(1+Δppl)). −e(x) is generically OFF the quantization lattice yet stays 2.4×
more benign than permuted — the lattice-landing reading dies; the quantile shuffle is as bad as
full permutation — coarse-marginal alignment dies. What protects the forward is the perturbation
being a fine-grained function of its own token.

**R12 — Susceptibility dimensionality by mechanism, at zero forwards.** (`results/atlas_d0`,
F-D1; grid P11 HIT on the calibration.) d_eff = 2/CV² calibrates within factor 2 at n = 8 for
PR ∈ {1, 4, 32, 256} (n = 3 is ordinal-only, interval ≈ ±3×, as designed). The banked-family
map (ordinal, n = 3 families): P1_mid_coherent 0.73, R1b union-matched **2.66**,
P1_benign_coherent 4.60, P3 families intermediate, R1b marginal-matched **65.9**. Two of the
spec's banked motivating reads do not survive the calibrated instrument: the union-matched
family reads LOW, not the 25–37 of spec T4 (that number came from an uncalibrated CV² on effects
rather than the frozen log-damage convention), and only the mid-amplitude coherent family reads
≈ 1. The map is reported as measured; at n = 3 every value is ordinal.

### Instrument results (transferable beyond ATLAS)

1. **Post-RoPE injection as counter-rotated pre-RoPE injection** — exact, no monkeypatch,
   certified by one live convention check (Gate-0d).
2. **The conjugated-transport operator** (R3) — closed-form per-token, replaces frame-carry.
3. **The exact Grassmann-Bingham sampler** at d = 2048 (projected-ACG MH-within-Gibbs; the Kent
   rejection constant measurably explodes at strong tilt — log M ≈ 42 — which is itself a usable
   fact about that estimator's regime).
4. **Five instrument defects caught by the D-suite before any GPU spend** (journal E4; plus one
   performance repair) and four more by in-run guards (E9–E12): the ρ-accounting Cauchy–Schwarz
   violation, the census undersampling footprint, the degenerate-LS e⁸⁸⁷ freeze (killed by the
   prediction-sanity guard before exposure), and the §5 parenthetical that contradicted its own
   source artifact (damage-per-unit-energy from the banked S6 cells is band4 338 > band3 114 >
   band1 57 ≈ band2 55 > band0 8.9).

---

## What we do not know

* What carries the coherent-draw spread (R5's open carrier) and equivalently the within-band
  direction structure that broke M2 (R8) — the residual regressions are banked; a
  direction-resolved (not shell-resolved) metric is the successor's object.
* What sets the cross-site coherence transport factor (R4): it is 2.03 at L0, 0.98 at L14,
  pooling-ordered within L0, and neither √n_eff nor constant across depth.
* Whether the T-3 channel ordering (V vs Q) holds at amplitudes where the channels have range —
  the theorem check consumed the safe amplitude budget; a κ-ladder re-run is a one-job successor.
* Why mid-stack level-set dispersion curves coincide (R10) — L8 ≈ L14 to 0.015 despite different
  spectra; the max-ent family does not explain it, and whatever does is a new invariant candidate.
* Whether the sealed VQA readout has any range at grammar amplitudes (R7's `H_neither` is a range
  statement at readout scope).

## Reporting notes

Verdicts of record are never swapped: R-T1 stands as VOID-no-range with the second reading
disclosed (E8; the frozen floor was missed by 0.0244); the §5 control's parenthetical correction
is documented with the artifact numbers (E12); every VOID and every excluded corpus cell is
counted (37 exclusions with reasons in `atlas_corpus.json`; 3 of 6 Bingham rungs
tilt-uncertified on each of the L8 and L14 legs, flagged and excluded from the gap statistics).
Multiplicity: the R-M clauses adjudicate on 95 % bootstrap CIs as frozen; per-comparison
p-values were not emitted, so the BH q = 0.10 family discipline is satisfied vacuously rather
than computed — no verdict is sensitive to it (the ppl clause clears its CI with margin; the
VQA branch uses point-ρ only). Compute: 12 `atlas_*` result prefixes; realized GPU time ≈ 6–8
L40S instance-hours estimated from artifact upload spans — the spec's per-stage GPU-h logging
was not implemented (disclosed as a spec-promise miss). The Arm-X carry used two Newton
refinements after the closed-form step. This document was corrected under an adversarial
artifact-verification pass (critic verdict PASS-WITH-CORRECTIONS; the confirmatory spine —
headline recomputation, frozen-rule adjudication, freeze-hash chain, bit-identical sealed
predictions, pre-unblind timestamps — verified clean; corrections journaled at E14).

Figures: F-T1..F-T4, F-B1, F-B2, F-N1, F-D1, F-W1, F-X1, F-C1, F-M1 + geometry panels
F-G1/F-G2 at `results/atlas_figs_final/out/` (PNG + PDF, nulls overlaid, provenance footers,
full-sweep rule; regenerated after the critic pass). Registry updates:
`studies/lineage/RESEARCH_INDEX.md` + `studies/lineage/README.md`, committed together with this
corrected document.
