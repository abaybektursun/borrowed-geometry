# CARRY — result: the direction-specific carrying of fine-tuning's write lives in the stiff mass — energy-light, function-heavy — a same-spirit counterpoint to S10 on accumulated writes; plus the literature-anchored controls

**One sentence.** We split each of 24 PaliGemma-1 fine-tuning writes into its high-curvature
(stiff) and low-curvature (flat) projections onto the SPECTER susceptibility operator and let the
model's own task gains say which carries the adaptation: the frozen verdict is H_partial, but the
finding underneath it is unanimous and sealed — the stiff component recovers MORE gain than a
matched-rank random subspace on all 12 scoring fine-tunes while the flat component recovers LESS,
so the direction-specific carrying rides the stiff directions even though they hold only chance-
level write energy — which is a same-spirit counterpoint to S10 (top-curvature carries zero function
per-step) on accumulated writes; and the literature-mandated controls land cleanly (the operator does NOT
govern structured-error benignity, S6's no-intruder-dimensions replicates, the Hadamard gauge is
certified, PG1's activations are non-isoperimetric, and no attention head is a ≥90% sink).

**Status.** CONFIRMATORY where marked (sealed / frozen rules); DISCOVERY elsewhere. Freeze tags
`carry-freeze-<arm>-2026-07-13` @ commit `c7d7515b`, spec sha256
`e6b78a4a0f612bd695d859613e2443815ebe1d7f9e32da93eac955b2585098ad`; D-suite 18/18
(`results/carry_dryrun4`); journal `2026-07-12_carry_journal.md` (E1–E16). Every number recomputed
from its named artifact under `s3://pg-lineage-769063704696/results/carry_*`.

---

## Question

Which component of fine-tuning's write — the high-curvature (stiff) projection or the
low-curvature (flat) projection of ΔW onto the SPECTER operator — carries the behavioural task
gain? And do the literature-mandated controls leave the program's operator results standing?

## Setup (one paragraph)

The stiffness metric is the SPECTER gated spectral completion of F̄ at (L0, dc, ppl) — fidelity
ρ = 0.927; the K-FAC pullback that failed at ρ = 0.103 is used nowhere. Q is materialized densely
(2048², fp64) from banked spikes + band traces + Σ eigenbasis and eigendecomposed: **stiff = the
top 679 eigvectors holding 50 % of tr(Q); flat = the 1369-dim complement** (`carry_scope`; dense
Q vs closed-form functional agree to < 1e-8). Each of the 24 banked PG1 ΔW is split by
`project_delta` and each component installed alone via the COMWRITE swap-shell (`build_decoder`
into the frozen PG1 language model; the full-weight probe has no range on PG1, so the shell is the
only licensed readout), read with `eval_pg1`. An assignment battery fixes each FT's gain task =
argmax|gain| over 4 wired readouts; 6 discovery / 18 sealed, split frozen after assignment. GPU on
ephemeral pg g6e.8xlarge (L40S).

## Results (numbered; verdicts are the FROZEN rules' outputs)

**R1 — instrument (Gate-0).** ppl anchor 22.42582860877315 = the invcore-FUNC reference to the
digit; MQA, 18 L, d = 2048 asserted. The swap-shell preflight reproduces the banked COMWRITE
vqav2 `ft@0` cell (0.84583, n = 800) at **delta 0.0** — the instrument reproduces its own artifact
bit-for-bit. The `carry|` split is independent of `comwrite|` (agreement 0.477–0.518, all inside
(0.4, 0.6)). Massive-activation channels: coords 738 (dominant), 674, 604, 2015; |act| at 738 =
472 (35.8× the L0 median), rising to 1106× the median at L9.

**R2 — the MDE, SEALED (R-C = H_partial; the substructure is the finding).** On the 18 sealed FTs
run once (12 scored, 6 VOID = exactly the range-failing transfer FTs): **Δcarry = +0.113, CI
[+0.086, +0.161]** (excludes 0), median gf_stiff 0.758, gf_flat 0.890. The frozen rule lands
H_partial. But the finding underneath is UNANIMOUS across all 12 FTs: **stiff beats its
matched-rank (679-dim) random band 12/12; flat FAILS to beat its matched-rank (1369-dim) random
band 12/12.** The direction-specific carrying lives entirely in the stiff mass — functionally
ENRICHED vs a random subspace of the same rank — while flat is functionally DEPLETED. The raw
Δcarry is small-but-positive only because flat holds 65 % of the write ENERGY (stiff 35 %), so
flat's raw gain fraction edges stiff's. The stiff DIRECTIONS carry function out of all proportion
to their energy: `stiff_energy_fraction` = 0.339–0.381 (median 0.352) across all 24 FTs vs the
679/2048 = 0.332 chance floor — chance-level by energy, function-heavy by behaviour. This
reconciles SPECTER R11 (writes stiff by DIRECTION, quantile 0.80) with CARRY's energy-chance-level
and function-heavy readings, and it **bounds S10**: Dom-SGD's "top-curvature carries zero
function" is a per-step statement; on ACCUMULATED fine-tune deltas the stiff component carries MORE
than random, not zero — S10's lesson does not transfer to accumulated writes. (Caveat, disclosed: S10's object is the per-step WEIGHT-Hessian dominant subspace; CARRY's is the accumulated write's projection onto the ACTIVATION-space GN operator. R8 bridges GN vs full Hessian only at the top eigenpair in activation space, ratio 0.76 — the two are related but not identical objects, so "bounds S10" is a same-spirit accumulated-writes counterpoint, not a weight-space refutation.)

**R3 — discovery→sealed stability.** The substructure is identical on both halves: discovery (6
FTs) Δcarry +0.022 with stiff_beats_band TRUE / flat_beats_band FALSE; sealed (12 FTs) Δcarry
+0.113 with the same 12/12 pattern. The gains are non-additive (gf_stiff + gf_flat ∈ [0.45, 1.6]:
subadditive for low-gain FTs, superadditive for gqa) — the split is not a linear partition; the
per-FT residual decomposition is banked.

**R4 — R-P: the spikes' position confound = H_mixed.** Per-spike sink fraction [0.06, 0.046,
0.105, 0.52, 0.40, 0.83, 0.19, 0.85]. Neither the ≥6/8-content nor the ≥4-sink threshold fires,
but the map is ORDERED by curvature: the three highest-λ spikes (including u_dc, the exact vector
SPECTER built its carrier analysis on) are content-clean (sink_frac ≤ 0.11); the sink-loaded
spikes (0.83, 0.85) are the weakest by curvature. SPECTER's u_dc readings are NOT a sink artifact;
the lower-curvature spikes ride the sink.

**R5 — R-N(b): isoperimetry on PG1 activations = H_non-isoperimetric on every population.** L0
all-rows: thin-shell CV = 62.8× the Gaussian reference, Lipschitz-tail ĉ = 11.3 (both ≫ 2×). L0
text 18.0×/1.87; L14 all 39.0×/45.4; L14 text 6.9×/0.38. The massive-activation outliers destroy
thin-shell concentration exactly as S13.C1's named threat anticipated → the √d ≈ 45 Lipschitz
worst/typical line is NOT binding for our witnesses (its premise fails on PG1 activations). A named
bound on S13's applicability to transformer activations; text-only rows are markedly closer to
isoperimetric, localizing the violation to the multimodal/image residual.

**R6 — R-N(a): the theorem ruler.** The Arm-H witnesses (G ∈ [745, 9033]) plotted against the
√d = 45.3 line and the Ford bound; per R5 the √d line is not binding, so the ruler is descriptive
(F-N1), and the witness excess is not theorem-anchored — the honest consequence of R5.

**R7 — R-N(c): sink-head QK curvature = VOID-no-sink-heads (measured).** Across all 144 heads the
max attention-to-sink fraction is 0.528 (median 0.214); none reach the ≥0.9 sink-head threshold.
PaliGemma's prefix-LM attends bidirectionally over the image+prompt prefix, so no near-one-hot
sink head exists and S23's collapse prediction has no test bed — the causal-vs-prefix transfer
caveat, now measured. The head census ships.

**R8 — R-N(d): GGN vs full Hessian at the top eigenpair.** top-eig(GGN) 6.18e-5, top-eig(Hessian)
8.14e-5 → **ratio 0.759**: the GGN underestimates the top Hessian eigenvalue by 1.3× (a 24% gap),
so the SPECTER operator (a GGN) is a reasonable proxy for the top Hessian eigenvalue — S24's
caution quantified where it bites.

**R9 — R-E: error-family unification = H_families-escape (ρ = 0.238).** The operator predicts the
one outlier right — gaussian_iid has 18× the predicted stiffness of the structured families and IS
the most damaging (8.34) — but across the structured (quant-variant) families the predicted
stiffness is nearly constant (~2.6e-4) while measured damage spans 0.45→2.65, so ρ = 0.238. The
operator does NOT govern structured-error benignity — the strongest scoping of the SPECTER atlas.
And it is exactly S3's bound: the qualitative literature picture replicates (coherent quantization
most benign at 0.45; decohering it, permute/shuffle, 4–6× worse with super-quadratic growth Lᵖ
2.6/2.52 > 2; SAE error malignant at 1.35), and the decohered families being p>2 is precisely why
a quadratic form cannot see their benignity. QuaRot sub-row: incoherence-processing INCREASED
quantization damage (0.453 → 0.680, +0.227) — the opposite of S18's weight-quantization benefit,
applied to activation error.

**R10 — R-W2: sink/gauge controls + the Hadamard certificate.** **Rotation certificate =
H_instrument-certified** (u_dc quadform rel 3.6e-6, full ppl rel 4.0e-9): the Hadamard gauge is
function-preserving to fp tolerance once Gemma's (1+γ) is folded into adjacent weights — S18's
computational invariance validated on the full multimodal model (amendment A4). Sink triple: S17's
mean-substitution is near-harmless (ppl −0.411, VQA +0.002) while zeroing craters VQA (−0.565 to
floor) — S17's mean-benign/zero-harmful DIRECTION reproduces, most cleanly on VQA; the strict rule
lands H_deviates because the tiny mean-sub residual is 14.9× the (very tight) seed band, and PG1's
sink is milder than S17's LLaMA (zeroing costs +1.15 ppl, VQA-fatal but not ppl-fatal). Random
tokens (S16): the sink is 3.2× STRONGER on nonsense input — input-agnostic structure confirmed.

**R11 — R-D2: intruder-dimension census = H_full-FT-clean.** Median intruder count = 0 at every
ε ∈ {0.6, 0.7, 0.8, 0.9}: S6's claim (full fine-tuning, unlike LoRA, introduces no intruder
dimensions) replicates on our 24-FT corpus. The conserved-core account gains an independent
spectral witness. The null validates the instrument (entry-shuffled base → 10/10 intruders vs the
real bases' median 0); disclosed right tail (max per-FT count grows with ε, 47→434) but the median
is 0 throughout.

**R12 — Arm B2: κ-bridge + targeted witness (curiosity slice).** The κ-family damage traces S2's
concentration profile: matched-energy noise is benign (+0.5 at E[cos] = 0), stays < 5 log-units
until alignment reaches E[cos] ≈ 0.45 (κ ≈ √D/2), then rises two orders of magnitude between κ =
22.6 and √D = 45.3 (+263 → +1121) and saturates toward the witness (+1391) — you must align to
~√d scale before the worst case is reachable (the graded middle S2 said our two-endpoint picture
lacked, now measured; P14 HIT). Targeted witness: coherent ascent minimizing the "yes"-CE
installs the behaviour at matched per-token energy — VQA "yes"-rate 0.43 vs base 0.22 and
matched-norm null ~0.217, modest collateral (+1.575 ppl); the activation space is steerable to a
targeted output, not just damageable (P15 HIT).

## Literature (Arm L, `2026-07-12_lit_registry.md` — VERIFIED-COMPLETE)

25 source identities confirmed against fetched full texts; S25–S28 extracted; ~130 claim-level
adversarial votes + the 48 digest votes joined + an independent transfer-scope round on the 9 arm
anchors — **0 refutations**. S18's invariance precondition ("absorb any re-scaling into adjacent
weights first") is verbatim and validated A4; S17's mean-substitution null and its magnitude-matched
zeroing control anchored R10. Corrections filed as dated notes (S24/S9 titles, S2 author, quote
hygiene on S8/S9/S12/S13/S15/S17/S18); S23 ⟂ S24 flagged non-independent.

## The prediction grid (P1–P16; filled 1:1)

| # | prediction (credence) | outcome |
|---|---|---|
| P1 | R-C sealed H_flat-carries Δcarry ≥ +0.3 (med, favourite) | **MISS — killed** (H_partial, +0.113; flat doesn't beat band) |
| P2 | discovery→sealed stability (med-high) | **HIT** (12/12 substructure identical) |
| P3 | R-P ≥6/8 sink_frac ≤ 0.3 (med-high) | MISS (H_mixed 4/8; dominant spikes content-clean) |
| P4 | R-N(b) passes both isoperimetry (med) | **MISS** (H_non-isoperimetric) |
| P5 | witnesses ≥ 10× above the binding 45× line (high, cond. P4) | **VOID** (P4 failed → line not binding) |
| P6 | R-N(c) sink-heads ≤ 0.1× median QK curvature (med-high) | VOID/untestable (no ≥90% sink heads) |
| P7 | R-N(d) GGN underestimates top Hessian by ≤ 2× (med) | **HIT** (ratio 0.76) |
| P8 | R-E H_operator-unifies ρ ≥ 0.8 (med-high) | **MISS** (H_families-escape ρ 0.24) |
| P9 | incoherence reduces quant damage (med) | MISS (INCREASED, +0.227) |
| P10 | R-W2 H_constant-bias reproduces (high, S17) | MISS on strict rule (H_deviates; S17 direction holds) |
| P11 | R-W2 rotation passes fp tolerance (high, theorem) | **HIT** (rel 4e-9, A4 validated) |
| P12 | R-D2 near-zero intruders (med-high) | **HIT** (H_full-FT-clean) |
| P13 | Arm L zero refutations (med-high) | **HIT** (0 refutations across ~139 votes) |
| P14 | B2 κ-bridge near-noise until κ ≈ √D (med) | **HIT** (near-noise to E[cos]≈0.45, then steep to witness +1391) |
| P15 | B2 targeted witness installs (med-low) | **HIT** (yes-rate 0.43 vs base/null 0.22) |
| P16 | ≥ 1 SPECTER/ATLAS claim RE-SCOPED (med) | HIT — R-E scopes the operator atlas; R-P scopes the weak spikes |

Final tally: **8 HIT** (P2,P7,P11,P12,P13,P14,P15,P16), **6 MISS** (P1,P3,P4,P8,P9,P10), **2 VOID** (P5,P6). **The favourite
(P1) died at its named killer; the heavy miss rate is the no-favorite-confirmation creed under
load.**

## What we do not know
Chief open item: whether "protect the stiff directions" is a
usable transfer rule — the stiff subspace is 679-dim (a third of the model), so it is not a compact
protection handle; the per-FT non-additive residual decomposition is the successor's object.

## Caveats (after the claims, in one place)
One model (PG1); the swap-shell gain is a TRANSFER readout on an assigned wired task for ≤ 21/24
FTs (native tasks unavailable), and 6/24 FTs whose write does not transfer VOID at the range guard
(the A1 limitation, counted); the stiffness metric is single-site (L0/dc/ppl) by construction (the
residual stream is the shared coordinate all 126 matrices face); Arm E is discovery-with-journaled-
predictions, not sealed; R-W2's mean-substitution uses the massive-position operationalization
(disclosed); R-N(c) is untestable on the prefix-LM (measured). Instrument events caught and fixed
mid-run (all driver-level, spec unchanged): enforce_split return type, N_STREAM vs refcoco,
GRAIN_DICTS_L0, hook_at-as-contextmanager, the S17-faithful mean-sub, hf_online_setup in carry_n, a
sink-mask device mismatch — each journaled.

## Provenance
Freeze tags `carry-freeze-*-2026-07-13` @ `c7d7515b`, spec sha `e6b78a4a…`; D-suite 18/18;
artifacts `results/carry_*` (per-stage gpu_seconds, controls, p-values). Base PG1
`google/paligemma-3b-pt-224` @ the invcore-FUNC pinned sha, eager, bf16 (fp32 for the rotation
certificate). Figures `results/carry_figures/out/figs/` (regenerated post-critic).
