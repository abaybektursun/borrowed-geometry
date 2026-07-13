# CARRY — result: which component of fine-tuning's write carries the gain, and the literature-anchored controls around it

**Status.** IN PROGRESS (sealed MDE + Arms E/W2/N(c,d)/B2 pending; this file is finalized at
close from artifacts). CONFIRMATORY where marked (sealed / frozen rules); DISCOVERY elsewhere.
Freeze: tags `carry-freeze-<arm>-2026-07-13` @ commit `c7d7515b`, spec sha256
`e6b78a4a0f612bd695d859613e2443815ebe1d7f9e32da93eac955b2585098ad`; D-suite 18/18
(`results/carry_dryrun4`); journal `2026-07-12_carry_journal.md` (E1–). Every number below
recomputed from its named artifact under `s3://pg-lineage-769063704696/results/carry_*`.

---

## Question

Which component of fine-tuning's write — the high-curvature (stiff) projection or the
low-curvature (flat) projection of ΔW onto the SPECTER susceptibility operator — carries the
behavioural task gain? And do the literature-mandated controls (position confound, theorem
nulls, sink/gauge controls, rotation covariance, intruder census) leave the program's operator
results standing at their scope?

## Setup (one paragraph)

The stiffness metric is the SPECTER gated spectral completion of F̄ at (site L0, mode dc, loss
ppl) — fidelity ρ = 0.927 vs direct weight-GGN quadforms; the K-FAC Kronecker pullback that
FAILED at ρ = 0.103 is used nowhere. Q is materialized densely (2048², fp64) from the banked
spikes + band traces + Σ eigenbasis and eigendecomposed: **stiff = the top 679 eigvectors
holding 50 % of tr(Q); flat = the 1369-dim complement** (`results/carry_scope`; dense-Q vs
closed-form functional agree to < 1e-8). Each of the 24 banked PG1 fine-tunes' ΔW is split by
`comwrite_surgery.project_delta` (residual-facing side) and each component installed alone via
the COMWRITE swap-shell (`build_decoder` into the frozen PG1 language model; the full-weight
probe has no range on PG1 — the COMWRITE lesson — so the shell is the only licensed readout),
read with `eval_pg1`. An assignment battery fixes each FT's gain task = argmax|gain| over the 4
wired readouts (vqav2, textvqa, coco-captions, refcoco); 6 discovery / 18 sealed FTs, split
frozen after assignment. All GPU on ephemeral pg instances (g6e.8xlarge / L40S class).

## Results (numbered; verdicts are the FROZEN rules' outputs)

**R1 — instrument (Gate-0, `results/carry_gate0`).** ppl anchor 22.42582860877315 = the
invcore-FUNC reference to the digit; MQA (1 KV head), 18 L, d = 2048 asserted. The swap-shell
wiring preflight reproduces the banked COMWRITE vqav2 `ft@0` cell (score 0.84583, n = 800) at
**delta 0.0** — the instrument reproduces its own artifact bit-for-bit. The `carry|` item split
is independent of the `comwrite|` split (agreement 0.477 / 0.508 / 0.491 / 0.518 across the 4
tasks, all inside (0.4, 0.6)). Massive-activation channels: coords 738 (dominant), 674, 604,
2015; |act| at 738 = 472× the median at L0, growing to 1106× at L9.

**R2 — the MDE, SEALED (R-C).** *(PENDING — `results/carry_c_sealed`.)* Discovery rehearsal
(`results/carry_c_disc`, 6 FTs, all range-passing): **R-C = H_partial, Δcarry = +0.022, CI
[−0.030, +0.131]** (covers 0). The raw axis is near-symmetric because flat carries 65 % of the
write energy vs stiff's 35 %; but against matched-rank random nulls the axis is asymmetric —
**stiff beats its random band, flat does not** — so the direction-specific carrying signal lives
in the stiff component even though it is chance-level in energy. Pre-registration datum (energy,
not function): `stiff_energy_fraction` = ‖P_stiff ΔW‖²/‖ΔW‖² is **0.339–0.381 (median 0.352)
across all 24 FTs**, vs the 679/2048 = 0.332 chance floor. Assignment: 18/24 FTs range-pass;
the 6 that fail are the semantically-distant tasks (refcoco-seg, scicap, nlvr2, screen2words,
rsvqa-hr/lr) whose writes don't transfer to the wired readouts (the disclosed A1 transfer-scope
limitation).

**R3 — R-C discovery→sealed stability.** *(PENDING.)*

**R4 — R-P: the spikes' position confound (`results/carry_p`).** **H_mixed.** Per-spike sink
fraction (injection-side): [0.06, 0.046, 0.105, 0.52, 0.40, 0.83, 0.19, 0.85]. Neither the
≥ 6/8-content nor the ≥ 4-sink threshold fires, but the map is ORDERED by curvature: the three
highest-λ spikes (including u_dc, the exact vector SPECTER built its carrier analysis on) are
content-clean (sink_frac ≤ 0.10), while the sink-loaded spikes (0.83, 0.85) are the weakest by
curvature. SPECTER's u_dc-based readings are NOT a sink artifact; the lower-curvature spikes ride
the sink. P3 (≥ 6/8 ≤ 0.3) MISS, informatively.

**R5 — R-N(b): isoperimetry on PG1 activations (`results/carry_n_ab`).** **H_non-isoperimetric
on every population.** L0 all-rows: thin-shell CV = 62.8× the Gaussian reference, Lipschitz-tail
ĉ = 11.3 (both ≫ the 2× fail line). L0 text-only: 18.0× / 1.87. L14 all: 39.0× / 45.4. L14
text: 6.9× / 0.38. The massive-activation outliers destroy thin-shell concentration exactly as
S13.C1's named threat anticipated → the √d ≈ 45 Lipschitz worst/typical line is NOT binding for
our witnesses (its premise fails on PG1 activations). P4 (passes both diagnostics) MISS; P5
(witnesses ≥ 10× above the binding line, conditional on P4) VOID by its own condition. A named
finding bounding S13's applicability to transformer activations; text-only rows are markedly
closer to isoperimetric (L14 text ĉ 0.38 passes the tail leg), localizing the violation to the
multimodal/image residual.

**R6 — R-N(a): the theorem ruler.** *(PENDING figure from `carry_n_ab` ruler + carry_figures.)*

**R7 — R-N(c): sink-head QK curvature.** *(PENDING — `results/carry_n_cd`.)*

**R8 — R-N(d): GGN vs full-Hessian at the top eigenpair.** *(PENDING — `results/carry_n_cd`.)*

**R9 — R-E: error-family unification.** *(PENDING — `results/carry_e`.)*

**R10 — R-W2: sink/gauge controls + the Hadamard certificate.** *(PENDING — `results/carry_w2`.)*

**R11 — R-D2: intruder-dimension census (`results/carry_d2`).** **H_full-FT-clean.** Median
intruder count = 0 at every ε ∈ {0.6, 0.7, 0.8, 0.9}: S6's claim — full fine-tuning (unlike
LoRA) introduces no intruder dimensions — replicates on our 24-FT PG1 corpus. The conserved-core
account gains an independent spectral witness. Instrument validated by the null (entry-shuffled
base → 10/10 intruders vs real bases' median 0). Disclosed right tail (max per-FT intruder count
grows with ε, 47→434) but the corpus median is 0 throughout. **P12 HIT.**

**R12 — Arm B2: κ-bridge + targeted witness.** *(PENDING — `results/carry_b2`.)*

## Literature (Arm L, `2026-07-12_lit_registry.md` — VERIFIED-COMPLETE)

25 source identities confirmed against fetched full texts; S25–S28 extracted; ~130 claim-level
adversarial votes + the 48 digest votes joined + an independent transfer-scope round on the 9
arm anchors — **0 refutations**. Load-bearing confirmations: S18's computational-invariance
precondition ("absorb any re-scaling into adjacent weights first") is verbatim and validates
amendment A4 (the Hadamard gauge lives on the (1+γ)-folded residual stream); S17's
mean-substitution null replicates digit-for-digit and ships a median-magnitude-matched zeroing
control for free. Corrections filed as dated notes (S24 title, S9 title, S2 author, quote-hygiene
on S8/S9/S12/S13/S15/S17/S18); S23 ⟂ S24 flagged non-independent.

## The prediction grid (P1–P16; filled 1:1 at unblinding)

*(PENDING full fill at close; landed so far: P3 MISS, P4 MISS, P5 VOID, P12 HIT.)*

## What we do not know
*(PENDING.)*

## Caveats (after the claims, in one place)
*(PENDING.)*

## Provenance
Freeze tags `carry-freeze-*-2026-07-13` @ `c7d7515b`, spec sha `e6b78a4a…`; D-suite 18/18;
artifacts `results/carry_*` (per-stage gpu_seconds, controls, p-values). Base PG1
`google/paligemma-3b-pt-224` @ the invcore-FUNC pinned sha, eager, bf16 (fp32 for the W2
rotation certificate). Figures `results/carry_figures/out/figs/` (regenerated post-critic).
