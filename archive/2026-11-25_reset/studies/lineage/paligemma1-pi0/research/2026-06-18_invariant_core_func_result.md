# invariant_core-FUNC — result: the universally-untouched q/k input subspace is LIVE

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Confirmatory.** Fills the frozen prereg `2026-06-18_invariant_core_func_prereg.md` (rules frozen at
commit `99df74d`, before the contrast). Unblinded 2026-06-18. Source artifact:
`results/invcore_func/invariant_core_func.json` — base `google/paligemma-3b-pt-224 @ 35e4f464`, the
full 24-fine-tune cloud, all 18 decoder layers, k ∈ {8, 32, 128}. Every number below is recomputed
from that JSON.

## Verdict — LIVE
The per-layer, q/k-shared, consensus-untouched INPUT subspace `U_unt` (bottom-k eigvecs of the
fine-tune consensus Gram `G = Σᵢ ΔWᵢᵀΔWᵢ / ‖ΔWᵢ‖²_F` over the 24 PaliGemma-1 fine-tunes) is
**functionally load-bearing for general LM competence**. Removing it from what attention reads
(`x' = x − QQᵀx` on q_proj and k_proj, every layer) raises blank-image wikitext perplexity by
**+49.14** at the headline k=128 (base ppl 22.43 → 71.6), versus **+2.06** for a matched-random
subspace of the same size and **+1.11** for the base's bottom-σ subspace — **23.8× / 44.4×** more,
with paired-bootstrap contrast CIs whose lower bounds (+43.9, +44.9) sit far above zero (BH-adjusted
p = 0 at every k).

This settles the program's named failure mode for this object: `invariant_core` is **not** an elegant
geometric artifact that is behaviorally empty (unlike the rank-≈10² "storage constant" and the "point
of no return"). The directions all fine-tunes refuse to write are the high-activation, load-bearing
input directions of the base model.

**Decision informed:** treat the untouched q/k input subspace as a functional preserved invariant —
cite it and build on it; do not retire it as gradient starvation.

## The grid (recomputed from the artifact)
| k | ACT ratio U_unt/rand | top-σ Δppl (pos-ctrl) | Δppl U_unt | Δppl rand-band [min,max] | Δppl bottom-σ | CI(U_unt−rand) BHp | CI(U_unt−bot-σ) BHp | verdict |
|---|---|---|---|---|---|---|---|---|
| 8 | 43.97 | +1548 ✓ | +41.92 | +0.032 [−0.007,+0.095] | +0.120 | [+39.27,+44.67] 0.0 | [+39.19,+44.58] 0.0 | LIVE |
| 32 | 14.65 | +1520 ✓ | +51.12 | +0.303 [+0.038,+0.460] | +0.320 | [+47.58,+54.28] 0.0 | [+47.55,+54.25] 0.0 | LIVE |
| 128 | 4.44 | +3651 ✓ | +49.14 | +2.063 [+1.886,+2.284] | +1.106 | [+43.95,+50.50] 0.0 | [+44.87,+51.45] 0.0 | **LIVE** |

Figures: `results/invcore_func/F1_act_energy.{png,pdf}` (per-layer activation energy),
`F2_ablation_dppl.{png,pdf}` (Δppl per arm with the paired-contrast CI).

## Why this is the LIVE branch and not the boring one (controls)
- **ACT energy gate (the MDE).** `U_unt` holds 4.4–44× the matched-random activation energy
  (E_unt 0.17–0.28 of all q/k input variance in k/2048 dims; E_rand ≈ k/n). It is therefore not
  gradient-starved — activation flows there. This alone refutes H_INERT's mechanism; the ablation is
  the confirmation.
- **Positive control valid at every k.** Ablating the top-σ (most-used) input directions raises ppl
  off-scale (+1548 / +1520 / +3651, finite, no NaN/inf) — the readout has full dynamic range, so the
  near-zero null effects are real nulls, not a floor. No k is VOID.
- **The sharp null is bottom-σ, and U_unt clears it.** `U_unt` is itself a mildly-low-σ band
  (σ̄ratio 0.65–0.91, per `invariant_core-TRIV`); the base's *lowest-σ* directions are nearly inert
  (+1.1 ppl), while the consensus-untouched band is load-bearing (+49). LIVE-ness dissociates
  "consensus-untouched" from "merely low-σ."

## Structure within the result (honest scope)
- **L0 is the lone inert layer.** Its `U_unt` holds ~0 activation energy (ratio 0.0007, E_unt 1e-4),
  selected by the identical bottom-eigvec rule yet near-zero — the falsifier against any
  selection-forces-the-result circularity. **L1–L17 are all live** (ratio 2.5–7.0× at k=128). The
  verdict aggregates over all layers ablated together; 17/18 carry it. (Cross-consistent with the
  parent: q_proj L0's smallest consensus eigenvalue is ~9e-6.)
- **The load is concentrated in the first ~8 dimensions.** Δppl(U_unt) is +41.9 / +51.1 / +49.1
  across k=8/32/128 — roughly flat: the first 8 untouched directions already carry most of the
  load-bearing damage; the next 120 add little. The ratio shrinks with k (1307× → 169× → 24×) only
  because the *nulls* grow with k, not because U_unt's effect does.

## Adversarial audit
An independent critic attacked the verdict against the artifact (circularity, bottom-σ correctness,
paired-CI validity, magnitude/instrument, the L0 exception, frozen-rule fidelity): **SOUND-WITH-CAVEATS,
no fatal flaw.** The circularity threat — the one that would have been fatal — is refuted by the L0
falsifier and the bottom-σ dissociation (the critic reconstructed the null ppl 71.564 − 47.076 =
24.488 and matched it to the mean per-draw random ppl 24.489).

## Limitations
1. **q/k-only sensitivity not run.** The band is q-defined; the ablation hits q+k. The parent
   artifact (`invcore_full2/out/invariant_core.json`) verifies that q_proj **and** k_proj each have a
   consensus-untouched band at 18/18 layers, which licenses the q+k ablation. Whether the LIVE-ness is
   q-driven, k-driven, or jointly shared is a refinement this run does not resolve (the §8 k-only arm
   was not executed).
2. **Scope is general LM perplexity**, not the specific MMLU knowledge deleted downstream — native
   blank-image MMLU is at chance (reproduced 22.81 here vs the cached 25.49 anchor, |Δ| 2.68 < tol
   3.0), so MMLU carries no contrast. "LIVE" means load-bearing for next-token competence.
3. **The read-substrate reading is hypothesis-only.** That this load-bearing untouched subspace is
   what latent capabilities are *elicited from* (consistent-with Quantifying Elicitation's
   attention-efficiency, Fig 8) is not measured here.

## Provenance
- Result JSON: `results/invcore_func/invariant_core_func.json` (input hash `89945088c7d5`).
- Parent (q/k untouched bands): `results/invcore_full2/out/invariant_core.json`.
- Instrument: `infra/aws_pg/jobs/invariant_core_func.py`; figures: `infra/pg/invcore_func_figures.py`;
  weight-free gate: `infra/aws_pg/tests/test_invariant_core_func.py` (15 tests).
- Compute: one self-terminating AWS `pg` job, g6e.8xlarge (L40S), ~50 min, `results/invcore_func`.
