# GF pre-registration freeze — proposal (AWAITING HUMAN SIGN-OFF)

Spec: `2026-05-26_paligemma_before_after_interp_spec.md`, gate **GF** (§8). The agent
**HALTS** here and does not self-approve the freeze. This document is the parameter set
to be tagged immutably (`prereg-v10` + commit SHA + UTC) once you approve.

All inputs below are from **control / non-inferential pilots** (spec §5/§6). The real
before→after contrast (PRIMARY-A/B/FLOOR) has **not** been run.

## Gate status reached autonomously
- **G0 PASS** — entities verified on B200 (SHAs pinned); **P1** reproduced AI2D 74.7→75.8;
  **C5** Gemma Scope usable as LM lens.
- **G1** — weight controls clean (N1=0, N3 null scale, P2 projector maximal).
- **MDE (§2.4)** pre-freeze portion done: P1 ✓ + transfer-seed null ✓. Step 3 (A1 contrast) is GF-gated.

## A. Measured pilot inputs (verified on the `pg-results` volume)
| Input | Value | Source (run) |
|---|---|---|
| **σ_seed** (transfer-seed noise floor) | **0.00395** (0.395 pts) VQAv2 soft-acc; CEILING×5, mean 0.7403, range [73.33, 74.30]% — at the **strengthened/converged** recipe | `a1_pilot/sigma_seed.json` (run `bf8mshld4`) |
| SAE quality, gemma-2-2b (before) | FVU 0.226 · loss-recovered 0.943 · L0 85 (in published 0.15–0.25 band) | `c5/…`, `ap-2siFYvQ…` |
| SAE quality, PG2-LM (after) | FVU 0.393 · loss-recovered 0.866 · L0 104 (usable, degraded) | `c5/…` |
| ΔW null (N3 random) | rel-Frob ~1.86 · eff-rank ~1618 | `w1_controls/…`, `ap-Ulsh4M8…` |
| ΔW identity (N1) | max\|ΔW\| = 0.0 | `w1_controls/…` |
| ΔW projector (P2) | eff-rank 735, flagged maximal | `w1_controls/…` |
| Entities | PG `96eeb174`, mix `8e40ab4c`, 10b `86f23f04`, gemma-2-2b `c5ebcd40`; subsystems `model.{vision_tower,multi_modal_projector,language_model}`; vision = SigLIP-So400m/14 @224 | `manifest/g0_entities.json` |

## B. Proposed frozen recipe (the A1 transfer recipe — identical across all configs)
peft **0.19.1**. LoRA **r=16, α=32, dropout=0** on `q,k,v,o,gate,up,down` **scoped to the LM
subtree only** (regex-anchored — leaf-name lists leak into the SigLIP tower); connector
(`multi_modal_projector`) fully trainable; vision tower frozen. AdamW lr 2e-5, wd 0, cosine,
3% warmup, **1500 steps**, batch 8, **16384 train items** (~0.7 epoch), bf16. PaliGemma
**prefix-LM mask kept** (parity safeguard). Config file: `configs/a1_transfer_recipe.yaml`.
**Frozen 2026-05-26** (the strengthened recipe; σ_seed re-measured at its operating point).

## C. Open — you set these at the freeze (proposed defaults in **bold**)
1. **A1 cuts:** keep spec defaults **S≥0.90 → H_translate, S<0.70 → H_repurpose**; SESOI 0.10.
   (σ_seed **0.004** ≪ SESOI 0.10 → seed noise ~25× below the smallest effect of interest.)
2. **Inclusion-floor margin:** task enters battery B only if **CEILING−FLOOR ≥ 0.15**.
   (This bounds the σ_seed→S conversion unblinding-safely — see caveat 2.)
3. **Decision statistic:** mean S over ≥3 transfer seeds/config with a **Fieller/bootstrap 95% CI**;
   a config is "recovered" if its CI lower bound clears the cut (not the point estimate).
4. **SAE-quality acceptance (G2):** **loss-recovered ≥ 0.85 ∧ FVU ≤ 0.40 ∧ L0 ∈ [40,160]**
   (PG2-LM passes: 0.866 / 0.393 / 104).
5. **Discovery/confirmation split:** **50/50 by content hash**; promotion count **m = 10** (§2.0).
6. **Recipe budget — RESOLVED 2026-05-26:** strengthened recipe chosen (r=16, 1500 steps, 16k
   train); σ_seed re-measured at its operating point (74.0%, σ_seed 0.395 pts). Frozen.
7. **SigLIP-V0:** confirm the public init for the 224 vision tower (So400m/14 is patch14-**384**
   public → 224 likely resolution-adapted; vision "before" may be approximate, spec §3).
8. **Gemma Scope revision:** accept the inferred-from-quality match (no published SHA) as the
   §5.1 checkpoint-revision systematic term.

## D. Critic caveats (honest risks, surfaced before freeze)
1. **RESOLVED.** σ_seed was re-measured at the strengthened/converged operating point (74.0%,
   σ_seed 0.395 pts, ~4× tighter than the 64% pilot). S is operating-point-invariant given the
   identical recipe, so the contrast is unbiased by the residual 74%-vs-83% gap.
2. **σ_seed→S needs (CEILING−FLOOR)**, which is blinded. The inclusion-floor margin (C2) bounds
   it: at margin 0.15, σ_seed in S-units ≈ 0.11. Finalised at unblinding, calibration unblinding-safe.
3. **σ_seed n=5** has a wide sampling CI (the spec §4 minimum).
4. **Not yet built (NOT A1-blocking):** method-seed variance (N2a → the A2 f_emergent threshold)
   and the data discovery/confirmation split machinery. Needed before A2 is consulted or the
   exploratory arm runs — not before the A1 primary freeze.

## E. What your sign-off unlocks
Tag `prereg-v10` (commit SHA + UTC) → then run the **A1 contrast** at G3: PRIMARY-A
(base-SigLIP+PG-LM), PRIMARY-B (PG-vision+base-LM), FLOOR (base+base), each ×≥3 seeds, under
the frozen recipe, plus G3-pre transfer-budget robustness. **Currently BLOCKED (blinding §6).**
