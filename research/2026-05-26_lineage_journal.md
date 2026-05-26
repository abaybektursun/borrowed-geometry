# Research journal — PaliGemma 2 feature-lineage study

Living lab notebook (spec §10: "stateful, timestamped notebooks as atomic units of
research"). **Provenance-first**: every result points to its canonical artifact (Modal
run ID + `pg-results` volume path + commit SHA), never a bare claim. Append-only per phase.

- **Spec (frozen):** `research/2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`.
- **Pre-registration freeze:** `prereg-v10 @ 80b1167352859be2e5d91871cce238efe927556f`, UTC 2026-05-26T18:35:48Z.
- **Modal:** apps `pg-lineage`, `pg-a1-transfer`, `pg-a1-contrast`. Volumes `pg-hf-cache`,
  `pg-activations`, `pg-results`, `pg-jit`. GPU B200/H200.
- **Canonical results:** `/vol/results/{p1,c5,w1_controls,a1_pilot,a1_contrast}/` on `pg-results`.

---

## Phase log

### 2026-05-26 · Engineering foundation (validated on B200)
Image (torch 2.12.0+cu130 / transformers 5.x / nnsight, validated on a real B200), 4 caching
volumes, model seeding, G0 entity-verify + load smoke. Plan: `2026-05-26_pg_engineering_plan.md`.
Bug caught (fail-loud): transformers v5 nests subsystems under `.model` → resolved by
introspection (`resolve_submodule_paths` → `model.{vision_tower,multi_modal_projector,language_model}`).

### 2026-05-26 · G0 — pre-flight (PASS)
- Entities + commit SHAs pinned on B200 (`manifest/g0_entities.json`): PG `96eeb174`, mix
  `8e40ab4c`, 10b `86f23f04`, gemma-2-2b `c5ebcd40`.
- **P1 positive control:** AI2D, mix checkpoint, published **74.7** (HF card + arXiv 2412.03555
  Tbl 13) → measured **75.80%** (379/500), within pre-set ±3.0 tol. Harness validated. `p1/`.
- **C5 Gemma Scope:** SAE `layer_12/width_16k/l0_82` loaded directly (no sae-lens). gemma-2-2b
  FVU 0.226 / loss-rec 0.943 (in published band) → usable LM lens; PG2-LM FVU 0.393 / loss-rec
  0.866 → usable as frozen-base lens (degradation logged, applicability not the f_emergent result). `c5/`.

### 2026-05-26 · G1 — weight-space controls (clean)
- N1 identity max|ΔW| = **0.0** (289 tensors). N3 random-null rel-Frob ~1.86 / eff-rank ~1618.
  P2 projector eff-rank 735, **flagged maximal**. Real tower ΔW deferred to post-GF. `w1_controls/`.

### 2026-05-26 · GF — pilot & freeze (HUMAN-approved)
- Transfer-seed null pilot (CEILING×5). Undertrained recipe (r8/300) gave σ_seed 1.585 pts at
  64% → **strengthened** (r16/α32/1500 steps/16k VQAv2) on human direction → CEILING **74.0%**,
  **σ_seed 0.395 pts** (~4× tighter; ~25× below SESOI 0.10). `a1_pilot/sigma_seed.json` (run `bf8mshld4`).
- SAP frozen + tagged `prereg-v10` (cuts 0.90/0.70, inclusion-floor 0.15, SAE bar loss-rec≥0.85
  & FVU≤0.40, 50/50 split, m=10). Recipe: `configs/a1_transfer_recipe.yaml`. Proposal:
  `2026-05-26_gf_freeze_proposal.md`.

### 2026-05-26 · A1 — UNBLINDING (G3) · frozen rule applied AS-IS
Run `bq82kdoth` (+ contrast agent). Canonical: `a1_contrast/aggregate.json`. VQAv2 soft-acc:

| Config | init | mean | seeds |
|---|---|---|---|
| CEILING | PG+PG | 74.0% | 73.3–74.3 (n=5, reused pilot) |
| PRIMARY-A | base SigLIP + PG LM | 72.7% | 72.0/73.1/72.9 |
| PRIMARY-B | PG vision + base Gemma2 | 57.7% | 58.4/58.1/56.5 |
| FLOOR | base+base | 54.0% | 55.1/53.3/53.6 |

Inclusion floor CEILING−FLOOR=0.20 ≥ 0.15 → PASS.
- **S_A (vision) = 0.93**, CI95 [0.90, 0.96] → **H_translate** (vision change NOT necessary; CI-robust).
- **S_B (LM) = 0.18**, CI95 [0.13, 0.24] → **H_repurpose** (LM change necessary; CI-robust).
- **Verdict: H_repurpose for the LM.** Per-tower split: LM rewritten, vision translated. A1 decisive
  outside 0.70–0.90 → A2 not needed (§2.5). Swaps critic-clean: V0=`siglip-so400m-patch14-224`
  native-224 **full confidence**; no leak (non-swapped submodules bitwise-identical); recipe identical.
- **External-validity signal:** reproduces PaliGemma's own "freezing the LM is significantly worse"
  finding via an independent transfer-necessity instrument.
- **Caveat:** single task (VQAv2). S̄ over the full battery B is the actual estimand (→ phase below).

---

## Current phase · 2026-05-26 · Confirmatory-completions + aimed exploration
Per /goal ordering. **Do not start #3 until #1 confirms recipe-robust and #2 confirms where.**

- **#4 post-unblind commit** — DONE (`f58af6f`, separate commit after `prereg-v10`).
- **#1 G3-pre budget sweep — DONE · VERDICT ROBUST.** `a1_budget_sweep/sweep_curves.json`
  (runs incl. `ap-…`; API-500 hit during report-gen only, results landed). S_B(LM) across budget:
  1500→0.184, 3000→0.137, 6000→0.100, rank64→0.216 — **never climbs toward 0.70** (max 0.22).
  More steps lifts FLOOR (54→62→63.5) so the gap shrinks below the 0.15 inclusion floor at
  3000/6000 (those points marked uninformative for magnitude), but PRIMARY-B rises *in lockstep
  with FLOOR*, not CEILING → S_B falls, not rises. "Base Gemma just needed more steps" FALSIFIED.
  S_A stays ≥0.91 throughout. **The LM is genuinely rewritten, recipe-robust.**
- **#2 full battery B — DONE · GENERALIZES.** `a1_battery/aggregate.json` (runs `ap-MOVUWH0…`,
  `ap-9QxK56I3…`). Per-task S_A / S_B: VQAv2 .93/.18 · COCO-Cap(CIDEr) .93/.25 · RefCOCO(acc@.5)
  .99/**.00** · TextVQA(ANLS) .88/.22 · VSR(acc) .93/.14. **S̄_A=0.93, S̄_B=0.16**; S_min_A=0.88
  (TextVQA), S_min_B=0.00 (RefCOCO). Per-tower split holds on **every** task — vision translated
  everywhere, LM rewritten everywhere. **No task where vision is load-bearing.** RefCOCO is the
  extreme: referring-expression grounding is entirely installed by the LM change (base LM = FLOOR).
- **#3 exploratory arm** — UNLOCKED (both gates passed). Aimed at the LM (the rewritten tower):
  Gemma Scope feature drift base-Gemma2↔PG2-LM, decoder cross-modal alignment / VISTA, image→answer
  circuits (RefCOCO = cleanest LM-installed capability). Hypothesis-generating; promote strongest →
  causal test. → launching.

## Decision log (cont.)
- Confirmatory read LICENSED + SCOPED: A1 verdict (LM rewritten, vision translated) is recipe-robust
  (#1) and general across battery B (#2). Headline holds. → exploratory arm aimed at the LM, not spread.

## Decisions log
- GF recipe strengthened (r8/300→r16/1500/16k) before freeze to measure σ_seed at a converged
  operating point (human choice). S is operating-point-invariant given identical recipe.
- V0 = `google/siglip-so400m-patch14-224` (native 224) → vision "before" is exact, not approximate.
- LM swap resets decoder+norm to gemma-2-2b, keeps PG extended-vocab embeddings (pipeline needs them).
- Completed the partial contrast via `finish` (ran missing FLOOR, reused landed PRIMARY-A/B) rather
  than re-running valid data.
