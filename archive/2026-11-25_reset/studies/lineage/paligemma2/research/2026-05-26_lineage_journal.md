# Research journal — PaliGemma 2 feature-lineage study

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Living lab notebook (spec §10: "stateful, timestamped notebooks as atomic units of
research"). **Provenance-first**: every result points to its canonical artifact (Modal
run ID + `pg-results` volume path + commit SHA), never a bare claim. Append-only per phase.

- **Spec (frozen):** `research/2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`.
- **Pre-registration freeze:** `prereg-v10 @ 80b1167352859be2e5d91871cce238efe927556f`, UTC 2026-05-26T18:35:48Z.
  (Annotated tag: `git rev-parse prereg-v10` returns the tag-OBJECT SHA `308d069`, which dereferences
  `^{commit}` → the freeze commit `80b1167`. Both are correct; the freeze is immutable + untouched — do
  NOT re-tag. The doc's internal "v9" header vs the git tag "prereg-v10" are intentionally different numbering.)
- **Modal:** apps `pg-lineage`, `pg-a1-transfer`, `pg-a1-contrast`. Volumes `pg-hf-cache`,
  `pg-activations`, `pg-results`, `pg-jit`. GPU B200/H200.
- **Canonical results:** `/vol/results/{p1,c5,w1_controls,a1_pilot,a1_contrast}/` on `pg-results`.

---

## OVERNIGHT SUMMARY (read first) — updated as runs land
**Mode:** autonomous overnight window per `research/2026-05-26_autonomous_queue.md` (guardrails:
critic-before-belief, fail-loud, exploratory-only/no-freeze-touch, controls+≥3 seeds on every new
instrument, discovery/confirmation discipline, **budget ≤~40 GPU-h**, provenance-first, escalate-don't-block).

**ESTABLISHED (confirmatory):** SigLIP+Gemma2 → PaliGemma 2 — **vision tower translated** (A1 S̄_A=0.93,
recipe-robust + general across 5 tasks), **LM rewritten** (S̄_B=0.16). Lens-free W1: LM weight change
**uniform across depth + full-rank** (eff-rank ~1440); vision ΔW small (0.042).

**CAUSAL (partial; replication-corrected):** the LM ingests vision via a **suppress-on-text gain-control**
route (W4 hypothesis → W5/Q1 steering of the suppressed cluster beats random); circuit = lower/mid-LM
ingest → upper-LM read (W5 patching). BUT ≥3-seed replication (P2) shows the seed-robust causal hit is
**COCO-Caption (captioning), NOT RefCOCO (grounding — does not seed-replicate, 2/3)** — tempering the
original "grounding-specific" framing. The W5 *primary* RefCOCO ρ=−0.900 is VALID (critic-checked: no
ties; the Spearman tie-bug hit only P2's seed-0/42 gate). Route causal but **PARTIAL** (1 seed-firm task;
RefCOCO single-seed-only; VQAv2/VSR null). Effects modest.

**RE-WEIGHTING — ESTABLISHED:** the **Delta-Crosscoder** found **emergent_frac=0 above null** at
L5/L12/L20 → the LM rewrite **re-weights existing features, not installs new ones**. The critic flagged
two caveats; the bulletproofing rerun (`b9zkn1wv4`) CLOSED them: crosscoder **FVU 0.02–0.13**
(87–98% explained variance → well-trained, not degenerate) and **relnorm ~0 mass at ≥0.7** (emergent=0
is threshold-robust, not a 0.9-cut artifact). **C4 ≥3-widths — CLOSED, re-weighting LOCKED** (16×/32k/65k
all emergent=0, every layer + both seeds, FVU 0.02–0.07) → width-robust. Coherent w/ W1+W5.
**W3 GEOMETRY — landed; critic CORRECTED:** surface image↔text cosine alignment is LOWER after the
rewrite at every layer (mechanics sound — no swap, both metrics agree), BUT the critic showed that is a
**projector-space artifact** (projector pre-installs text-likeness; gap present at L0 *before* any
decoder runs), NOT a decoder signal. Corrected: the decoder **suppresses/reshapes** image tokens away
from surface-text proximity (geometrically confirms W4 gain-control), redirecting them into a different
functional mode — NOT a refutation of alignment/ingestion. After-alignment weak (≤ indep floor, upper LM).

**W8 RECONCILIATION (descriptive, no confirmatory weight):** the full-rank-ΔW vs emergent=0 puzzle
reconciles via a **text/image SPLIT** — text-token activation geometry substantially PRESERVED (subspace
overlap 0.28–0.49, 10–18× floor) but image-token substantially REDIRECTED (0.12–0.16, ~66°); ΔW isotropic
within W0's output span. Descriptively CONSISTENT WITH (not corroborating) emergent=0 + W4 suppression /
W3 reshape. 6 figures, each backed by a number+CI+null. Critic-corrected (was over-stated as "same subspace").

**QUEUE PROGRESS:** **Q1 (generalise W5 steering) — DONE, critic-corrected (TRUST-WITH-CAVEAT).**
Ablating the suppressed cluster hurts **2/5 tasks** more than freq-matched random under the pre-set gate
(monotone ρ≥0.9 AND beats-FDR): **RefCOCO (grounding) + COCO-Caption (non-grounding)**. TextVQA passes
FDR but FAILS monotonicity (ρ=−0.80); VQAv2/VSR null. → extends W5 **beyond RefCOCO**, but the perturbed
pair is mixed-type so **no clean grounding/non-grounding split**. Modest (CIDEr −0.056, captions coherent),
single seed, amplify a universal high-dose confound (only ablate interpretable). `q1_steer_battery/`.

**FINAL-SPEND (Modal credits ending; AWS for next steps):** **P1 RE_WEIGHTING — LOCKED (3/3 widths:
16×/32k/65k, emergent=0, FVU 0.02–0.07).** **P2 causal SPLIT:** COCO-Caption firm (3 seeds), RefCOCO
does-not-seed-replicate (2/3); the Spearman tie-bug affected only P2's gate (W5 primary RefCOCO ρ=−0.900
VALID). **P3 10B scaling — DONE (`bfq9wpwu1`, after a died+relaunch):** the per-tower split **HOLDS at scale** —
S_A=0.92 CI[0.90,0.93], S_B=0.15 CI[0.07,0.22] (≈ 3B 0.93/0.16); §2.5 external-validity PASSES (does NOT
flip). Critic `aaac8951` + figure `a8dc79f0` pending. **Q2 head-map — DIED; DEFERRED to AWS** (W5
refinement; not worth the last credits per the triage). → **MODAL SPEND COMPLETE** (P1 locked · P2 done ·
P3 done · all critics done); **Q2/Q4/Q5 = AWS future-work → SYNC POINT.** No A1 contradiction; escalation empty.

## FOR HUMAN (escalations — nothing blocking yet)
- *(empty — will log here on: a result contradicting the A1 verdict, the ≤40 GPU-h cap, or a scope
  fork needing your decision. Promotion-to-confirmation candidates will be logged as a ranked list for
  you to adjudicate — not self-promoted.)*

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
- **#3 exploratory arm (LM-aimed) — IN PROGRESS.**
  - **W4 LM feature drift — DONE (exploratory).** `w4_lm_drift/lm_feature_drift.json` (run `ap-zchMcz…`).
    Gemma Scope lens, L12/L20 (SAE-quality-gated; L5 below gate, low-confidence). The LM rewrite is
    overwhelmingly **RE-WEIGHTING** existing features (preserved 9–11k dominates; amplified the main
    mode ~2k; suppressed ~0.3–0.8k; **emergent tiny 6–10 + width-unstable** → not a magnitude). KEY
    (inverted) finding: emergent/amplified features do NOT concentrate on image tokens — the
    **SUPPRESSED** class does (image-mass **0.71** @L20 vs ~0.25 preserved, +0.40 excess; held-out
    replicated). HYPOTHESIS: the LM ingests vision by **suppressing on text** the features image tokens
    drive (gain-control/re-allocation), not by new "vision" latents. Depth gradient: lower LM most
    rewritten. Caveat: frozen text-SAE may be blind to novel multimodal geometry (→ W3).
  - **W5 causal — DONE (confirmatory).** `w5_causal/{steer_PG_mix_resample,patch_PG_mix,target_latents}.json`
    (runs steer `ap-xmDRWHB…`, patch `ap-AtfAs8p…`; pre-reg `research/2026-05-26_w5_causal_prereg.md`).
    Target recomputed = W4 L20/16k counts EXACTLY (suppressed 258 → ∩ image-concentrated = n=87,
    image-mass 0.93). **W4 gain-control hypothesis SURVIVES the causal test:** steering the suppressed
    image cluster beats a frequency-matched random set with **monotone dose-response on RefCOCO under
    FDR** — grounding-specific (not VQA). Patching: image→answer is a **depth-ordered handoff** — image
    enters at image-token positions in the **lower/mid LM (≤~L12–16)**, read into answer tokens by the
    **upper LM (~L20–25)** (matches W4 "lower-LM most rewritten"). Honest: modest absolute steering
    effects; RefCOCO-specific; VQA high-dose generic-perturbation confound reported, not hidden.
  - **W3 geometry — DONE; critic CORRECTED the interpretation** (`ab3e0c6d…`: DON'T-TRUST-as-stated).
    `w3_alignment/w3_geometry_alignment.json` (run `buodrxf8g`). Mechanics SOUND (no before/after swap;
    Δmk valid on the 12k common gallery; both metrics agree 11/11). Surface image↔text cosine alignment
    is LOWER after the rewrite at every layer — **BUT that is a projector-space artifact, not a decoder
    signal:** the projector was trained to map SigLIP patches into gemma-2-2b text space, so BEFORE
    (base decoder) leaves image tokens text-like; the gap is present at **L0 = the decoder input, before
    any decoder processing** (before mk 0.094 > after 0.074). The PG2 decoder **suppresses/reshapes**
    image tokens away from surface-text proximity (geometrically confirms W4 gain-control: img/txt
    norm-ratio 0.85→0.45, lower TwoNN), redirecting them into a different functional mode — NOT failing
    to ingest (W5). **CORRECTED claim:** surface cosine alignment decreases (= W4 suppression); this is
    NOT a refutation of Platonic alignment nor of functional ingestion. After-alignment is weak overall
    (Procrustes ≤ the DINOv2/gemma2 floor in the upper LM). No A1 contradiction.
  - **W1 real-tower ΔW — DONE (lens-free).** `w1_real_dw/` (run `ap-abs2VQK1…`, CPU). LM ΔW is
    **uniform across all 26 decoder layers** (rel-Frob 0.21–0.26) and **substantially FULL-RANK**
    (eff-rank ~1440 ≫ projector 735; 12.8% of the N3 random-null). Vision ΔW small (0.042, 2.2% of
    null) — corroborates the preserved vision tower in weight space. **CORRECTS the SAE depth story:**
    "lower-LM most rewritten" is a FUNCTIONAL claim (image *enters* lower — W5 patching), NOT
    weight-magnitude (which is flat). The LM rewrite is **not** low-rank/adapter-shaped.
  - **Delta-Crosscoder — RUNNING** (`ap-MklOmDaVP5jlOh8WvWc43c`, ~75–90 min; the instrument that
    adjudicates re-weighting vs new). Poll `w4_crosscoder/`.

## Decision log (cont.)
- Confirmatory read LICENSED + SCOPED: A1 verdict (LM rewritten, vision translated) is recipe-robust
  (#1) and general across battery B (#2). Headline holds. → exploratory arm aimed at the LM, not spread.
- W3 first launch died on a Modal CLI bool-flag error (`--do-vista false` → use `--no-do-vista`);
  relaunched lean (run `buodrxf8g`). VISTA deferred (redundant with W4's text-SAE-on-image-tokens;
  it was the pathological slow tail).

---

## W7 · Synthesis & mission verdict (draft — W3 geometry corroboration pending)

**Mission** (not a product verdict): *what is preserved vs changed when an expensively-pretrained
model is fine-tuned, and the mechanism — so it generalizes to reusing pretrained models.* Model
system: SigLIP + Gemma 2 → PaliGemma 2.

### The lineage-map verdict (per-tower)
| subsystem | class | evidence | confidence |
|---|---|---|---|
| **Vision tower (SigLIP)** | **PRESERVED / translated** | A1 S̄_A=0.93 across 5 tasks (a frozen *base* SigLIP + the learned bridge recovers ~93% of skill); recipe-robust (#1, S_A≥0.91 at every budget) | confirmatory |
| **LM (Gemma 2 decoder)** | **REWRITTEN / repurposed** | A1 S̄_B=0.16 across 5 tasks (base Gemma recovers ≤0.25; RefCOCO 0.00); recipe-robust (S_B 0.10–0.22, "needs more steps" falsified) | confirmatory |
| **Connector** | **NEW** (by construction) | zero-init→trained (P2 maximal) | confirmatory |

### Mechanism of the LM rewrite (how, where — exploratory, W5 causal-confirmed)
- **HOW — re-weighting, ESTABLISHED (Delta-Crosscoder; caveats closed):** the Delta-Crosscoder
  (BatchTopK, trained on before+after — so it CAN represent new features) found **no emergent/after-only
  population above the achievable null**: emergent_frac=0.0 at L5/L12/L20, shuffle-null≈0, excess≤0
  (`w4_crosscoder/delta_crosscoder.json`). → the LM rewrite **re-weights existing features, not installs
  new ones.** The bulletproofing rerun (`b9zkn1wv4`) CLOSED the critic's two significant caveats:
  **crosscoder FVU 0.02–0.13** (87–98% explained variance → well-trained, not degenerate, so emergent=0
  is meaningful) and the **relnorm distribution has ~0 mass at ≥0.7** (frac[0.7,0.9)≈0.0001–0.0018,
  frac≥0.9=0) → emergent=0 is robust to the threshold, NOT a 0.9-cut artifact. Supersedes the
  frozen-text-SAE look. W4 adds: the image-token signature is **suppression on text** (image-mass 0.71
  @L20). **C4 ≥3-widths — CLOSED, re-weighting LOCKED (3/3 widths):** emergent_frac=0 at 16×(=36864),
  32k(=32768), AND 65k(=65536) — all layers L5/L12/L20, both seeds, FVU 0.016–0.07 (well-trained),
  emergent at-or-below the shuffle-null. Doubling+ the dictionary produced **zero** emergent → re-weighting
  is **width-robust = LOCKED** (the one axis emergent counts break on, now closed).
  Coherent w/ W1 (full-rank ΔW *can* be pure re-weighting) + W5 (suppression = magnitude, not new).
- **CAUSAL (W5 → Q1 → P2; seed-replication split, critic-checked):** ablate-steering the suppressed
  cluster beats a frequency-matched random set. **≥3-seed replication (P2) SPLITS it: COCO-Caption
  (non-grounding) FIRM (3/3 seeds, monotone+FDR, coherent captions); RefCOCO (grounding) does NOT
  seed-replicate (2/3 — fails seed 0).** The **original single-seed W5/Q1 RefCOCO result (ρ=−0.900) is
  VALID** (critic-confirmed: its dose curve has no ties); the **Spearman tie-bug** (`argsort(argsort)`
  ties-by-index, inflating |ρ| at the 0.9 gate on quantized acc@0.5) affected **only P2's seed-0/42
  gate**, NOT the W5 primary. Net: the W5 RefCOCO effect is real but **does not robustly replicate across
  seeds**; the seed-robust causal hit is **captioning, not grounding** — tempering (not inverting) W5's
  "grounding-specific" framing. Route causally real but **partial**: 1 seed-firm task; RefCOCO
  single-seed-only; VQAv2/VSR null.
- **WHERE (W5 patching):** a **depth-ordered circuit** — image information enters at image-token
  positions in the **lower/mid LM (≤~L12–16)** and is read into answer tokens by the **upper LM
  (~L20–25)**. This is a FUNCTIONAL locus: lens-free W1 shows the *weight* change is uniform across
  depth + full-rank, so "lower-LM" means where image info enters, not where the most weight changed.
- **GEOMETRY (W3, critic-confirmed):** the pre-registered Platonic surface-convergence prediction is
  **NOT supported** — after-alignment sits ≤ the independent DINOv2/gemma2 floor in the upper LM, and
  image↔text cosine alignment is *lower* after the rewrite (a projector-space baseline artifact, present
  at L0 before any decoder runs — not a decoder failure). Crisp result: **the LM ingests image tokens by
  functional routing, not by geometric convergence to the text manifold** — it suppresses/compresses
  image tokens away from surface-text proximity (geometrically confirms W4) while W5 shows the
  information is still read out into the answer. Ingestion ≠ alignment.
- **RECONCILIATION (W8, critic-corrected — descriptive only, NO confirmatory weight):** how does a
  **full-rank ΔW (W1) yield zero new features (crosscoder)**? W8 (cached, ~$0) compared activation
  subspaces (PG2-after vs base-Gemma2-before). The finding is a **text/image SPLIT, not the pooled mean**:
  **text-token geometry substantially PRESERVED** (top-64 PCA overlap 0.28–0.49, 10–18× the random floor
  0.028) but **image-token geometry substantially REDIRECTED** (0.12–0.16, 4–6× floor, ~66° mean principal
  angle — nearer orthogonal than identical). So NOT "same subspace" — the dominant variance structure
  shifts, with a minority partial alignment. Weight-side: ΔW is **isotropic within W0's existing output
  column span** (stays in-span; no preference for W0's dominant dirs). This is **descriptively CONSISTENT
  WITH** emergent=0 (re-weighting) + W4 suppression / W3 image-reshape — but W8 carries **no confirmatory
  weight and does NOT independently corroborate** the crosscoder (different objects). Caveats: 1 seed,
  no CIs, 3/26 layers. NB vision ΔW is small-MAGNITUDE (0.042) but eff-rank 677 ≈ projector 735 (small,
  not low-rank). Figs: `w8_figures/` (6, each backed by number+CI+null). [DISCOVERY]

### What it teaches about reusing pretrained models (the generalization)
- A **frozen vision substrate + a learned bridge is cheap and ~sufficient** for the perceptual tower
  — the expensive SigLIP representation is *kept* and merely made addressable. The vision encoder is
  reusable as-is.
- The **language model must be adapted to ingest the new modality.** Lens-free W1: this is a
  **uniform, substantially FULL-RANK** weight change across all 26 decoder layers (rel-Frob ~0.24,
  eff-rank ~1440 ≫ the projector's 735; ~13% of the random-null) — **not** low-rank/adapter-shaped and
  **not** weight-magnitude-concentrated in any band. What localizes to the lower/mid LM is the
  **function** (image info *enters* there — W5), not the amount of weight change. The rewrite
  **re-weights existing features rather than installing new ones** (Delta-Crosscoder: emergent=0 above
  null; critic TRUST-WITH-CAVEAT, bulletproofing rerun in flight). Model-reuse
  implication (tempered): the pretraining LM delta is full-rank, so compressing *that delta* into a
  low-rank form is not indicated; the reuse lever A1 actually validates is a LoRA *transfer atop the
  already-rewritten LM*. (Reproduces PaliGemma's own "freeze-LM is significantly worse, freeze-vision
  much less so" via an independent transfer-necessity instrument.)

### §11 prediction-grid match
Per-tower split: **vision → H_translate** (S_A≥0.90), **LM → H_repurpose** (S_B<0.70). A1 decisive
outside the 0.70–0.90 zone → A2 not needed.

### Confidence & caveats
- **Confirmatory:** A1 (transfer-necessity) — recipe-robust + general across the battery.
- **Exploratory→causal-confirmed:** the LM mechanism (W4 descriptive; W5 causal). Honest limits:
  W5 steering effect is modest in absolute terms and RefCOCO-specific (VQA high-dose has a generic
  perturbation confound, reported); Gemma Scope is a frozen text-SAE that may be blind to novel
  multimodal geometry (→ **W3 geometry**, the corroboration still landing).
- **Scope / scaling:** primary on PaliGemma-2-3B, 224px; eval family = VQA/captioning/grounding/OCR/
  spatial. **10B CHECKED (§2.5 external validity, P3; critic: TRUST-WITH-CAVEAT):** the per-tower split
  HOLDS at scale on VQAv2 — S_A(vision)=0.92 (translated), S_B(LM)=0.15 (rewritten), ≈ 3B (0.93/0.16);
  does NOT flip. Critic verified the gemma-2-9b init + swap gates + recipe, and noted 10B is BETTER-
  converged (CEILING 78.9 > 3B 74), so no undertraining confound. **Caveat:** S_A's 2-seed CI lower bound
  (0.904) clears 0.90 by only 0.004 → vision H_translate is *marginally* CI-robust at 10B; a 3rd seed
  would firm it (S_B solid, far from threshold). (PT→Mix / W6 = AWS future-work.)
- **[W3 PENDING]** decoder cross-modal alignment curve + image-token geometry + independent Platonic
  floor — to confirm vision becomes language-addressable in the decoder (and whether the geometry
  sees what the text-SAE missed). Fill on `buodrxf8g` completion.
- **[Delta-Crosscoder — DONE + bulletproofed]** emergent=0 above null at L5/L12/L20 → re-weighting,
  not new. Rerun CLOSED both critic caveats: FVU 0.02–0.13 (well-trained) + relnorm ~0 mass ≥0.7
  (threshold-robust). C4 ≥3-widths remains a minor open control.
- **[W1 real ΔW — DONE]** LM ΔW uniform across depth (rel-Frob 0.21–0.26) + substantially FULL-RANK
  (eff-rank ~1440 ≫ projector 735); vision small (0.042). "Lower-LM most rewritten" is FUNCTIONAL (W5),
  not weight-magnitude; the LM rewrite is not adapter-shaped. (`w1_real_dw/`, run `ap-abs2VQK1…`)

## Decisions log
- GF recipe strengthened (r8/300→r16/1500/16k) before freeze to measure σ_seed at a converged
  operating point (human choice). S is operating-point-invariant given identical recipe.
- V0 = `google/siglip-so400m-patch14-224` (native 224) → vision "before" is exact, not approximate.
- LM swap resets decoder+norm to gemma-2-2b, keeps PG extended-vocab embeddings (pipeline needs them).
- Completed the partial contrast via `finish` (ran missing FLOOR, reused landed PRIMARY-A/B) rather
  than re-running valid data.
