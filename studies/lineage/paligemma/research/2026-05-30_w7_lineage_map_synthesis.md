# W7 — Mission Verdict & Two-Tower Lineage Map

**Study.** PaliGemma 2 (SigLIP + Gemma 2) — "What does fine-tuning preserve / change when two pretrained towers become a VLM, and by what mechanism?"
**Workstream.** W7 (synthesis-only; no new compute). Maps the §11 prediction grid back to the mission (spec §1–§2.5, §7, §12).
**Date.** 2026-05-30.
**Discipline.** Append-only, provenance-first. Confirmatory anchors held to strong-inference standards via hierarchical fixed-sequence testing (spec §2.5). Enrichment legs (W3/W4/W8/W9/W10/GraftLM) carry **no confirmatory weight** — they enrich the mechanism story only. Every claim carries its caveat; DISCOVERY vs CONFIRMATORY vs NULL is labeled per finding.

---

## 0. Headline mission verdict

**The two towers do not survive fine-tuning the same way, and the asymmetry is the result.**

- **Language model: REWRITTEN — confirmatory and publishable.** The Gemma 2 substrate is not merely re-coordinated; its weights are restructured full-rank, uniformly across depth, to *ingest and gate* image tokens. The transfer-necessity anchor (A1) lands the LM in the **H_repurpose** regime (S̄_B = 0.16 ≪ 0.70), and an independent mechanism stack (W1 weight geometry, W4/W9 feature-level re-weighting, W5 causal, W8 subspace, GraftLM irreducibility) converges on the *how*: existing features are re-weighted and image tokens are gated, not new features installed; text geometry is preserved while image-token geometry is redirected.

- **Vision tower: PRESERVED (sparse-novelty sense) — coarse mechanism in hand, finer locus honestly OPEN.** A1 puts the vision-swap in the **H_translate** regime (S̄_A = 0.93 ≥ 0.90, recipe-robust, holds at 10B). W10's controlled mechanism test rejects vision-repurposing (ρ_novel^vis ≈ 0, width- and seed-stable, at the N3 floor). But W10's representational locus probes (Λ projector-jump, τ SigLIP–DINOv2 differential) were underpowered/confounded and resolve *nothing* about **where** or **why** the vision tower is reusable. That locus is logged as future work needing a **behavioral** instrument.

- **H_null is rejected for the LM** (A1 floor/ceiling separation, multi-instrument convergence, causal patching beats random) and **is not the operative reading for vision** (preservation is a positive A1 result + a controlled W10 null on the *repurposing* hypothesis, not a method-artefact null).

**One-line mission answer.** *When SigLIP + Gemma 2 became PaliGemma 2, the vision tower was largely preserved and re-addressed (cheap-reuse-favorable), while the language model was rewritten full-rank into an image-ingesting, gain-controlling reader (cheap-reuse-capped).* The translate↔rewrite balance is **tower-asymmetric**: reuse economics differ by subsystem.

---

## 1. Anchor decision (spec §2.1, §6 — confirmatory)

| Anchor | Estimand | Result | Decision-rule outcome |
|---|---|---|---|
| **A1 vision (PRIMARY-A, SigLIP+PG)** | S̄_A, transfer-necessity of vision before→after | **S̄_A = 0.93**, recipe-robust across 5 tasks; **10B: S_A = 0.92** (2-seed CI lower bound 0.904, clears 0.90 marginally) | S_A ≥ 0.90 → **H_translate** for vision |
| **A1 LM (PRIMARY-B, PG+Gemma2)** | S̄_B, transfer-necessity of LM before→after | **S̄_B = 0.16** | S_B < 0.70 → **H_repurpose** for LM |

**Hierarchy.** A1 is decisive and does **not** land in the 0.70–0.90 indeterminate zone for either tower, so the A2 tie-breaker is **not consulted** as the deciding test. A2/W4 enter as mechanism enrichment only (spec §2.5: no enrichment leg can overturn a confirmatory anchor). The two towers are reported as **separate anchor outcomes** because A1 is per-tower by construction (CEILING/PRIMARY-A/PRIMARY-B/FLOOR).

**Anchor caveats (carried, not buried).**
- A1 primary used a single task (VQAv2) in the headline; S̄ over the full battery B is the actual estimand. The battery-B generalization (#2 robustness criterion) passes.
- 10B external-validity check **passes but marginally** (S_A 2-seed CI lower bound 0.904); a 3rd seed would firm it. Claim is scoped: vision-preservation holds at 3B and replicates once at 10B; no claim beyond.

---

## 2. Two-tower lineage map

Schema per spec §7.0 (subsystem · concept · site · class · effect+CI · null-excess/FDR · causal · status · κ). A finding is **confirmed** only with status=confirmed **and** causal=y **and** FDR-pass. The rows below are the synthesis-level map; per-finding evidence and caveats are in §3.

### 2A. Language model — REWRITTEN

| subsystem | concept | site | class | effect (+CI where available) | causal | status |
|---|---|---|---|---|---|---|
| LM (whole) | transfer-necessity of init | A1 PRIMARY-B | **rewrite** | S̄_B = 0.16 | n (necessity test) | **confirmed** (A1) |
| LM weights | ΔW depth profile | all 26 decoder layers | **rewrite (uniform)** | rel-Frob 0.21–0.26, eff-rank ~1440 ≫ projector 735 | — | discovery (W1) |
| LM features | emergent-feature install | L5/L12/L20 crosscoder | **re-weight, not create** | emergent_frac = 0 (width-robust 16×/32k/65k) | partial (steer) | discovery (W4) |
| LM features | output-distribution fidelity of crosscoder | L5/L12/L20 | (instrument check) | cc_recon R_KL 0.973–0.986 ≫ cc_error 0.013–0.033 | — | enrichment (W9) |
| LM circuit | image-token ingest→read | lower/mid L≤~12–16 ingest, upper L20–25 read | **suppress / gate (gain-control)** | COCO-Caption ablation>random 3/3 seeds; RefCOCO 2/3 (not seed-robust) | **y (patch/ablate)** | **confirmed (COCO-Caption only)** / discovery (RefCOCO) |
| LM geometry | text-token manifold | L5/L12/L20 | **preserve** | subspace overlap 0.28–0.49 (10–18× floor) | — | discovery (W8) |
| LM geometry | image-token manifold | L5/L12/L20 | **redirect / warp** | overlap 0.12–0.16 (~66° mean angle); ΔW isotropic in W0 span | — | discovery (W8) |
| LM (graft) | modality-install irreducibility | decoder weights, prompt positions | **rewrite (full-rank, heavy-tailed)** | rank-8 closes 58% KL gap but 0–15% capability; eff-rank ~1440 | n (no-retrain SVD family) | discovery (GraftLM) |

### 2B. Vision tower — PRESERVED (sparse sense), locus OPEN

| subsystem | concept | site | class | effect (+CI) | causal | status |
|---|---|---|---|---|---|---|
| Vision (whole) | transfer-necessity of init | A1 PRIMARY-A, +10B | **preserve** | S̄_A = 0.93; 10B 0.92 (CI lb 0.904) | n (necessity test) | **confirmed** (A1) |
| Vision weights | ΔW magnitude | vision tower | **preserve** | rel-Frob 0.042 (eff-rank 677 ≈ projector 735: small, not low-rank) | — | discovery (W1) |
| Vision features | novel-direction install | x16/x32 saev | **preserve (sparse sense)** | ρ_novel^vis ≈ 0 (x16 .000109 / x32 .000072, width+seed-stable, at N3 floor) | n | **NULL on repurposing** (W10) |
| Connector | "bridge installs" novelty | projector | **inconclusive** | Λ jump 0.0055, overlapping CIs → repudiated label | n | **INCONCLUSIVE** (W10) |
| Vision↔DINOv2 | text-concept alignment | SigLIP vs DINOv2 floor | **confounded** | τ differential −0.0379 (dim-SNR/processor/DINOv2-non-neutrality) | n | **CONFOUNDED** (W10) |
| Vision | "why reusable" mechanism | — | **OPEN** | not identified | — | future work |

---

## 3. Per-workstream evidence table (workstream → finding → class → caveat)

| WS | Finding (terse) | DISCOVERY / CONFIRMATORY / NULL | Caveat (carried) |
|---|---|---|---|
| **A1** | Vision TRANSLATED (S̄_A 0.93, 10B 0.92); LM REWRITTEN (S̄_B 0.16, full-rank ΔW) | **CONFIRMATORY** (recipe-robust, generalizes across battery B, 10B passes) | Single-task primary (VQAv2); S̄ over battery is estimand. 10B CI lb 0.904 — marginal; 3rd seed would firm. |
| **W1** | LM ΔW uniform across all 26 layers (rel-Frob 0.21–0.26), eff-rank ~1440 ≫ projector 735; vision ΔW small (0.042) | DISCOVERY | "Lower-LM most rewritten" is FUNCTIONAL (W5 patching), not weight-magnitude; lens-free, not SAE-dependent. SHA-pin TODO on base-init revision. |
| **W3** | Image↔text cosine alignment LOWER after rewrite = projector-space artifact at L0, NOT decoder failure; decoder reshapes image tokens away from text-likeness (confirms W4 gain-control); ingestion is functional routing, not geometric convergence | DISCOVERY (critic-corrected) | Platonic surface-convergence prediction NOT supported; after-alignment ≤ DINOv2/gemma2 floor in upper LM. |
| **W4** | emergent_frac = 0 at L5/L12/L20 → re-weighting existing features, not new installs; image-token suppression on text (image-mass 0.71 @L20) | DISCOVERY | Frozen text-SAE may be blind to novel multimodal geometry. Width-robustness (C4, ≥3 widths) closed: emergent=0 at 16×/32k/65k. |
| **W5** | Gain-control survives causal test; suppressed-cluster ablation beats random; circuit = lower/mid ingest (≤~L12–16) → upper read (L20–25) | **CONFIRMATORY for COCO-Caption (3/3 seeds); DISCOVERY for RefCOCO (2/3, not seed-robust)** | Seed-robust hit is non-grounding (COCO-Caption); RefCOCO single-seed-only. Effects modest absolute; VQAv2/VSR null; high-dose generic-perturbation confound disclosed. |
| **W8** | Text-token geometry PRESERVED (overlap 0.28–0.49, 10–18× floor); image-token REDIRECTED (0.12–0.16, ~66°); ΔW isotropic in W0 span | DISCOVERY (descriptive) | NO confirmatory weight; different objects from crosscoder; 1 seed, no CIs, 3/26 layers; vision eff-rank 677 ≈ projector 735 (small, not low-rank). |
| **W9** | Independent BatchTopK Diff-SAE agrees change lies within span of pre-existing features; crosscoder KL-faithful (cc_recon ≫ cc_error) | **ENRICHMENT only** (prereg §2 hierarchy) | **R_KL is output-distribution fidelity, NOT capability fidelity** (see §4 hedge). Scalar-level cross-instrument check, not feature-level. 96.4% image tokens; R_KL text-only on-distribution; sparse k=100. |
| **W10** | ρ_novel^vis ≈ 0 (rejects H_vision-repurposed); vision preserved in sparse-novelty sense; Λ projector-jump inconclusive; τ confounded; "why reusable" NOT identified | **NULL on mechanism (controlled); positive on PRESERVATION** | FVU 0.18–0.22 leaves DENSE re-weighting untested, no R_KL bound. Λ weak lexical anchor (overlapping CIs). τ confounded (dim-SNR/processor/DINOv2 non-neutrality). H_already-readable UNRESOLVED. Enrichment only. |
| **GraftLM** | Modality-install is information-rich, irreducible to cheap low-rank graft: full-rank (eff-rank ~1440), heavy-tailed in function space (rank-8 closes 58% KL gap, capability cliff 0–15%); **KL-closure ≠ capability** | DISCOVERY (no-retrain SVD family) | Base-init revision unverified (G0 moot, W1 SHA-pin TODO). KL-closure is divergence not capability; prompt positions, decoder weights only. RefCOCO N=1975, TextVQA N=2000, COCO deferred. Heavy-tail reading extrapolates past rank-1024 (curve never plateaus). Trained adapters (E-Q1) are a separate ceiling test. |

---

## 4. Corrected GraftLM integration

GraftLM's headline — **cheap no-retrain graft does not install capability** — confirms H_high (irreducible install) and F2 (full-rank dense reweighting), and supplies the LM-rewrite story its functional-irreducibility leg. It is integrated here **with the literature scaffolding corrected to match the journal's own post-hoc CORRECTION box** (the body text had still carried superseded framing; the source corrections are applied — see the GraftLM journal edits):

- **(a) STRIKE "Biderman provably decouples".** The claim that a paper proves "KL provably decouples from accuracy" was **fabricated** (no such theorem; Biderman is purely empirical, cited only for the 10–100× full-FT-vs-LoRA rank gap). Corrected reading: KL↛capability is our **novel empirical** finding, *consistent-with* (not predicted-by) the literature.
- **(b) RE-ATTRIBUTE "Si et al. 2025" → "Si et al. (2409.01035)".** Forward-dated typo; the paper argues top-k SVD directions are *not* the task-specific ones, which (read correctly) *supports* the cliff and predicts ΔR_cap(top-k − rand) ≤ 0.
- **(c) DEMOTE Zeng-Lee (and Schaeffer) from "predicted-by" to "consistent-with".** Zeng-Lee's d/2 ≈ 1152 is an **expressivity ceiling**, a dimensional coincidence with our participation-ratio eff-rank 1440 — not a theory that pins our budget. Schaeffer's "mirage" is **inverted** relative to our case (it needs a latent rising signal a continuous metric recovers; our 0/12 `<loc>` is genuine absence = his *excluded* case), so the metric-confound check *rules out* the confound rather than invoking Schaeffer.
- **(d) FIX cross-modal layer claim.** Cross-modal Information Flow (2411.18620) shows cross-modal integration peaks in **MIDDLE** layers (~L10–16), **not late**. This *agrees* with W5's lower/mid-LM ingest locus; the prior "late-layer localized" framing was wrong.

**Net effect on the mission story.** GraftLM strengthens the LM-rewrite verdict (full-rank, heavy-tailed, functionally irreducible) **without** borrowing predictive authority from papers that do not actually predict our result. The cliff is a citable information-floor, honestly framed as a novel empirical finding.

**The W9 KL-faithful ≠ capability-faithful hedge.** W9's "crosscoder behaviourally faithful" wording must be read as **KL-faithful**: R_KL measures reconstruction of the output *distribution* (KL between true and patched logits on text tokens, on-distribution), **not** downstream task capability. GraftLM's capability readout is the proof this distinction is load-bearing: rank-8 graft closes 58% of the R_KL gap yet delivers ~0% RefCOCO capability. So W9 supports W4's emergent_frac=0 **on the output-distribution axis**, and nothing stronger.

---

## 5. Honest open questions & publishable boundary

**PUBLISHABLE (LM story — confirmatory backbone + converging mechanism):**
- A1: vision TRANSLATED / LM REWRITTEN (confirmatory, recipe-robust, 10B-replicated).
- W1: depth-uniform full-rank LM ΔW (eff-rank ~1440 ≫ projector).
- W4 + W9: re-weighting of existing features, not augmentation (emergent_frac=0, width-robust; KL-faithful cross-instrument check).
- W5: causal gain-control circuit (lower/mid ingest → upper read), **with the seed-honest scope** — COCO-Caption firm (3/3), RefCOCO single-seed (2/3, not seed-robust).
- W8: text preserved / image redirected (descriptive support, no confirmatory weight).
- GraftLM: functional irreducibility of the modality install (corrected framing).

**"PRESERVED, coarse mechanism, finer locus OPEN" (vision story — bank the preservation, log the locus):**
- BANK: A1 S̄_A = 0.93 (translate) + W10 ρ_novel^vis ≈ 0 (controlled rejection of vision-repurposing). Vision is preserved in the sparse-novelty sense.
- OPEN — logged as future work: **where** in the vision tower / connector preservation holds, and **why** vision is reusable. W10's Λ (projector jump) and τ (SigLIP–DINOv2 differential) were **representational, underpowered, and confounded**; the "bridge-installs" code label is repudiated. The vision locus needs a **BEHAVIORAL instrument** (e.g. a causal vision-patch / steering test), not a representational alignment probe. W10-v2 (contextual text anchor, PCA-to-common-dim Procrustes, N3-random τ floor, paired permutation test on Λ) is the documented one-shot refinement if the finer locus is pursued — but the coarse answer (preserved, not repurposed) is already in hand.

**Three honesty caveats that must travel with every external statement:**
1. **Vision locus is unresolved.** Preservation is established; the mechanism of reuse is not. Do not claim a vision locus.
2. **Dense re-weighting is untested for vision.** W10 sparse FVU 0.18–0.22 leaves dense re-weighting unbounded; there is no R_KL bound on vision (unlike the LM, where W9 bounds it on the output-distribution axis). "Preserved" = sparse-novelty sense only.
3. **KL-faithful ≠ capability-faithful.** Every instrument fidelity claim (W9) is output-distribution fidelity. Capability fidelity is a separate, stronger bar that GraftLM shows is *not* implied.

**NOT publishable as a positive claim:** any vision *mechanism/locus* claim (W10 Λ/τ inconclusive/confounded); RefCOCO grounding causality as seed-robust (it is 2/3); Platonic surface-convergence (W3 not supported); any capability-fidelity claim from W9 R_KL.

---

## 6. Provenance

Synthesis of: A1/W1/W3/W4/W5/W8 (`2026-05-26_lineage_journal.md`), W9 (`2026-05-29_w9_diffsae_result.md`), W6 (`2026-05-30_w6_ptmix_result.md`), W10 (`2026-05-30_w10_vision_result.md`, frozen `w10-vision-prereg` @ `e57447d`), GraftLM (`2026-05-29_graftlm_journal.md`, citations corrected at source). Adversarial-critic-checked per workstream. Master spec `2026-05-26_paligemma_before_after_interp_spec.md` §7/§2.5. No new compute (synthesis-only).
