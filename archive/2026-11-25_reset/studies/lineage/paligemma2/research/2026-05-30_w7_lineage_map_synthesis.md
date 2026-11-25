# W7 — Mission Verdict & Two-Tower Lineage Map

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Study.** PaliGemma 2 (SigLIP + Gemma 2) — "What does fine-tuning preserve / change when two pretrained towers become a VLM, and by what mechanism?"
**Workstream.** W7 (synthesis-only; no new compute). Maps the §11 prediction grid back to the mission (spec §1–§2.5, §7, §12).
**Date.** 2026-05-30.
**Discipline.** Append-only, provenance-first. Confirmatory anchors held to strong-inference standards via hierarchical fixed-sequence testing (spec §2.5). Enrichment legs (W3/W4/W8/W9/W10/GraftLM) carry **no confirmatory weight** — they enrich the mechanism story only. Every claim carries its caveat; DISCOVERY vs CONFIRMATORY vs NULL is labeled per finding.

---

## 0. Headline mission verdict

**The two towers do not survive fine-tuning the same way, and the asymmetry is the result.**

- **Language model: REWRITTEN — confirmatory and publishable.** The Gemma 2 substrate is not merely re-coordinated; its weights are restructured full-rank, uniformly across depth, to *ingest and gate* image tokens. The transfer-necessity anchor (A1) lands the LM in the **H_repurpose** regime (S̄_B = 0.16 ≪ 0.70), and an independent mechanism stack (W1 weight geometry, W4/W9 feature-level re-weighting, W5 causal, W8 subspace, GraftLM irreducibility) converges on the *how*: existing features are re-weighted and image tokens are gated, not new features installed; text geometry is preserved while image-token geometry is redirected. **W11 (behavioral, DISCOVERY) adds the functional cost:** the rewrite does **not** preserve free-standing text competence — PG2-pt's LM scores at MMLU-5-shot **chance** (23.9% in-distribution with a blank image, 25.4% text-only, vs base gemma-2-2b 53%; 9× base perplexity), and a blank-image diagnostic **rejects** the text-only-OOD explanation (capability does not recover in PG2's native image-token forward; decoder-reset BEFORE recovers to 48.8% in the same forward). This is the sharpest program instance of *features/geometry preserved ≠ capability preserved* (the GraftLM/W9 KL ≠ capability lesson, now on the forgetting axis): text features persist in a preserved subspace, but the re-weighting/gain-control left the free-standing text-QA function gone. **W12 (weight-decomposition, DISCOVERY) measures the *form* of the re-weighting:** decomposing the LM ΔW in W_before's SVD basis against a matched-random null, the change is **MIXED, gain-enrichment-dominated** — exact-gain is **18× its random baseline** (E_gain 17.96, 182/182 matrices; the single most anomalous weight feature, yet only ≈0.5% of absolute energy), routing is **1.37×** structured (≈50% of in-span energy), and out-of-span sits **at the dimension-counting null** (¬H_new, 0/7 types — consistent with W8 in-span, not a replication). Causally (§6C), the *enrichment-anomalous* gain is **not** the functional carrier: **text-forgetting is routing-carried** (routing-only reconstruction R_cap_forget 0.98 vs gain-only 0.30) and the **multimodal install requires the out-of-span component** (in-span reconstruction recovers **0/300** RefCOCO vs 0.33 full). *Enrichment ≠ energy ≠ function* — the magnitude≠function lesson on the weight-decomposition axis.

- **Vision tower: PRESERVED (sparse-novelty sense); the CONNECTOR locus now behaviorally characterized, the vision-tower locus still OPEN.** A1 puts the vision-swap in the **H_translate** regime (S̄_A = 0.93 ≥ 0.90, recipe-robust, holds at 10B). W10's controlled mechanism test rejects vision-repurposing (ρ_novel^vis ≈ 0, width- and seed-stable, at the N3 floor); W10's representational locus probes (Λ, τ) were underpowered/confounded. **W11 Leg B (behavioral, DISCOVERY) supplied the behavioral instrument W10 lacked:** SVD-ablating the PG2-mix connector shows task-relevant information is **diffuse** — distributed across the top ~200–300 of 1152 singular directions (knee ~256; top-8 ablation ≈ random floor; bottom-128 inert), **not concentrated in a few "bridge-install" directions** → leans **H_already-readable** (the connector re-addresses pre-existing SigLIP structure rather than installing readability). This characterizes the *connector* locus (scoped to PG2-mix, pt→mix projector drift 0.327); **where/why the vision-tower itself is reusable remains open** (needs a vision-tower causal-patch instrument).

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
| **W11-A** | LM forgetting axis: rewrite did NOT keep free-standing text capability — PG2-pt LM at MMLU-5-shot chance (23.9% in-dist / 25.4% text-only vs base 53%, S_text 0.028; 9× ppl), genuine NOT OOD (blank-image diagnostic: AFTER stays at floor, decoder-reset BEFORE recovers to 48.8%) | DISCOVERY (behavioral) | PG2-**pt** (the lineage subject). Scoped to free-standing text knowledge-probe + fluency (grounded language retained: VQAv2 0.84). features/geometry preserved ≠ capability preserved. Critic-adjudicated (OOD rejected). Enrichment only. |
| **W11-B** | Bridge locus: connector is a DIFFUSE re-basis — task info spread across top ~200–300 of 1152 SVD directions (knee ~256; top-8≈random floor; bottom-128 inert), no few-direction "install" → leans **H_already-readable** | DISCOVERY (behavioral; controls validated: all-ablate kills, N4 collapses, random=weak floor) | PG2-**mix** connector (pt→mix drift 0.327; not transferred to pt). Necessity-of-directions ≠ already-readable proof. COCO excluded from vote (corpus). CIDEr whitespace-tokenized (relative drop). Enrichment only. |
| **W12** | Form of the LM re-weighting (base→pt, 182 decoder matrices, vs matched-random null): **MIXED, gain-enrichment-dominated** — E_gain **18×** (182/182), C_route **1.37×** (177/182), out-of-span at the dimension-counting null (**¬H_new**, 0/7 types; consistent with W8). §6C causal: text-forgetting **routing-carried** (R_cap_forget 0.98 vs gain 0.30), multimodal install **needs out-of-span** (in-span recon **0/300** RefCOCO vs 0.33 full) | DISCOVERY (weight-space + causal; controls: null calibrated to analytic, planted splits=1.0, N1 identity=0; harness + result critics on a different base model) | base→pt LM (pt→mix logged secondary). **Enrichment ≠ energy ≠ function** (gain ≈0.5% of energy). OOS-necessity rules out in-span sufficiency, not OOS specialness. RefCOCO gain-vs-routing INVALID (in-span at floor). No confirmatory weight; enrichment only. |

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
- **W11-A: the rewrite is functionally costly — PG2-pt's LM forgets free-standing text capability** (MMLU chance, 9× ppl, genuine not OOD). DISCOVERY/behavioral; the cleanest demonstration that the program's "re-weighting, features preserved" (W4/W8/W9) does NOT imply capability preservation. Reframes the LM story from "rewritten" to "rewritten **and functionally re-specialized** — text-QA capability traded for grounded multimodal reading."

**"PRESERVED; connector-locus behaviorally characterized, vision-tower-locus OPEN" (vision story):**
- BANK: A1 S̄_A = 0.93 (translate) + W10 ρ_novel^vis ≈ 0 (controlled rejection of vision-repurposing). Vision preserved in the sparse-novelty sense.
- **W11-B (behavioral) characterizes the CONNECTOR locus:** the bridge is a **diffuse re-basis** (knee ~256/1152, bottom-128 inert) → leans **H_already-readable** (re-addresses pre-existing SigLIP structure, no few-direction install). Scoped to PG2-mix (pt drift 0.327). This is the behavioral instrument W10 lacked, now delivered for the *connector*.
- STILL OPEN: **where in the vision-tower itself** preservation holds and **why** it is reusable — W11 tested the connector, not the SigLIP tower. A vision-tower causal-patch instrument remains future work. W10-v2 (Λ/τ refinement) is the documented one-shot representational refinement if pursued; W11-B already supersedes the connector half of that question behaviorally.

**Four honesty caveats that must travel with every external statement:**
1. **Vision-tower locus is unresolved.** Connector is now behaviorally characterized (W11-B, diffuse, scoped to mix); the SigLIP-tower reuse mechanism is not. Do not claim a vision-tower locus.
2. **Dense re-weighting is untested for vision.** W10 sparse FVU 0.18–0.22 leaves dense re-weighting unbounded; no R_KL bound on vision. "Preserved" = sparse-novelty sense only.
3. **KL-faithful ≠ capability-faithful** (W9) — and **features/geometry-faithful ≠ capability-faithful** (W11-A, the forgetting axis). Capability is a separate, stronger bar that neither distributional fidelity nor preserved geometry implies.
4. **W11 leg scoping:** Leg A is PG2-pt + free-standing text knowledge-probe/fluency (grounded language retained); Leg B is the PG2-mix connector (not pt).

**NOT publishable as a positive claim:** any vision-*tower* mechanism/locus claim (W10 Λ/τ confounded; W11-B is connector-only, mix-only); RefCOCO grounding causality as seed-robust (2/3); Platonic surface-convergence (W3); any capability-fidelity claim from W9 R_KL; W11-A as "all language forgotten" (scoped to free-standing text-QA/fluency).

---

## 6. Provenance

Synthesis of: A1/W1/W3/W4/W5/W8 (`2026-05-26_lineage_journal.md`), W9 (`2026-05-29_w9_diffsae_result.md`), W6 (`2026-05-30_w6_ptmix_result.md`), W10 (`2026-05-30_w10_vision_result.md`, frozen `w10-vision-prereg` @ `e57447d`), **W11 (`2026-05-31_w11_behavioral_closure_result.md`, frozen `w11-behavioral-prereg` @ `3374082`; behavioral Leg A LM-forgetting + Leg B connector-locus)**, **W12 (`2026-05-31_w12_gain_routing_result.md`, frozen `w12-gain-routing-prereg` @ `0f4d81b`; gain/routing/out-of-span weight decomposition + §6C causal reconstruction)**, GraftLM (`2026-05-29_graftlm_journal.md`, citations corrected at source). Adversarial-critic-checked per workstream (W11 + W12 on a different base model; W11's Leg-A OOD confound was critic-raised and diagnostic-rejected; W12's harness + result both critic-gated). Master spec `2026-05-26_paligemma_before_after_interp_spec.md` §7/§2.5. W11+W12 added compute (AWS, ~8 + ~3 GPU-h); all prior workstreams unchanged.
