# PRE-REGISTRATION — W10 / Vision-tower mechanism: what does "translation" mean?

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**The LM rewrite is mechanistically mapped (W1/W4/W5/W9/GraftLM). The vision tower is not. A1
says vision is "translated" (S̄_A = 0.93) — but we have no mechanism for it. This closes that
half of the lineage map: is the pretrained vision encoder cheaply reusable because the
reusability is *already in SigLIP*, or because the *bridge installs* it?**

- **Status:** PRE-REGISTRATION, frozen before the real cross-encoder concept contrast is computed
  (§9). Post-freeze **exploratory extension** of the master spec — executes the deferred
  vision-side of §7 W4 (saev/VISTA) + the W9-amendment USAE/VL-SAE legs, as one workstream **W10**.
  Carries **NO confirmatory weight** (parent §2.5 hierarchy): it can enrich/qualify the W7
  mechanism synthesis (especially F6) but cannot overturn anchors A1/A2.
- **Parent spec (frozen):** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`
  (commit `80b1167`). Inherits §2.0 discovery/confirmation split, §4 control trinity, §5 SAP,
  §6 blind protocol, §7.0 lineage-map schema.
- **Sibling pre-regs (instruments + discipline reused):** `2026-05-28_w9_diffsae_prereg.md`
  (the emergent-yardstick + sealed-half + R_KL discipline, freeze `3d682da`);
  `2026-05-30_w6_ptmix_prereg.md` (model-pair swap pattern).
- **Freeze of record:** tag `w10-vision-prereg` at the commit recorded at §9 step 3, UTC-stamped,
  before any real cross-encoder concept readout is observed. Pipeline developed on control data
  only.
- **Compute:** AWS `pg` launcher. Budget ~12–20 GPU-h (parent §8.5 W9-amendment row). Fail-fast
  preflight (§9 step 1) — incl. the **SigLIP-init match gate**, which also closes the base-init
  confound GraftLM flagged on the *Gemma* side.
- **Design doctrine (inherited):** Platt strong inference · blind analysis · controls-beat-null
  (never zero) · ICH E9 estimand discipline · provenance-first · causal/quantitative claims
  backed by number + CI + null before any figure.

> **Provenance discipline (parent CLAUDE.md).** No baseline number is baked into prose. The W1
> vision ΔW (0.042), A1 S̄_A (0.93), and projector eff-rank (735) used as anchors are **recomputed
> from their artifacts** (`w1_real_dw/`, `a1_battery/aggregate.json`, `w1_controls/`) at analysis
> time and cited with the read-time SHA — never transcribed from the journal.

> **Split-enforcement (recurring-bug guard).** The discovery↔confirmation split is enforced through
> a single tested `enforce_split()` utility. The "held tensor captured but never used" bug hit
> **W9 v1 AND GraftLM E4** — two independent occurrences = systemic. W10 routes every split through
> the shared utility; the §9 preflight asserts a non-empty, disjoint held set before any unblind.

---

## AMENDMENT — τ scope correction (pre-freeze, 2026-05-30)

Applied before any threshold freeze; supersedes the original §2.4(1)/§3/§6.1/§11 framing of **τ**
where they conflict. Reason: the original τ committed a **category error**. USAE (Thasarathan et
al.) is cross-*model* but all-*vision* (DINOv2/SigLIP/ViT); its published "text-aware" concept =
a *visual* concept that fires on images containing **rendered text/letters** (OCR-shape concepts)
— there is **no language model anywhere**. The original τ silently imported the stronger sense
(concepts firing on actual LM text-token activations), which vision-only USAE cannot produce.

Two senses, different strength:
- **Vision-native (weak):** "SigLIP has OCR-shape concepts DINOv2 lacks." Real but largely
  *expected* of an OCR-capable encoder — does **not** establish "SigLIP is semantically
  half-linguistic."
- **Cross-modal (strong):** "SigLIP concept directions align with the language model's
  representation of the same meaning." This is the mission-relevant sense (the actual reason
  translation can be cheap, S̄_A = 0.93).

Corrections (all carry NO confirmatory weight; this is an enrichment workstream):
1. **τ is DEMOTED from headline/MDE to enrichment.** The sole decisive H_already-readable vs
   H_bridge-installs cut is the **Λ locus** (§6.4, pre- vs post-projector text-concept alignment
   via the text-SAE/VISTA) — already cross-modal and free of this ambiguity. The headline
   conclusion stands on Λ regardless of how τ lands.
2. **τ instrument = post-hoc text probe, DINOv2-anchored** (NOT vision-only USAE). "text-aware" =
   a vision concept / patch-activation aligns with Gemma's text-token representation of the
   matched concept, **above the DINOv2 pure-vision floor**. **Report the SigLIP − DINOv2
   DIFFERENTIAL, never the absolute** (the differential controls for "any vision encoder would
   show this"; the absolute is not interpretable). The result MUST state, in one line, **which
   sense** (vision-native-weak vs cross-modal-strong) the measured number supports — so a reader
   cannot hear the strong claim from a weak measurement. VL-SAE (arXiv:2510.21323, already in the
   §Appendix refs) is the cleaner instrument for τ if budget allows.
3. **USAE descoped.** It cannot serve the mission-relevant (cross-modal) τ, and saev already
   covers ρ_novel^vis (§6.2) — so the heavy joint-dictionary integration buys nothing here.
   Reuse `decoder_alignment` (W3 cross-modal alignment + Platonic floor) + the DINOv2 floor.

Unchanged: ρ_novel^vis (§6.2, saev) and the Λ locus (§6.4) — the decisive cut and its
corroborators are untouched by this correction.

---

## 1. Mission tie-in, question, competing hypotheses

**Mission tie-in.** The lineage map is LM-heavy. We can say *how* the LM was rewritten in fine
mechanistic detail, but for the vision tower we have only a behavioural verdict (A1: not necessary
to change → "translated/preserved") plus a weight fact (W1: ΔW small, 0.042). **We do not know
what "translated" means, nor why a pretrained vision encoder is ~93% reusable.** That "why" is
exactly a *reusing-pretrained-models* insight — the mission's generalisation target.

**Question.** Decompose "translation" into a **locus** question: is the image→language readability
**pre-existing in SigLIP** (the encoder is already half-linguistic, the bridge merely reads it), or
**installed by the connector** (SigLIP is not text-aligned until the projector transforms it)?

**Competing hypotheses + falsification table.**

| Hypothesis | Mechanism of "translation" | Killed by |
|---|---|---|
| **H_already-readable** | SigLIP was contrastively pretrained against text → already carries text-aligned concepts a pure-vision encoder lacks; the VLM keeps the vision tower ~fixed and the bridge **reads pre-existing structure** | SigLIP-base text-aware-concept fraction ≤ the DINOv2 pure-vision floor (§6.1) |
| **H_bridge-installs** | SigLIP features are **not** text-aligned until projected; the "translation" lives in the connector (the zero-init→trained projector, P2-maximal, eff-rank 735) | text-concept alignment is already present in SigLIP-base patch acts **before** the projector (§6.4 locus jump absent) |
| **H_vision-repurposed** | despite small ΔW, the late vision layers acquire load-bearing new structure during PG training | vision emergent_frac ≤ null **and** PG2-vision ≈ SigLIP-base in concept content (§6.2) |
| **H_null** | measured cross-encoder concept differences are within method-seed / random-encoder noise | concept-sharing + emergent effects exceed the N3/N4 floors at pre-set FDR |

H_already-readable and H_bridge-installs make **opposite** predictions on the §6.4 *locus*
measurement (pre- vs post-projector text-concept alignment) — that is the crucial cut (§2.4).

**Why both outcomes are valuable.** *Already-readable* explains S̄_A=0.93 mechanistically (contrastive
pretraining front-loads the linguistic structure) and yields a clean reuse rule. *Bridge-installs*
relocates the "translation" cost into the connector and makes the projector the object of study.
Either way the vision half of the lineage map gets a mechanism.

---

## 2. Estimand (ICH E9 attributes, explicit)

- **Population:** the **vision probe manifest** (§4) — natural images spanning PG task types
  (caption / OCR / VQA / referring / spatial), held-out / post-PG-cutoff where possible, **disjoint
  from battery B** (feature discovery↔validation firewall, parent §5.1); plus a synthetic
  controlled-stimulus set (hue / count / x-y / OCR-index) for the optional manifold leg.
- **Treatment (objects contrasted):** the representation source — **{DINOv2 (pure-vision floor),
  SigLIP-base (V₀), PG2-vision (V₁)}** — and the **representation point** — pre-projector patch
  embeddings vs post-projector visual tokens.
- **Variables (four pre-registered readouts):**
  1. **Text-aware-concept fraction** `τ(encoder)` — fraction of USAE concepts that fire jointly on
     visual *and* textual stimuli, per encoder, **relative to the DINOv2 floor**.
  2. **Vision emergent fraction** `ρ_novel^vis` — PG2-vision vs SigLIP-base, the W9 yardstick
     (out-of-span energy beyond N3 + direct-activation cross-check) on the vision tower.
  3. **VISTA semantic coherence** `κ` — do *projected* visual tokens fire coherent text-concepts
     (auto-interp coherence vs a random-patch floor).
  4. **Translation locus** `Λ` — text-concept alignment of SigLIP-base patch acts (pre-projector)
     vs PG2 visual tokens (post-projector); the jump (if any) localises where readability appears.
- **Intercurrent events:** a degenerate USAE/SAE (FVU outside the accepted band, dead-latent or
  dead-concept fraction above the pre-set bound) is a failed fit → refit; a never-converging fit is
  scored worst-case for its readout, never silently dropped.
- **Summary measures:** each readout with nonparametric bootstrap 95% CI; the **DINOv2 floor** is
  the reference for `τ`; per-encoder / per-point reported individually (no pooling).

---

## 3. Instruments and what each adds

**Primary — USAE** (Universal Sparse Autoencoder; Thasarathan et al., ICML 2025, 2502.03714).
One shared concept space jointly reconstructing **{DINOv2, SigLIP-base, PG2-vision}** activations,
with per-model encoders/decoders. Reads: (a) `τ` — does SigLIP carry **text-aware** concepts
DINOv2 lacks (the published USAE finding; if it replicates here it *is* evidence for
H_already-readable); (b) `ρ_novel^vis` — does PG2-vision differ from SigLIP-base in concept content
(the W9 emergent-yardstick on the vision tower). DINOv2 is the built-in **pure-vision floor**
(self-distilled, not text-trained) so `τ` is measured against a real reference, not zero.

**Corroborating — VISTA** (2605.24946). Encode the *projected* visual tokens with Gemma's *text*
SAE → "what text-concept does Gemma think this patch is." Reads `κ` and feeds `Λ`. **Scope note
(honest):** VISTA was the pathological slow tail in the original W3 launch; here it is **time-boxed
and narrowed** to the projected-token coherence readout, with a faster fallback (saev-on-projected,
below) if it does not fit the budget. It is corroboration, not the decisive cut.

**Corroborating — saev** (2502.06755). A direct SAE on SigLIP-base vs PG2-vision activations as an
independent check on `ρ_novel^vis` (instrument-diversity, mirroring how Diff-SAE corroborated the
crosscoder in W9). Cheap; also supplies the pre-projector side of the `Λ` locus measurement.

**Why this triangulates.** `τ` (USAE, cross-encoder) tells us whether SigLIP is *born* readable;
`ρ_novel^vis` (USAE + saev, two instruments) tells us whether PG training *adds* anything to vision;
`Λ` (saev pre-projector vs VISTA post-projector) localises *where* readability lives. No single
instrument is treated as an oracle (parent §4).

---

## 4. Data

- **Vision probe manifest:** fixed image set spanning PG task types, content-hashed, **disjoint
  from battery B**. Sizes: ≥ 50k image patches per encoder for stable USAE/SAE dictionaries (parent
  §5 geometry sizing); ≥ a paired text-token set for the `τ` cross-modal firing test. Record exact
  counts in the manifest.
- **Discovery/confirmation split (parent §2.0):** USAE/SAE training + concept discovery on the
  **discovery half**; the promoted readouts (`τ` excess, `ρ_novel^vis` survivors, the `Λ` jump) are
  tested **once** on the sealed **confirmation half** under BH-FDR q = 0.05. Routed through
  `enforce_split()`; the firewall analyst never sees confirmation data.
- **Contamination control (mandatory, parent §3):** SigLIP/PaliGemma trained on WebLI + public
  benchmarks → reusing them inflates concept-sharing. Prefer held-out / post-cutoff images; for the
  synthetic-manifold leg use **synthetic stimuli** (contamination-free by construction).
- **Forward-condition parity (C1/C2):** identical image preprocessing, resolution, patch size, and
  pooling across DINOv2 / SigLIP-base / PG2-vision harvests; activation-scale normalised before any
  cross-encoder metric (encoders have different norms — C1 is load-bearing here).
- **DINOv2 floor (pre-registered checkpoint):** name the exact DINOv2 variant in the manifest
  (matched patch/resolution where feasible) so the pure-vision floor is reproducible, not ad hoc.

---

## 5. Controls (trinity — no readout without them)

- **Positive control (concept recovery).** USAE must recover a **known shared concept** (e.g.
  "dog") firing across all three encoders; VISTA must recover a **known text-concept** on a held
  text token. Fail → instrument broken, HALT.
- **N3 random-encoder null.** A random-init vision encoder run through the *entire* pipeline sets
  the floor for `τ` (cross-encoder concept-sharing under no real structure) and for `ρ_novel^vis`.
  Real encoders must exceed this floor, not zero.
- **N4 shuffle.** Shuffle the image↔encoder pairing → concept-sharing and `ρ_novel^vis` collapse to
  the N3 floor. Guards against the USAE fitting dataset identity rather than shared concepts.
- **C3 gallery scale.** USAE/Platonic concept-sharing metrics inflate on small galleries (*Back into
  Plato's Cave*, 2604.18572) → report `τ` at ≥ 2 gallery sizes; a result that only appears at the
  small gallery is an artefact.
- **C4 width stability.** ≥ 2 USAE/SAE dictionary widths; report whether `τ` / `ρ_novel^vis` are
  width-stable.
- **Seeds.** ≥ 3 USAE/SAE seeds; readouts with across-seed variance (the method-seed null).
- **SAE/USAE-quality gate (parent §7 W4).** Accept a fit only if FVU + dead-concept fraction are in
  the pre-set band. **As in W9: FVU is a fit-quality gate, NOT a faithfulness metric** — for any
  *causal* vision claim, a CaFE-style attribution (2509.00749) or steering check is required, not
  reconstruction quality alone.

---

## 6. Metrics and frozen readout rules

Thresholds calibrated on **control data only** (N3, N4, positive control) before unblinding (§9).

### 6.1 `τ` — text-aware-concept fraction (the H_already-readable test)
A USAE concept is **text-aware** if it fires jointly on matched visual + textual stimuli above the
N3 random-encoder 95th-percentile floor. `τ(SigLIP-base) − τ(DINOv2)` is the statistic.
- **Rule:** `τ(SigLIP) ≫ τ(DINOv2)` (excess > N3 margin, BH-FDR q=0.05, robust across gallery scale
  C3) → **H_already-readable supported**: SigLIP is born half-linguistic. `τ(SigLIP) ≈ τ(DINOv2)` →
  not supported; the readability is not pre-existing.

### 6.2 `ρ_novel^vis` — does PG training add vision features? (the W9 yardstick, on vision)
PG2-vision vs SigLIP-base out-of-span energy beyond the N3 floor + the §2.2 direct-activation
cross-check, measured by **both** USAE and saev.
- **Rule:** `ρ_novel^vis ≤ N3 floor` (both instruments) → vision tower **featurally preserved**
  (mirrors W9's LM emergent=0; coherent with W1 ΔW 0.042 + A1 S̄_A=0.93). `≫ floor` +
  cross-check-confirmed → **H_vision-repurposed**: PG installs new vision structure (report it).

### 6.3 `κ` — VISTA semantic coherence of projected tokens
Auto-interp coherence of the text-concepts that projected visual tokens fire, vs a random-patch
floor. Descriptive (auto-interp is unreliable — parent §5.1); enters no strong claim without the
§5 causal gate.

### 6.4 `Λ` — translation locus (the crucial cut, §2.4)
Text-concept alignment of **SigLIP-base patch acts (pre-projector)** vs **PG2 visual tokens
(post-projector)**, same concept dictionary.
- **Rule:** alignment already high pre-projector (≈ post-projector) → **H_already-readable** (the
  bridge reads pre-existing structure). A large **jump at the projector** (low pre, high post) →
  **H_bridge-installs** (translation lives in the connector).
- **F6 connection (pre-registered interpretation).** W3/F6 established image tokens do *not*
  geometrically converge to text in the **LM residual**. If `Λ` shows text-concept alignment is
  **front-loaded at the connector** (high post-projector) while the LM body adds none, the sharpened
  statement becomes: **alignment happens once, at the bridge (concept-level); the LM body does
  routing, not alignment.** This *refines* F6 (gives it a locus), it does not overturn it. Reported
  as enrichment, no confirmatory weight.

---

## 7. Statistical analysis plan (frozen)

- Nonparametric bootstrap (≥ 1000 resamples) CIs on **every** reported number (`τ`, `ρ_novel^vis`,
  `κ`, `Λ`, all figure quantities). No bare point estimates.
- BH-FDR q = 0.05 over the per-concept families (look-elsewhere control).
- Effect sizes vs the **N3/N4 floors and the DINOv2 floor**, never vs zero (parent §5).
- Width × seed × gallery-scale stability reported explicitly; a non-stable conclusion is labelled.
- Promotion (parent §2.0): rank discovery-half concepts by cross-modal firing / out-of-span energy;
  promote top-`m` (`m` = 20) + theoretically-flagged; test once on the sealed half.
- **Inter-rater κ on concept labels** (parent §5): text-aware / spatial / object class labels get
  ≥ 2 raters (agent + a different-base-model agent); report Cohen's κ before a label enters the map.

## 8. Threats to validity (budget; stat ± syst)

| Threat | Effect | Mitigation |
|---|---|---|
| **SigLIP-init mismatch** (PG2's vision init ≠ the public SigLIP we diff) | wrong "before"; inflates `ρ_novel^vis` + `Λ` jump | **G0 SigLIP-match gate** (§9 step 1, HALT on mismatch) — also closes the base-init confound GraftLM flagged |
| Train/test contamination (WebLI overlap) | inflates `τ` + concept-sharing | held-out / post-cutoff images; synthetic stimuli for the manifold leg |
| USAE concept-sharing inflates on small gallery | false `τ` excess | C3 ≥ 2 gallery sizes; small-only ⇒ artefact |
| Activation-scale / norm mismatch across encoders | distorts cross-encoder concept metrics | C1 normalisation; report raw + normalised |
| Auto-interp unreliability (2501.17727) | false "text-aware"/coherent concepts | N3 random-encoder floor; causal (CaFE/steer) for any strong claim; `κ` descriptive only |
| VISTA pathological cost | blows the GPU budget | time-boxed; saev-on-projected fallback for `Λ`; VISTA is corroboration not the MDE |
| USAE cross-decode asymmetry | concept allocation artefacts | DINOv2 floor + N4 shuffle absorb it; report per-encoder reconstruction quality |
| Feature discovery↔validation leakage | inflated `τ` / survivors | probe manifest disjoint from B; sealed-half promotion via `enforce_split()` |
| Width/sparsity choice | width-dependent conclusions | C4 ≥ 2 widths; report stability |

---

## 9. Blind protocol + execution runbook (strict order; fail-fast)

1. **Preflight gate (fail-fast, before any training).**
   (a) **SigLIP-init match** — confirm from the PG2 model card/config that the public SigLIP
   checkpoint (patch size / resolution / pooling) is the **actual** init of PG2's `vision_tower`;
   record the SHA. Mismatch → **HALT** (the "before" for vision is wrong). This is the base-init
   audit, on the vision side.
   (b) **Pipeline-port check** — recompute the W1 vision ΔW on AWS and match the cached `w1_real_dw/`
   value (0.042) within tolerance → the activation harvest survived the port. Mismatch → HALT.
   (c) **Split assertion** — `enforce_split()` returns a non-empty, disjoint held set. Fail → HALT.
2. **Develop on control data only.** Build USAE/saev/VISTA + the `τ`/`ρ_novel^vis`/`κ`/`Λ`
   estimators on N3, N4, the positive control, and the DINOv2 floor. Freeze the §6 thresholds here.
   **No peek at the real cross-encoder contrast.**
3. **Freeze.** Tag `w10-vision-prereg` + record commit SHA + UTC + the controls SHA.
4. **Controls live (gate).** Positive control recovers known concepts; N3 floor measured; N4
   collapses to chance; quality gate passes. Fail → fix harness before the real contrast.
5. **Unblind once.** Compute `τ`, `ρ_novel^vis`, `κ`, `Λ` on the real encoders a single time; apply
   the frozen §6 rules. Promote to the sealed half once.
6. **Figures + critic** (§10) on a different base model (parent §10).
7. **Fold into W7.** Update the mechanism synthesis with the vision-tower mechanism + the sharpened
   F6 locus, tagged DISCOVERY/CONFIRMATORY, whichever way it landed.

A **critic subagent on a different base model** reviews steps 4 and 5 before any result is believed.

---

## 10. Artifacts, logs, data, and the figure suite (the visual editions)

Nothing is reported that is not on disk with a script + input hash behind it (parent §9).

### 10.1 Artifacts + data (canonical, `w10_vision/` on the results volume)
- `activations_manifest.json` — per tensor: path, content-hash, shape, dtype, encoder
  (dinov2/siglip-base/pg2-vision/random), point (pre/post-projector), token-type, n, harvest SHA.
- `usae_<width>_<seed>.pt`, `saev_<encoder>_<width>_<seed>.pt`, VISTA outputs + `config.yaml`.
- `concepts.parquet` — **per-concept table**: concept_id, per-encoder decoder_norm + fire-freq,
  visual_fire, textual_fire, text_aware_flag, out-of-span energy, novel_flag, auto-interp label,
  rater_κ. The machine-readable §7.0 lineage-map rows for the vision tower.
- `metrics.json` — `τ` per encoder + CI (vs DINOv2 floor); `ρ_novel^vis` per instrument/width/seed
  + CI; `κ` + floor; `Λ` pre/post + CI; N3/N4 floors; positive-control recovery; gallery-scale
  sweep. Every figure number lives here.
- `controls.json`, `run.log` (human) + `events.jsonl` (structured, append-only) + realised GPU-h
  per stage; `artifact_registry.json` (figure/number → script + input hashes + DISCOVERY/CONFIRMATORY).

### 10.2 Figure suite — highly effective visual editions
Each figure **illustrates a claim independently backed by a number + CI + null** (parent §7.0/W8).
PNG (review) + PDF (paper), colourblind-safe, error bars/CI + the **null/floor overlaid**, plain
finding in the title, "how to read" line, raw context in caption, provenance footer (run id ·
SHA · input hash · tag). Critic-reviewed before entering W7.

1. **`fig_w10_text_aware`** — *the headline.* `τ` bars for DINOv2 / SigLIP-base / PG2-vision with
   the N3 floor shaded and the DINOv2 pure-vision reference line. Title states the finding
   ("SigLIP is born half-linguistic" or "it is not").
2. **`fig_w10_locus`** — *the crucial cut + F6 sharpener.* `Λ` text-concept alignment pre-projector
   vs post-projector, with the jump annotated. The "where does translation happen" answer at a glance.
3. **`fig_w10_vision_emergent`** — *vision analog of W9's emergent spectrum.* `ρ_novel^vis`
   out-of-span energy histogram, N3 floor shaded, USAE + saev agreement.
4. **`fig_w10_concept_atlas`** — *what SigLIP carries.* small-multiples of top text-aware vs
   pure-vision concepts (with example patches), DINOv2 vs SigLIP contrast.
5. **`fig_w10_vista_patches`** — *what Gemma thinks a patch is.* projected visual tokens → fired
   text-concepts, vs random-patch floor (`κ`).
6. **`fig_w10_stability`** — `τ`/`ρ_novel^vis` across width × gallery-scale × seed (C3/C4).
7. **`fig_w10_controls`** — the instrument-works panel (positive concept recovery + N4 collapse +
   N3 floor + DINOv2 reference).

**Deferred-if-needed (logged, not silently dropped):** the synthetic controlled-manifold
preserve/warp/split/merge leg (parent W3) — run only if budget remains after the MDE; it is the
falsifiable-because-known geometry cross-check, valuable but not the decisive cut.

---

## 11. Pre-registered prediction grid (filled at unblinding)

| signal | H_already-readable | H_bridge-installs | H_vision-repurposed | H_null |
|---|---|---|---|---|
| `τ`(SigLIP) vs DINOv2 floor | ≫ floor | ≈ floor | ≈ floor | within seed noise |
| `Λ` pre- vs post-projector | high pre ≈ post | low pre, **jump** at projector | — | flat / small-gallery only |
| `ρ_novel^vis` (USAE + saev) | ≤ null | ≤ null | ≫ null + cross-check | within seed noise |
| `κ` projected-token coherence | high | high (post only) | high | ≈ random-patch floor |

Pre-commit to reporting the full grid whichever way it lands (parent §6 step 5). The **MDE**
(parent §2.4 analog) is the joint **USAE `τ` + the `Λ` locus** measurement — those two alone split
H_already-readable vs H_bridge-installs. `ρ_novel^vis`, VISTA `κ`, and the manifold leg corroborate.

---

## Appendix — method references
Universal SAEs (USAE), Thasarathan et al., ICML 2025, arXiv:2502.03714 · VL-SAE, NeurIPS 2025,
arXiv:2510.21323 · VISTA, arXiv:2605.24946 · saev, arXiv:2502.06755 · CaFE causal attribution,
arXiv:2509.00749 · Platonic Representation Hypothesis, Huh et al., 2405.07987 · *Back into Plato's
Cave* (gallery-scale), 2604.18572 · Random-transformer interp null, 2501.17727 · parent spec
`prereg-v10` (`80b1167`); sibling W9 `3d682da`, W6 `44737fb`.
