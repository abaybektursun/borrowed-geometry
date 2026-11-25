# conserved-core — naming the transferable primitive, and mapping the erased complement

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Pre-registration.** The post-PCR program: now that the deployed-policy *content* is shown genuinely
erased (PCR), the open mission-central question is the **other half** — what the universally-conserved
q/k input subspace `U_unt` (invariant_core-FUNC) actually *computes*. This spec covers the rest of the
reviewer-identified program in **four tiers**, with one Minimum Decisive Experiment as the spine:

- **Tier 1 (PRIMARY MDE, confirmatory-causal + exploratory-naming):** name what `U_unt` computes —
  positional addressing / attention-sink routing / induction-copy routing / other — by ablation + probes,
  with a q/k-side sensitivity arm. *This is the experiment; everything else is corroboration or bookkeeping.*
- **Tier 2 (cheap companion, descriptive/exploratory):** per-subject structure of the *policy* erasure
  (free re-analysis of PCR banks) — is the deletion uniform across the 57 MMLU subjects or structured?
- **Tier 3 (deferred confirmatory, gated behind Tier 1):** REPRICE head-re-pricing A→B generalization
  (Gemma-2 single hop) — is the letter-readout repair one global head-fix or per-domain entangled?
- **Deliverable D (no experiment):** the GATE3 ↔ W15 reconciliation note.

Status: **FROZEN 2026-06-19** (this commit). All three §13 pre-freeze gates passed — gate 1: weight-free
dry-run 49/49; gate 2: substrate merged (`science/invariant-core-func` → `science/conserved-core @ a091845`)
+ reuse ledger verified line-by-line (3 corrections, §0/§13); gate 3: GPU smoke (×2, both exit-0,
self-terminated) — base ppl wired, the **energy-matched null hits e_unt on the real activation Gram**
(0.391 vs em [0.373,0.396,0.365]), pos-corr 0.886 construct-valid (shuffle −0.026), BOS-sink 0.194, the
four-conjunct verdict runs. The §6 decision rule + §11 grid are frozen as of this commit. The confirmatory
**contrast is NOT yet unblinded** — the full 24-ft MDE runs next; this prereg is the contract it fills.

**Generation firewall (BINDING).** Tier 1 + Tier 2 are **Gemma-1** (`google/paligemma-3b-pt-224` /
`google/gemma-2b`, 18L) — the PG1→π0 lineage. Tier 3 is **Gemma-2** (`google/gemma-2-2b`, 26L) — the
REPRICE/PG2 hop. **Never transport a number or threshold across the two.** Each tier recomputes its own
baselines in-run.

---

## 0. Status + provenance
- **Type:** Tier 1 is **confirmatory** for the *causal-necessity* claim (ablating `U_unt` degrades a named
  function-probe past a matched-random null, with monotone dose-response over k — principle #7) and
  **exploratory** for *which* function (the candidate set {pos, sink, indu, other} is pre-registered, the
  winner is discovered). Tier 2 is **exploratory/descriptive**. Tier 3 is **confirmatory** (its own
  estimand, §3.3). D is documentation.
- **Worktree/branch:** `../ntm-frozen-gemma-core`, branch `science/conserved-core`. **Substrate RESOLVED
  (2026-06-19):** `science/invariant-core-func @ 197daf9` was merged into this branch (HEAD `a091845`, clean
  — invfunc only adds files), so `invariant_core_func.py` + its test template + the FUNC result JSON are in
  the impl worktree and the reuse ledger is verified against the actual tree (§13). PCR banks for Tier 2 are
  fetched from S3 (`results/pcr_full/out/policy_content_readout_banks.json`).
- **Parent docs (recompute every number from these artifacts, never from this prose):**
  invariant_core-FUNC (`2026-06-18_invariant_core_func_{prereg,journal,result}.md`,
  `results/invcore_func/invariant_core_func.json` @ `197daf9`); PCR (`2026-06-19_policy_content_readout_*`,
  `policy_content_readout_banks.json` @ `c0b9186`/main); E2B (`2026-06-01_e2b_reuse_result.md`); REPRICE
  (reprice worktree); W15/GATE3 (`2026-06-04_w15_carrier_gate_prereg.md`, `2026-06-18_gate3_outofspan_journal.md`).
- **Provenance rule (baseline discipline, CLAUDE.md):** every baseline recomputed **in-run** and cited to
  its result JSON + path + SHA. The FUNC anchors to reproduce (recompute, do not bake): base blank-image
  wikitext ppl ≈ **22.43**; `U_unt` k=128 ablation Δppl ≈ **+49.1** (vs +2.1 matched-random, +1.1 bottom-σ);
  L0 inert. `scripts/compute_baselines.py` is NTM/Dyck-only and does **not** apply here.

## 1. Mission tie-in, question, hypotheses
**Mission.** The program asks what fine-tuning preserves vs rewrites, for principled *reuse*. FUNC found a
q/k input subspace that **24 fine-tunes all route around** and that is **load-bearing** (+49 ppl ablated) —
the strongest candidate for the *transferable primitive* (the machinery every task needs and none
disturbs). PCR found the complement — *content* — is genuinely **erased** into the deployed policy. Naming
the conserved primitive is the missing identity at the center of the mission; it is currently a near-footnote.

**Tier-1 question.** What computation does `U_unt` perform? **Decision it informs:** if we can name it
(e.g. positional addressing), we identify the reusable primitive and can later test the
addressing-conserved / content-rewritten unification; if it is none of the candidates, we have bounded it
and the "addressing substrate" reading is falsified. A null and a positive lead to *different* next moves
(name-and-confirm vs falsify-and-rescope) → the experiment is worth running.

**Hypothesis tree + falsification table (Tier 1).** Mutually-exclusive-where-possible; the boring/confound
hypothesis (generic break) is included.

| ID | hypothesis: `U_unt` computes… | killed by |
|---|---|---|
| **H_pos** | positional addressing (RoPE-mediated "where is this token") | ablating `U_unt` does NOT degrade the position probe past the matched-random null (ΔR²-vs-null < θ_pos) **AND** the synthetic explicit-position task is unchanged |
| **H_sink** | attention-sink routing (mass to BOS / sink tokens) | sink-attention-mass under ablation is unchanged vs null (Δmass-vs-null < θ_sink) |
| **H_indu** | induction / copy routing ("attend to what followed last time") | the induction probe AND the synthetic copy task are unchanged vs null (ΔF1-vs-null < θ_indu) |
| **H_other** | none of the three (some other addressing computation) | at least one of {pos,sink,indu} degrades past null with dose-response → H_other is excluded |
| **H_generic** (CONFOUND, incl. the ENERGY confound) | the ablation just removes activation variance, not a specific function | an **energy-matched random subspace** (same removed-energy fraction as `U_unt`) degrades the probe(s) as much as `U_unt` (no excess past the energy-matched null) → no function-claim |

**Discriminator (the crucial experiment).** Ablate `U_unt` (FUNC's `x'=x−QQᵀx` on q+k) and read all three
probes on the *same* forward. The probe that degrades **past its matched-random null with a monotone
dose-response over k** — while the others do not — names the function. If the matched-random ablation
degrades them equally → H_generic (no claim). H_pos and H_indu make **opposite** predictions on the
position-vs-copy synthetic tasks (the primary opposite-prediction readout).

## 2. Estimand (ICH E9 + instrument)
**Tier 1 (primary).**
- **Population:** wikitext-2-raw-v1 windows (FUNC's eval set) under the PG1 blank-image forward
  (`google/paligemma-3b-pt-224`, bf16, **eager** — sdpa mishandles the prefix-LM mask), 18 decoder layers;
  plus the synthetic probe corpora (§4).
- **Treatment/contrast:** input-subspace ablation `x' = x − Q[L]Q[L]ᵀx` applied to **q_proj and k_proj** of
  every layer (FUNC `_InputProject`), `U_unt` vs {no-ablation, **energy-matched random subspace (PRIMARY
  null)**, low-energy matched-random k-subspace, bottom-σ k-subspace, top-σ positive control}, swept over
  k ∈ {8, 32, 128} (dose-response). Sensitivity: **k-only** (ablate k_proj alone) and **q-only** arms.
  **The energy confound (load-bearing).** FUNC: `U_unt` removes ~28% of the q/k-input activation energy at
  k=128 vs a random k-subspace's ~6%. So ablating `U_unt` strips ~4–5× the variance a baseline-trained
  probe reads — for EVERY probe, generically. A bare random/bottom-σ null is therefore NOT a fair control
  (both are low-energy). The **energy-matched null** is a random subspace of the activation-Gram's
  top-eigenvector span whose removed-energy fraction equals `U_unt`'s at each (L,k) (built by
  `conserved_core_probes.energy_matched_subspace`); it is NOT aligned to any function. A function is named
  only if `U_unt` degrades its probe **beyond the energy-matched null**.
- **Variable (per function-probe, all on the ablated forward):** (a) **position-R²** — held-out R² of an
  L2 linear probe predicting token position from the captured q/k input; (b) **induction-F1** — held-out F1
  of a probe detecting repeat-token (induction) structure; (c) **sink-mass** — mean softmax attention mass
  on the sink token(s); (d) two **synthetic-task accuracies** — explicit-position recall and repeat-3 copy.
- **Intercurrent events:** (i) ppl-replication gate fail (ablated Δppl outside +49.1 ± 10) → INSTRUMENT_BROKEN,
  abort. (ii) probe-ceiling/floor (baseline R²/F1/sink-mass not in a measurable band, §8) → that probe is
  uninterpretable; fall back to its synthetic-task accuracy and flag low power (do not relabel).
- **Summary measure:** per probe, the **energy-controlled excess** = degradation(`U_unt`) −
  degradation(energy-matched null), with a **paired block-bootstrap 95% CI over windows**
  (`conserved_core_probes.probe_contrast_block_ci`); the dose-response trajectory over k; and the
  synthetic-task contrast vs the energy-matched null with CI (`synth_contrast_bootstrap`). The probe is
  trained ONCE on the baseline (no-ablation) discovery-window tokens and evaluated on each arm's ablated
  activations over the sealed confirmation-window tokens (paired); the shared baseline cancels in the
  contrast. Sink-mass is a direct attention readout, two-sided.
- **Instrument identity:** `invariant_core_func._InputProject` (q+k input projection), `_InputCapture`
  (activation Gram → energy-matched null), `_ppl_blankimg`-equivalent windowing (ppl gate),
  `_random_subspace`/`_base_top_sigma`/`_base_bottom_sigma`/`_bottom_eigvecs` (nulls + controls),
  `_consensus_gram_qproj` (rebuild `U_unt` — NOT cached, only eigenvalues are in
  `invariant_core_func.json:band_info`); the **probes + energy-matched-null construction + synthetic
  corpora are NEW** (`infra/pg/conserved_core_probes.py`, §13). **Per-unit alignment key:** the wikitext
  window text (probes, ppl, sink read the *same* windows in the same order → paired); synthetic tasks
  paired by item index.

**Tier 2 (per-subject policy) estimand.** Population: the 14,042 MMLU `all` test items, grouped by
**subject** (57). Contrast: π0/π0.5 cloze & MCQ per-subject accuracy vs the in-run floor/ceiling (PCR's
arms). Variable: per-subject cloze accuracy and the per-subject cloze−floor gap. Intercurrent: subjects
with <20 items → pooled. Summary: per-subject gap with item-bootstrap CI; correlation of the gap with a
pre-specified "distance-from-grounded-task" ordering (§3.2). **Instrument:** re-derive subject labels by
replaying `sorted(test_by_subj)` order over `cais/mmlu` and aligning to PCR's banked `per_item` arrays via
`per_item_hash` (verify alignment, do not assume) — pure re-analysis, no GPU.

**Tier 3 (REPRICE A→B) estimand.** §3.3 (deferred; specified, not frozen for execution until Tier 1 lands).

## 3. Design
### 3.1 Tier 1 — the Minimum Decisive Experiment
**MDE:** *one* PG1 blank-image job — replicate the FUNC `U_unt` ablation (ppl gate), capture q/k inputs on
the same forward, run the three function-probes + two synthetic tasks under {no-ablation, `U_unt`,
matched-random, bottom-σ, top-σ} × k∈{8,32,128}. The probe that degrades past its null with dose-response,
and whose synthetic task collapses, names the primitive. Everything else is corroboration:
- **k-only / q-only arms** (sensitivity): split "how tokens are matched" (key) from "what this token asks"
  (query) — on-theme for *addressing*; cheap (same harness, projection on one side).
- **per-layer isolates** (OPTIONAL, post-hoc): only if the all-layer MDE is inconclusive — ablate `U_unt`
  one layer at a time to localize. Marked optional to resist scope creep (anti-pattern: premature breadth).

### 3.2 Tier 2 — per-subject policy structure (cheap companion)
Re-derive subjects for PCR's banked π0/π0.5 cloze/MCQ; compute the per-subject cloze−floor gap; test
**uniform vs structured** erasure. Pre-specified structure axis (frozen before looking): subjects ordered
by a fixed "distance from the grounded robot task" proxy = whether the subject is physical/spatial/embodied
(e.g. `*_physics`, `*_engineering`, anatomy, `*_mathematics`) vs abstract/verbal (e.g. `*_law`,
`moral_*`, `*_history`). Readout: Spearman ρ of per-subject gap vs the binary proxy, item-bootstrap CI.
This is descriptive (no causal claim); reported as exploratory.

### 3.3 Tier 3 — REPRICE head-re-pricing A→B generalization (deferred confirmatory)
*Gated behind Tier 1; specified here, frozen-for-execution only if pursued.* On the Gemma-2 single hop
(REPRICE substrate, firewalled), partition the 57 MMLU subjects into disjoint A (train) and B (held-out).
Relearn ONLY the letter readout on subject-set A (the REPRICE relearning recipe), then measure MCQ-letter
recovery on **A** and on held-out **B**. Estimand: population = MMLU test items in B; contrast = post-A-relearn
MCQ accuracy on B vs the deleted (pre-relearn) and the base (ceiling); variable = MCQ accuracy; summary =
ΔMCQ(B) with item-bootstrap CI. **Hypotheses:** H_global (B recovers ≈ as much as A → re-pricing is one
global readout repair) vs H_perdomain (B recovers ≪ A → re-pricing is per-domain/entangled). Falsifier for
H_global: ΔMCQ(B) CI excludes ΔMCQ(A) on the low side. Cost: a relearning run (REPRICE harness) — the
14,042-item per-subject banks exist; needs the per-subject return added to the cloze/MCQ path (§13).

## 4. Data
- **wikitext-2-raw-v1** (`Salesforce/wikitext`) — the FUNC ppl + probe corpus; record the `datasets`
  revision; content-hash the loaded windows. **Discovery/confirmation split:** windows split 50/50 by a
  salted hash; probe thresholds, λ, and the candidate-function cut are tuned on **discovery only**; the
  headline contrasts are the **sealed confirmation** half.
- **Synthetic probe corpora (NEW, content-hashed, seed-logged):** (a) explicit-position task — sequences
  with position markers, gold = token position; (b) repeat-3 copy task — a pattern then its repeat, gold =
  the copied token. Both generated deterministically (seed logged); a tiny vocab so base accuracy is high
  (ceiling check at preflight).
- **`cais/mmlu` `all` test** (Tier 2/3) — re-derive subjects; bank the revision + a content sha1 of the
  per-subject partition; for Tier 3, A/B subject partition fixed and logged before relearning.
- **Models (pinned per-job at G0 via `HfApi().model_info`, no baked SHAs):** `google/paligemma-3b-pt-224`
  (PG1, Tier 1); PCR's `lerobot/pi0_base`/`pi05_base` banks (Tier 2, re-analysis); Gemma-2 REPRICE
  checkpoints (Tier 3, firewalled).
- **Contamination/parity:** the probe held-out split is disjoint from the probe-train split (assert);
  identical forward condition (blank-image, eager) across all ablation arms and the no-ablation baseline.

## 5. Controls (each gates a specific claim)
- **Positive control:** **top-σ** k-subspace ablation must break the forward catastrophically (FUNC: +1.5k
  ppl) — proves the ablation machinery bites. The **ppl-replication gate** (ablated `U_unt` k=128 Δppl =
  +49.1 ±10 over the full window set, INSTRUMENT_BROKEN/abort otherwise) is the wiring positive control,
  **enforced as an assertion**.
- **PRIMARY null (the energy-confound + H_generic killer): the energy-matched random subspace.** Because
  `U_unt` removes ~4–5× the activation energy of a random k-subspace, "`U_unt` degrades probe X more than a
  *random* k-subspace" conflates *function-specificity* with *`U_unt` removes more variance*. The binding
  claim is therefore "`U_unt` degrades probe X **more than an energy-matched random subspace** (same removed-
  energy fraction)" — the **energy-controlled excess**. θ_X is the achievable null spread of this excess,
  calibrated on the **discovery half** as the 95th percentile of the ematch-vs-ematch contrast (two
  independent energy-matched subspaces). The confirmation excess must exceed θ_X (and its CI exclude 0).
- **Low-energy context nulls (NOT energy-matched; reported, not decisive):** **matched-random** + **bottom-σ**
  k-subspaces. FUNC showed both barely move ppl (+2.1 / +1.1) and both are ~6%-energy — beating them is
  necessary but does NOT control the energy confound. The result doc states explicitly that neither is
  energy-matched and reports each arm's removed-activation-energy fraction next to the probe degradations.
- **Shuffle test (probe validity):** permute the probe's labels (position labels / induction labels /
  gold-copy token) → probe accuracy must collapse to chance. Validates each probe measures real structure,
  not a length/frequency artifact. On the no-ablation baseline this is the probe's construct-validity gate;
  a probe that does not collapse under shuffle is VOID.
- **Dose-response (causal-necessity, principle #7):** the `U_unt`-vs-null contrast must be **monotone in k**
  (more conserved dimensions removed → more degradation) for a confirmatory causal claim; a flat or
  non-monotone response downgrades to exploratory.
- **k-only vs q-only** (sensitivity): localizes the addressing computation to the key or query side.

## 6. Metrics + frozen decision rules
Frozen on the **discovery half + control data**, before the confirmation-half contrast:
- **Primary (Tier 1):** per probe, the confirmation-half **energy-controlled excess** = degradation(`U_unt`)
  − degradation(energy-matched null), with paired block-bootstrap CI, on its native scale (R² / F1 / sink
  mass), plus the dose-response trajectory over k and the synthetic-task contrast-vs-ematch with CI.
- **Naming rule (four conjuncts, single-dominant).** A function X is **named** iff, at the frozen headline
  layer + headline k=128, ALL hold: (1) the energy-controlled **excess CI excludes 0** [pos/indu one-sided
  lo>0; **sink two-sided** — disrupted routing can raise *or* lower BOS mass]; (2) |excess| > **θ_X**
  (discovery-calibrated); (3) the excess is **monotone in k**; (4) [pos/indu] the matching **synthetic task
  collapses** past the energy-matched null (contrast CI lo>0) and had baseline dynamic range — the
  opposite-prediction gate; PLUS the probe is **construct-valid** (clean−shuffle > 0.05; sink: baseline BOS
  mass ≥ 5%, §8) AND **BH-FDR-significant** across the family {pos,sink,indu}×{wikitext,synthetic}; AND the
  other probes do NOT pass. **H_compound** iff ≥2 pass (unless one excess exceeds the others by >1.5× →
  single-dominant). **H_generic** iff none beats the energy-matched null while `U_unt` is LIVE (k=128 Δppl
  large) — the probe degradation is an energy/variance effect, not a named function. **H_other** iff `U_unt`
  is live but no probe degrades even vs baseline. **INSTRUMENT_BROKEN** iff the top-σ positive control does
  not exceed the null band (or the ppl-replication gate fails).
- θ_X (per probe) = the **95th percentile of the ematch-vs-ematch contrast on the discovery half** (two
  independent energy-matched subspaces — the achievable null of the energy-controlled excess) — never the
  confirmation contrast.
- **Tier 2:** "structured" iff the per-subject gap vs the distance-proxy Spearman ρ CI excludes 0; else
  "uniform." Descriptive, no causal weight.
- **Tier 3:** H_global vs H_perdomain per §3.3; θ on the REPRICE Gemma-2 scale only (firewall).

## 7. Statistical analysis plan
- **Paired item-bootstrap** over windows (resample window indices once, apply to all arms/probes — paired),
  n_boot=1000, seed logged; CIs on every probe contrast, the dose-response slope, and synthetic Δacc
  (FUNC `_paired_contrast_ci` scaffold).
- **Discovery/confirmation split** (salted-hash windows): tune θ_X, λ, candidate cut on discovery; the
  sealed confirmation contrast is the headline. **BH-FDR** across the probe family {pos, sink, indu} ×
  {wikitext, synthetic} so the naming rule controls multiplicity.
- **Effect-vs-null, not vs zero:** every named-function claim is the `U_unt`-minus-random contrast.
- **Stability:** report across k∈{8,32,128} (dose-response) and across the q+k / k-only / q-only arms.

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| **RoPE encodes position implicitly** → linear position-R² weak even if positional | false-negative H_pos | the synthetic **explicit-position task** is the backstop readout; H_pos supported if R²-null small but synthetic Δacc large |
| **sink-mass floor** (baseline sink mass tiny) | Δmass unmeasurable | preflight logs baseline sink mass; if <5%, flag H_sink low-power, lean on the other probes |
| **induction/copy ceiling** (baseline F1≈1) | Δ unmeasurable | preflight checks baseline F1; inject noise into the synthetic copy corpus to open dynamic range |
| **ENERGY CONFOUND** (`U_unt` removes ~28% activation energy vs random's ~6%, so ablation degrades EVERY probe generically) | false single-dominant naming (whichever probe is most energy-sensitive) | the **energy-matched null** (PRIMARY, §5): name only if `U_unt` beats a random subspace of *matched removed-energy*; report per-arm removed-energy fractions + per-probe degradation magnitudes side-by-side; H_generic if nothing beats ematch |
| **generic break** (ablation breaks forward, not a function) | false function-claim | the energy-matched + matched-random + bottom-σ nulls; the ppl-replication + top-σ positive controls; single-dominant + monotone-k + synthetic-collapse conjuncts |
| **probe overfits** | inflated degradation | held-out probe split (disjoint train/eval) + label-shuffle collapse to chance |
| **q+k ablated jointly** (FUNC license) | can't tell query vs key addressing | the **k-only / q-only** sensitivity arms |
| **scope = LM ppl, not the deleted MMLU reasoning** (PG1 native MMLU at chance, no dynamic range) | over-reading "names the deleted capability" | scope §2: Tier 1 names the primitive's role in **language modeling**; the "elicits the deleted capability" reading stays hypothesis-only, disclosed |
| **"content lives in MLP/VO" framing is energy-weighted** (E2B: MLP at Haar overlap floor; K/V carry the real overlap, sign-ambiguous) | over-claiming addressing-vs-content | do NOT assert "content rewritten in MLP"; Tier 1 names `U_unt`'s function independently of that framing (disclosed as PARTIAL) |
| **cross-generation transport** | firewall breach | Tier 1/2 Gemma-1, Tier 3 Gemma-2; recompute each in-run; no shared thresholds |

## 9. Blind protocol + runbook (strict order)
0. **At freeze:** start the live journal `2026-06-19_conserved_core_journal.md`; log the §11 grid predictions
   **before** the confirmation contrast unblinds; append at every milestone, never backfill.
1. **Weight-free dry-run (pre-freeze, §13.3):** projector idempotency on tiny tensors; position probe
   recovers a planted sinusoid (R²>0.95); induction probe detects planted repeats (F1>0.9); sink-mass softmax
   valid; paired-bootstrap brackets a planted truth & straddles 0 on a null; label-shuffle → chance; synthetic
   tasks score high on planted-clean / low on planted-broken. No GPU.
2. **Fail-fast preflight (first GPU step):** reproduce base ppl ≈ 22.43 and `U_unt` k=128 Δppl ≈ +49.1 (±10);
   confirm top-σ breaks the forward; log baseline probe bands (R²/F1/sink-mass) for the gates. Abort on fail.
3. **Controls before contrast:** matched-random + bottom-σ ablation probes (the null θ band); calibrate θ_X on
   the discovery half. Freeze nothing after seeing the confirmation contrast.
4. **Unblind once:** fill §11 grid whatever the result — H_pos / H_sink / H_indu / H_compound / H_other /
   H_generic / INSTRUMENT_BROKEN — reported, not relabelled.
5. **Critic-before-belief:** an independent adversarial audit of the named verdict against the artifact
   (especially: is the degradation `U_unt`-specific vs the matched-random null? is the synthetic task
   confounded?). Fail-loud (no try/except, no synthetic fallback that hides a broken forward). **Post-critic
   regeneration:** if the audit changes the verdict, regenerate every figure/table.

## 10. Artifacts + figures
- `conserved_core.json` (metrics): per-probe per-arm contrast + CI; dose-response over k; synthetic Δacc;
  k-only/q-only; the named verdict + verdict_basis. `controls.json` (null θ bands, top-σ, ppl-replication).
  Per-window banked probe inputs/outputs + `run.log` + `events.jsonl` + realised GPU-h/stage.
- **Artifact registry** mapping every number/figure → generating script + input content-hash + DISCOVERY/
  CONFIRMATORY tag. On-disk lineage prereg(frozen)→journal(live)→result→figures; result fills §11;
  **updates `studies/lineage/RESEARCH_INDEX.md`** + the lineage README (the conserved-primitive identity).
- **Figures (each = a number + CI + null):** **F1** probe-degradation ladder — per-probe degradation
  magnitude for `U_unt` / **energy-matched** / matched-random / bottom-σ side-by-side at k=128 (so an
  energy-only uniform hit is visually distinct from a function-specific one), with the energy-controlled
  excess CI + θ_X overlaid and **each arm's removed-activation-energy fraction annotated** (the naming
  chart). **F2** dose-response — each probe's energy-controlled excess vs k∈{8,32,128} (monotonicity).
  **F3** (Tier 2) per-subject policy map — π0/π0.5 cloze−floor per subject, ordered by the distance proxy,
  floor band overlaid.

## 11. Pre-registered prediction grid (filled at unblind)
**Tier 1** (confirmation half; primary contrast = energy-controlled excess = degradation(`U_unt`) −
degradation(energy-matched null); also report degradation vs low-energy random/bottom-σ for context, and
the removed-activation-energy fraction per arm):
| probe | deg vs baseline | excess vs **energy-matched** (CI) | θ_X | monotone in k? | synthetic contrast vs ematch (CI) | BH-sig? | passes? |
|---|---|---|---|---|---|---|---|
| position-R² |  |  |  |  |  |  |  |
| sink-mass (two-sided) |  |  |  |  | n/a |  |  |
| induction-F1 |  |  |  |  |  |  |  |

energy removed per arm (k=128): `U_unt` __ · energy-matched __ · random __ · bottom-σ __.
**named verdict:** one of {H_pos, H_sink, H_indu, H_compound, H_other, H_generic, INSTRUMENT_BROKEN}.

k-only vs q-only: [query-side / key-side / both carry the effect].
**Tier 2:** per-subject erasure = [uniform / structured: ρ=__ CI __]. **Tier 3 (if run):** [H_global / H_perdomain].

## 12. Compute budget + references
- **Tier 1:** one self-terminating AWS `pg` GPU job (`--no-weights`), ~**2–4 GPU-h**. NOTE (reuse-ledger
  correction): `U_unt` is **NOT cached** (`band_info` holds only eigenvalues) — it is **rebuilt in-run** via
  `_consensus_gram_qproj` over the 24 fine-tunes (24 decoder loads), the cost driver; then ppl-replication
  gate + ~7 arm-types × 3 k probe forwards (incl. the energy-matched + energy-Gram passes) + synthetic, all
  in one process. Optional per-layer isolates +3–4 GPU-h.
- **Tier 2:** ~0 GPU (CPU re-analysis of PCR banks). **Tier 3 (deferred):** a REPRICE relearning run (TBD).
  **D:** 0 GPU (note).
- **References (claim-level cite-verified at freeze; tagged predicted-by vs consistent-with):**
  - invariant_core-FUNC (`invariant_core_func.json` @ `197daf9`) — **predicted-by**: `U_unt` is live (+49 ppl),
    q+k untouched 18/18, L0 inert; the harness + cached `U_unt` this reuses.
  - E2B (`2026-06-01_e2b_reuse_result.md`) — **consistent-with** (NOT predicted-by) the "q/k sign-ambiguous /
    v-o-MLP extend" split; flagged PARTIAL (MLP-extend is energy-weighted, K/V carry the overlap). Motivates,
    never anchors, the addressing-vs-content reading.
  - PCR (`policy_content_readout_*` @ `c0b9186`) — **predicted-by** the erased-content complement Tier 2 maps.
  - REPRICE — **predicted-by** the head-re-pricing claim Tier 3 stress-tests (Gemma-2, firewalled).
  - Any mechanistic-interp prior (induction heads, attention sinks, positional probes) cited at the claim
    level when the result doc names the primitive — predicted-by only if the cited paper makes the specific
    prediction; else consistent-with.

## 13. Reuse ledger + required pre-freeze gates
**REUSED (verified line-by-line against the merged tree `science/conserved-core @ a091845`, 2026-06-19):**
`invariant_core_func.{_consensus_gram_qproj, _bottom_eigvecs, _InputProject, _InputCapture, _load_full_pg1,
_decoder_layers, _locate_text_block, _blank_image, _random_subspace, _base_top_sigma, _base_bottom_sigma}`;
`invariant_core.{PG1_REPO, N_LAYERS, _load_decoder}`; `text_eval.{mmlu_blankimg, _q_block, mmlu_cloze,
mmlu_choice_logits, MMLU_REPO}`; `entities.resolve_submodule_paths`; `diff_harvest.hf_online_setup`. **3
corrections caught at gate 2:** (i) `U_unt` is **NOT cached** — `band_info` holds only `{eig_min,eig_max}`;
rebuilt in-run from `_consensus_gram_qproj`. (ii) The PCR banks file `policy_content_readout_banks.json`
(`per_item_hash`/`mcq_per_item`/`cloze_per_item`) lives in **S3** (`results/pcr_full/out/`), not the worktree
— fetched for Tier 2. (iii) sklearn not local → probes in **pure numpy**. `mmlu_cloze` does NOT return
`per_subject` (Tier 2 re-derives from `sorted(test_by_subj)`; Tier 3 needs a 1-line add) — confirmed.
**NEW (this program):** the pure core `infra/pg/conserved_core_probes.py` (position/induction probes,
R²/F1, labels, salted disc/conf split, block-bootstrap contrast, **energy_matched_subspace** — the energy-
confound control, synth_contrast_bootstrap, bh_adjust, the synthetic copy/position corpora) + its weight-free
unit tests `infra/aws_pg/tests/test_conserved_core.py`; the job `infra/aws_pg/jobs/conserved_core.py`
(`_TokenCapture` on the ablated side, `_InputProjectSided` k/q-only, `_probe_forward` with BOS-sink via
`output_attentions`, `_activation_grams`, the energy-matched-null build, the four-conjunct `_verdict`); the
Tier-2 subject re-derivation; (Tier 3) the A→B partition + relearn orchestration.

**Required pre-freeze gates:**
1. **Weight-free dry-run (§9.1)** — ✅ GREEN (2026-06-19): 43/43 pure-logic tests pass (probes, projector,
   block-bootstrap, energy-matched-subspace, synth bootstrap, BH-FDR, the four-conjunct verdict, shuffle,
   corpora). FUNC harness tests 13/13 (merge intact).
2. **Substrate resolved** — ✅ DONE (2026-06-19): `science/invariant-core-func` merged into
   `science/conserved-core @ a091845`; reuse ledger re-verified line-by-line (3 corrections folded in, §0).
3. **Probe construct-validity smoke** — ✅ PASSED (2026-06-19, two `--smoke` runs, both exit-0/self-term):
   `output_attentions`/BOS-sink wired (sink 0.194); the energy-matched subspace hits e_unt on the real
   activation Gram (0.391 vs em [0.373,0.396,0.365]); pos-corr 0.886 / shuffle −0.026 (construct-valid),
   indu-F1 0.805 / shuffle 0.577, copy-synthetic 0.979 (dynamic range). **Two instrument findings fixed
   pre-freeze** (journal 2026-06-19): position metric → **bounded Pearson correlation** (R² craters to ≈−6
   under ablation — distribution-shift sensitive); the synthetic conjunct is **waived when the task lacks
   baseline range** (posq=0.000 — PG1 can't do zero-shot symbolic position retrieval), naming then resting
   on the energy-matched probe excess (low-power flag). Both changes are downstream pure logic re-validated
   by gate 1 (49/49) + the re-smoke.
