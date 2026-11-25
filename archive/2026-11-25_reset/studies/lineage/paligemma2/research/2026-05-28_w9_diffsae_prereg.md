# PRE-REGISTRATION — W9 / Diff-SAE cross-instrument validation of the LM re-weighting mechanism

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Is the "LM rewrite = re-weighting, no new features" conclusion an independent property of the
change, or an artifact of the crosscoder instrument?**

- **Status:** PRE-REGISTRATION, frozen before the real before→after Δa contrast is computed
  (§9). Post-freeze **exploratory extension** of the master spec (W9, added 2026-05-28). Carries
  **NO confirmatory weight**: it cannot overturn anchor A1/A2 (§2.5 hierarchy of the parent
  spec) — it can only *enrich or qualify* the W7 mechanism synthesis. This is an extension of
  the mission (deepen the lineage map), not a correction to it.
- **Parent spec (frozen):** `research/2026-05-26_paligemma_before_after_interp_spec.md`
  @ `prereg-v10` (commit `80b1167`). This document inherits its §2.0 discovery/confirmation
  split, §4 control trinity, §5 SAP conventions, §6 blind protocol, and §7.0 lineage-map schema.
- **Freeze of record:** tag `w9-diffsae-prereg` at the commit recorded below, UTC-stamped,
  before any real Δa is touched. Pipeline is developed on control data only (§9 step 2).
- **Compute:** AWS (newly stood up). Budget ~12–20 GPU-h (parent §8.5 W9 row). Fail-fast
  preflight before the expensive run (§9 step 1).
- **Design doctrine (inherited):** Platt strong inference · blind analysis · controls-beat-null
  (never zero) · ICH E9 estimand discipline · provenance-first · causal/quantitative claims
  backed by number + CI + null before any figure.

> **Provenance discipline (parent CLAUDE.md).** This document does NOT bake any baseline number
> into its prose. Every comparison against the existing Delta-Crosscoder result is written as
> *recompute from the artifact* — `w4_crosscoder/delta_crosscoder.json` (and the bulletproofing
> rerun `b9zkn1wv4`) — citing the artifact path + the commit SHA at read time. Numbers are read
> from JSON at analysis time, never transcribed from the journal or memory.

---

## 1. Mission tie-in, question, competing hypotheses

**Mission tie-in.** A1 (transfer-necessity) established *behaviourally and instrument-free* that
the LM is rewritten and the vision tower is translated. The **mechanism** of that rewrite — "it
re-weights features Gemma already had rather than installing new ones" — currently rests on a
single instrument, the Delta-Crosscoder. The Diff-SAE is an **independent instrument** that
spends its entire dictionary on *what changed* (the activation difference) rather than on the
dominant shared structure a crosscoder must also reconstruct. It is therefore the
higher-resolution readout of the rewrite's content, and the natural cross-check on the
headline mechanism claim.

**Question.** Trained directly on the per-token activation delta `Δa = a(PG2-LM) − a(base-Gemma 2)`,
does an independent sparse dictionary (a) **agree** that the change lies within the span of
pre-existing features (re-weighting), and (b) **how faithfully** does any single sparse
dictionary capture the behaviourally-relevant part of the delta?

**Competing hypotheses + falsification table.** Both outcomes are scientifically valuable; the
design is built so neither is a "failure."

| Hypothesis | Meaning | Killed by |
|---|---|---|
| **H_reweight** (corroborate) | the delta lies in the span of pre-existing features; no novel directions | novel-direction fraction ≫ N3 floor **and** direct-activation-confirmed absent in *before* |
| **H_new_content** (upgrade) | a real, low-dimensional set of *new* directions the crosscoder missed | novel-direction fraction ≤ N3 floor **and** the crosscoder error term carries no excess KL |
| **H_null** (method artefact) | the measured delta structure is within method-seed / random-delta noise | Δa effects exceed the N3 random-delta and N4 shuffle floors at the pre-set FDR |

H_reweight and H_new_content make **opposite** predictions on the novel-direction fraction and
on the KL-recovery split — that is the crucial comparison (§6).

---

## 2. Estimand (ICH E9 attributes, stated explicitly)

- **Population:** tokens from the pre-registered probe manifest (§4), spanning PG task types,
  **disjoint from battery `B`** (feature-discovery↔validation firewall, parent §5.1). Image-token
  and text-token positions analysed separately (the W8/W3 split is load-bearing).
- **Treatment (the object measured):** the per-token activation difference `Δa = a_after − a_before`
  at matched inputs, at layers **L5 / L12 / L20** (chosen to align with the existing crosscoder
  readouts so the two instruments are directly comparable).
- **Variables (two pre-registered readouts):**
  1. **Novel-direction fraction** `ρ_novel(L)` — fraction of Diff-SAE decoder directions that lie
     **orthogonal to the span of the pre-existing (before) feature space**, beyond the N3
     random-delta floor, and confirmed absent in *before* by the §2.2 direct-activation
     cross-check.
  2. **Behavioural faithfulness** `R_KL(·)` — fraction of the behavioural KL gap recovered by a
     reconstruction patched back through the after-model (§6.2), reported for **three**
     reconstructions: the Diff-SAE delta reconstruction, the Delta-Crosscoder reconstruction,
     and the **crosscoder error/residual term**.
- **Intercurrent events:** a degenerate SAE (FVU outside the accepted band, dead-latent fraction
  above the pre-set bound) is scored as a failed fit and re-trained, never silently reported.
- **Summary measures:** `ρ_novel` and each `R_KL` with nonparametric bootstrap 95% CIs; layer is
  reported individually (no pooling) and the cross-layer pattern is described, not averaged away.

---

## 3. Instrument and what it adds over the Delta-Crosscoder

**Diff-SAE.** A BatchTopK sparse autoencoder (Bussmann et al., arXiv 2412.06410) trained on the
activation difference, following the activation-difference-SAE method (science-of-finetuning
*Diffing Toolkit*; backdoor-isolation comparison arXiv 2605.07324):

```
f      = BatchTopK_k( W_enc · Δa + b_enc )      # batch-level top-k, no L1 norm shrinkage
Δâ     = W_dec · f + b_dec                       # reconstruct the delta
L      = || Δa − Δâ ||²   (+ standard aux/dead-latent term)
```

**Why it complements, not replaces, the crosscoder.** A crosscoder reconstructs *both* models'
activations and must therefore spend dictionary capacity on the large shared structure; the
fine-tuning delta is a minority of the variance and can be diluted. A Diff-SAE allocates **all**
capacity to `Δa`, so it is the sharper lens on the rewrite's content. The two are read together:
agreement strengthens the mechanism across independent instruments; disagreement localises the
content the crosscoder missed. Neither is treated as an oracle (parent §4).

---

## 4. Data

- **Probe manifest:** the parent study's fixed probe set, content-hashed, **disjoint from battery
  `B`** (parent §3, §5.1). Sizes: ≥ 50k matched tokens per layer for a stable dictionary (parent
  §5 geometry sizing); record exact counts in the manifest.
- **Discovery/confirmation split (parent §2.0):** the **discovery half** is used to develop the
  pipeline and generate `ρ_novel` / `R_KL`; any *promoted* novel-direction claim (H_new_content)
  is tested **once** on the sealed **confirmation half** under BH-FDR q = 0.05. The analyst who
  tunes the pipeline never sees confirmation-half data.
- **Forward-condition parity (C2):** identical tokenizer, prompt format, image preprocessing,
  image-token handling (incl. blanked-image control), context, and prefix-LM attention mask for
  the *before* and *after* harvests — so `Δa` reflects weights, not changed forward conditions.
  Reuse the exact harvest harness that produced `w4_crosscoder/`.

---

## 5. Controls (the trinity — no readout without them)

- **Positive control (P3-style planted direction):** inject a known synthetic direction into the
  *after* activations; the Diff-SAE **must** recover it as a high-norm delta feature. Fail → the
  instrument is broken, HALT.
- **N3 random-delta null:** build `Δa_random` from a random-init "after" model (parent N3) and run
  the **entire** pipeline on it. This sets the floor for `ρ_novel` (what an orthogonal fraction
  looks like under noise) and for `R_KL`. The real `Δa` must exceed this floor, not zero.
- **N4 shuffle:** shuffle the before↔after token pairing → the delta structure must collapse to
  chance (`ρ_novel` and `R_KL` to the N3 floor). Guards against the dictionary fitting position
  identity rather than the rewrite.
- **C4 width stability:** ≥ 2 dictionary widths; report whether `ρ_novel` is width-stable (SAEs
  lack canonical units, parent C4).
- **Seeds:** ≥ 3 SAE seeds; `ρ_novel` reported with across-seed variance (the method-seed null).
- **SAE-quality gate (parent §7 W4):** accept a fit only if FVU and dead-latent fraction are in
  the pre-set band. **Note (the lesson):** FVU/FVE is a *fit-quality* gate, **not** a faithfulness
  metric — high explained variance does not imply the behavioural delta was captured. Faithfulness
  is measured separately by `R_KL` (§6.2). This is exactly why W9 exists.

---

## 6. Metrics and frozen readout rules

Thresholds below are calibrated on **control data only** (N3, N4, positive control) before the
real Δa is unblinded (§9).

### 6.1 Novel-direction fraction `ρ_novel`
For each Diff-SAE decoder direction `d_j`: compute the energy of `d_j` projected **outside** the
span of the pre-existing feature space (operationalised two ways, both reported: (i) projection
onto the top-PCA subspace of *before* activations; (ii) projection onto the frozen Gemma-Scope
base-feature dictionary). A direction is **novel** iff its out-of-span energy exceeds the **95th
percentile of the N3 random-delta** distribution **and** it passes the §2.2 **direct-activation
cross-check** (its decoder direction does not activate on *before* activations). `ρ_novel(L)` =
novel fraction at layer L, with bootstrap CI over features and across-seed variance.

- **Readout rule:** `ρ_novel ≤ N3 floor` at all layers → **cross-instrument confirmation of
  re-weighting** (agrees with the Delta-Crosscoder `emergent_frac=0`, recomputed from
  `w4_crosscoder/delta_crosscoder.json`). `ρ_novel ≫ N3 floor` + direct-activation-confirmed →
  **H_new_content**: report the novel directions as the upgrade (auto-interp + causal follow-up).

### 6.2 Behavioural faithfulness `R_KL` (the crux number)
Patch a reconstruction back through the after-model and measure recovered KL, following the
activation-difference-SAE protocol:
```
baseline gap  = KL( P_after(true)  ||  P_after(a_before patched in at L) )
recovered     = KL( P_after(true)  ||  P_after(a_before + reconstruction at L) )
R_KL          = 1 − recovered / baseline_gap
```
Report `R_KL` for three reconstructions, each with bootstrap CI, per layer:
- `R_KL(diff-sae)` — the Diff-SAE delta reconstruction `Δâ`.
- `R_KL(crosscoder-recon)` — the Delta-Crosscoder's reconstruction (recompute from artifact).
- `R_KL(crosscoder-error)` — the crosscoder's **residual** term (what it failed to model).

- **Interpretation (frozen):** if `R_KL(crosscoder-error)` is comparable to
  `R_KL(crosscoder-recon)`, the crosscoder leaves behaviourally-relevant signal unmodelled → the
  re-weighting claim is reported **with that faithfulness caveat** and the Diff-SAE
  reconstruction (higher `R_KL` expected) becomes the preferred mechanism lens. If
  `R_KL(crosscoder-recon) ≫ R_KL(crosscoder-error)`, the crosscoder is behaviourally faithful and
  `emergent_frac=0` stands as-is. This is **characterisation**, reported whichever way it lands —
  not a pass/fail gate.

---

## 7. Statistical analysis plan (frozen)

- Nonparametric bootstrap (≥ 1000 resamples) CIs on **every** reported number — `ρ_novel`, each
  `R_KL`, all figure quantities. No bare point estimates.
- BH-FDR q = 0.05 over the family of per-feature novel-direction tests (look-elsewhere control).
- Effect sizes vs the **N3/N4 floors**, never vs zero (parent §5).
- Width × seed stability reported explicitly (C4); a conclusion that is not width/seed-stable is
  labelled as such.
- Promotion (parent §2.0): rank discovery-half novel directions by out-of-span energy; promote
  the top-`m` (`m` fixed here = 20) + any theoretically flagged; test once on the confirmation
  half.

---

## 8. Threats to validity (budget; stat ± syst)

| Threat | Effect | Mitigation |
|---|---|---|
| Crosscoder leaves behavioural signal in its residual | `emergent_frac=0` could be instrument-blind | the `R_KL` recon-vs-error split **is** the test; Diff-SAE as independent lens |
| High FVU read as faithfulness | false confidence in "well-trained → meaningful" | FVU is a fit gate only; faithfulness = `R_KL` (§5, §6.2) |
| Δa dominated by high-norm outlier dims | inflates apparent structure | robust-scale Δa; report `ρ_novel` with and without outlier-dim clipping |
| Off-distribution patching in `R_KL` | inflates/deflates recovered KL | patch on-distribution activations only; mean/resample floor, never zero (parent §5.1) |
| Diff-SAE fits position identity, not the rewrite | spurious structure | N4 shuffle must collapse it |
| Feature discovery↔validation leakage | inflated novel-direction claims | probe manifest disjoint from `B`; confirmation-half promotion |
| Width/sparsity choice | width-dependent `ρ_novel` | C4 ≥ 2 widths; report stability |

---

## 9. Execution runbook (strict order; fail-fast)

1. **Preflight gate (fail-fast, before any training).** Port one cached crosscoder number to AWS
   and reproduce it within tolerance — recompute crosscoder **FVU @ L20** from the harvested
   activations and check it against `w4_crosscoder/delta_crosscoder.json` (read the JSON; do not
   transcribe). Match → the activation pipeline survived the Modal→AWS port. Mismatch → **HALT**,
   the harness is invalid (fail-loud, no try/except swallowing).
2. **Develop on control data only.** Build and tune the Diff-SAE pipeline + the `ρ_novel` / `R_KL`
   estimators on N3, N4, and the positive control. Freeze the §6 thresholds here. Tag
   `w9-diffsae-prereg` + record commit SHA + UTC. **No peek at the real Δa.**
3. **Controls live (gate).** Positive control recovers the planted direction; N3 floor measured;
   N4 collapses to chance. Fail → fix harness before the real contrast.
4. **Unblind once.** Compute the real `Δa` readouts (`ρ_novel`, `R_KL`) a single time; apply the
   frozen §6 rules. Promote novel directions (if any) to the confirmation half once.
5. **Figures + artifacts** (§10), then **critic** on a different base model (parent §10).
6. **Feed W7.** Update the mechanism synthesis with the cross-instrument result, tagged
   DISCOVERY/CONFIRMATORY, whichever way it landed.

---

## 10. Artifacts, logs, data, and the figure suite (the visual editions)

**Everything is persisted and provenance-stamped.** Nothing is reported that is not on disk with
a script + input hash behind it (parent §9 artifact registry).

### 10.1 Artifacts + data (canonical, on the results volume `w9_diffsae/`)
- `activations_manifest.json` — per tensor: path, content-hash, shape, dtype, layer, model
  (before/after/random), token-type mask, n_tokens, harvest commit SHA.
- `diffsae_<L>_<width>_<seed>.pt` — trained Diff-SAE checkpoints + `config.yaml` (k, width, lr,
  steps, seed, layer).
- `features_<L>.parquet` — **per-feature table**: feature_id, decoder_norm, activation_freq,
  image_token_mass, out-of-span-energy, novel_flag, direct-activation-before score, auto-interp
  label (exploratory). The machine-readable lineage-map rows (parent §7.0 schema).
- `metrics.json` — FVU + dead-latent frac (per fit); `ρ_novel` + CI per layer/width/seed; the
  three `R_KL` values + CIs per layer; N3 + N4 floors; positive-control recovery. All numbers the
  figures cite live here.
- `controls.json` — N3 random-delta, N4 shuffle, positive-control outputs.
- `run.log` (human) + `events.jsonl` (structured, append-only) + realised GPU-h per stage.
- `artifact_registry.json` — every figure/number → generating script + input hashes + tag.

### 10.2 Figure suite — highly effective visual editions
Each figure **illustrates a claim independently backed by a number + CI + null** (a figure is
never evidence on its own, parent §7.0/W8 discipline). Rendered as **PNG (review) + PDF (paper)**,
colourblind-safe palette, every panel carrying error bars/CI bands, the **null overlaid**, and a
provenance footer (run id · commit SHA · input hash · DISCOVERY/CONFIRMATORY tag). Plain-language
finding in the title; "how to read" line; raw context in the caption.

1. **`fig_w9_novel_spectrum`** — *the headline re-weighting-vs-new chart.* Histogram of Diff-SAE
   decoder directions' out-of-span energy, with the **N3 random-delta null shaded** and the
   novelty threshold line; the "novel" tail annotated with its fraction + CI. Title states the
   finding ("the delta lives inside Gemma's existing feature span" or the upgrade).
2. **`fig_w9_kl_faithfulness`** — *the crux faithfulness chart.* Grouped bars per layer: Diff-SAE
   recon · crosscoder recon · **crosscoder error term**, each with bootstrap CI; dashed line =
   total behavioural gap. The "is the crosscoder residual-blind?" answer at a glance.
3. **`fig_w9_faithfulness_vs_fve`** — *the lesson plot.* Scatter of FVE (x) vs `R_KL` (y) for
   Diff-SAE vs crosscoder, showing high explained-variance ≠ high faithfulness (why FVU is not a
   faithfulness metric).
4. **`fig_w9_cross_instrument`** — *do the two instruments agree?* Per-feature scatter: Diff-SAE
   change-magnitude vs Delta-Crosscoder relnorm (recomputed from artifact), coloured by
   image-token mass; the identity trend = agreement.
5. **`fig_w9_delta_map`** — *independent re-discovery of the W4 signature.* Scatter:
   before-activation freq vs delta-magnitude, coloured by image-token mass; the
   suppress-on-text image cluster should reappear from this independent instrument.
6. **`fig_w9_stability`** — *robustness.* Heatmap of `ρ_novel` across L5/L12/L20 × widths ×
   seeds; flat = width/seed-stable conclusion (C4).
7. **`fig_w9_controls`** — *the instrument works.* Small-multiples: positive-control planted-
   direction recovery, N3 floor, N4 shuffle collapse. The control panel that licenses panels 1–6.

Every figure is critic-reviewed before it enters W7.

---

## 11. Pre-registered prediction grid (filled at unblinding)

| Signal | H_reweight (corroborate) | H_new_content (upgrade) | H_null |
|---|---|---|---|
| `ρ_novel` vs N3 floor | ≤ floor, all layers | ≫ floor + direct-activation-confirmed | within seed noise |
| `R_KL`: crosscoder recon vs error | recon ≫ error (delta captured) | error ≈ recon (crosscoder residual-blind) | both ≈ N3 |
| Diff-SAE vs Delta-Crosscoder emergent | agree (~0 novel) | diverge (Diff-SAE finds content) | n/a |
| W4 suppress-on-text cluster (fig 5) | re-appears from Diff-SAE | re-appears + new structure | absent |

Pre-commit to reporting the full grid whichever way it lands (parent §6 step 5).

---

## Appendix — method references
BatchTopK SAEs, Bussmann/Leask/Nanda, arXiv:2412.06410 · Activation-difference SAEs + *Diffing
Toolkit* (science-of-finetuning) · *Activation Differences Reveal Backdoors: A Comparison of SAE
Architectures*, arXiv:2605.07324 · Crosscoder sparsity artefacts + Latent Scaling, arXiv:2504.02922
· Delta-Crosscoder, arXiv:2603.04426 · parent spec `prereg-v10` (`80b1167`).
