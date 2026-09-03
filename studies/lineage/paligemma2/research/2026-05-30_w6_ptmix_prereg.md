# PRE-REGISTRATION — W6 / PT→Mix: what does the SECOND fine-tune change?

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Is task-tuning (PaliGemma PT→Mix) re-weighting of existing features or installation of new
ones — and how does that compare to the first fine-tune (Gemma→PT, = W9)?**

- **Status:** PRE-REGISTRATION, frozen before the real `Δa_mix` contrast is computed. Post-freeze
  measurement on the **W6 PT→Mix axis** of the master spec (§7 W6, §2.5 secondary axis). Carries
  **NO confirmatory weight** — it enriches/qualifies the W7 mechanism synthesis (cannot overturn
  the A1/A2 anchors).
- **Parent spec (frozen):** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`.
  Inherits its §2.0 discovery/confirmation split, §4 control trinity, §5 SAP conventions, §6
  blind protocol, §7.0 lineage-map schema.
- **Instrument (frozen, inherited verbatim from W9):** the Diff-SAE pipeline
  (`2026-05-28_w9_diffsae_prereg.md`, freeze `3d682da`) — BatchTopK SAE on the activation delta,
  ρ_novel (out-of-span energy vs N3 floor + §2.2 direct-activation cross-check), R_KL behavioural
  faithfulness, sealed discovery↔confirmation half, N3/N4 controls. **The §6 readout rules are
  frozen from W9 and are NOT re-tuned here.** The only change is the model pair.
- **Code freeze:** tag `w6-ptmix-prereg`, authoritative commit **`44737fb`** (`infra/aws-pg`:
  the `build_pt_mix` harvest + `--pair pt-mix` parametrization + the subspace positive-control
  readout). The tag was re-pointed twice (`350f513` → `7ba53c5` → `44737fb`) for two pre-unblind,
  **control-data-only** corrections (the subspace readout; a launcher capacity-fallback). **No real
  `Δa_mix` was observed before the final re-point; the unblind ran strictly after `44737fb`.** The
  original prose drafted against `350f513`; cite `44737fb` everywhere downstream.
- **Compute:** AWS `pg` launcher, `g6e.8xlarge` (1× L40S 48 GB). ~8–10 GPU-h. No preflight gate
  (W9 already validated the Modal→AWS activation pipeline; there is no prior PT→Mix reference
  artifact to reproduce).
- **Provenance discipline (parent CLAUDE.md):** no baseline number baked into prose; the W9 PT
  comparison numbers are read from `results/w9_unblind_v2/metrics_merged.json` at analysis time.

---

## 1. The object measured

- **AFTER** = `google/paligemma2-3b-mix-224` LM residual at layer L (task/instruction-tuned).
- **BEFORE** = `google/paligemma2-3b-pt-224` LM residual at layer L (the W9 "after").
- Both are released models with identical architecture + tokenizer (Mix is a fine-tune of PT), so
  the SAME multimodal forward yields token-paired residuals. **No decoder surgery, no leak gate**
  (unlike W9's synthetic decoder-reset "before"). Build gate: the Mix decoder must differ from PT
  (else the fine-tune is a no-op); both forwards finite.
- **`Δa_mix = a(Mix) − a(PT)`** at matched multimodal inputs (same RefCOCO-testA + TextVQA probe
  as W4/W9, 384 images each, image_fraction ≈ 0.96), at **L5 / L12 / L20**.

This isolates the **second** fine-tune's contribution. The first fine-tune (Gemma→PT, the
multimodal pretraining delta `Δa = a(PT) − a(base-gemma2)`) IS W9. Putting the two side by side is
the deliverable.

## 2. Competing hypotheses

| Hypothesis | Meaning | Killed by |
|---|---|---|
| **H_reweight_mix** (corroborate) | task-tuning re-weights existing PT features; the change lies in the span of the PT feature space | ρ_novel ≫ N3 floor **and** direct-activation-confirmed |
| **H_new_mix** (upgrade) | task-tuning installs genuinely new directions the PT model lacked | ρ_novel ≤ N3 floor **and** the crosscoder error carries no excess KL |
| **H_null** (artefact) | the measured `Δa_mix` structure is within method-seed / random-delta noise | `Δa_mix` effects exceed the N3/N4 floors at the pre-set FDR |

**Pre-registered prediction grid (filled at unblinding):**

| signal | H_reweight_mix | H_new_mix | H_null |
|---|---|---|---|
| ρ_novel (sealed half) vs N3 floor | ≤ floor / near-zero | ≫ floor + cross-check-confirmed | within seed noise |
| text-stratified cross-check survivors | 0 | > 0 (on text tokens) | 0 |
| R_KL crosscoder recon vs error | recon ≫ error | error ≈ recon | both ≈ N3 |
| **vs W9 (Gemma→PT)** | similar mechanism (both re-weighting) | DIFFERENT — second tune installs what first did not | n/a |

The cross-study comparison is the load-bearing novelty: **does the same re-weighting mechanism
describe BOTH fine-tunes, or does task-tuning behave differently from multimodal pretraining?**

## 3. Frozen readout rules (inherited from W9 §6, verbatim)

- **ρ_novel:** fraction of Diff-SAE decoder directions whose out-of-span energy (1 − ‖Uᵀd‖², U =
  top-PCA of BEFORE=PT activations, var_threshold 0.95, max_r 512) exceeds the **N3 random-delta
  95th-percentile floor** (measured on control data for THIS pair) AND survives the §2.2
  direct-activation cross-check (random-unit-dir null, BH-FDR q=0.05, ≤256 candidates). Reported
  out-of-sample on the **sealed ~25% confirmation half**, with across-seed bootstrap CI, and
  additionally **text-stratified** (the behaviourally-relevant token population).
- **R_KL:** patch reconstruction through the after (Mix) model at L; KL over kept text positions;
  R_KL = 1 − recovered/baseline, paired text-position bootstrap CI. Variants: diffsae_x16,
  diffsae_x32, crosscoder_recon, crosscoder_error. Rule: cc_recon ≫ cc_error ⇒ crosscoder
  behaviourally faithful; else re-weighting WITH faithfulness caveat.
- **Controls (run before unblind, control data only):** N3 random-delta floor (a random-perturbed
  PT decoder vs PT), N4 shuffle collapse, positive-control planted-direction recovery. Instrument
  gates: positive_recovers ≥ 0.8, N4 collapse ≤ 0.15.

## 4. Grid + run plan

- **Controls:** `pg run w9_controls --pair pt-mix` — N3 floors per (layer, width) + N4/positive
  gates. Output `results/w6_ptmix_controls/`.
- **Freeze:** tag `w6-ptmix-prereg`; record code SHA + controls SHA + UTC. **No peek at real Δa_mix.**
- **Unblind once:** `pg run w9_unblind --pair pt-mix` over L5/L12/L20 × {x16, x32} × seeds {0,1,2}
  + the crosscoder R_KL terms. Output `results/w6_ptmix_unblind/`.
- **Figures + critic + report:** regenerate the 5-figure suite; adversarial critic on a different
  base model; write the result with the explicit **W6 vs W9** comparison. Fold into W7 as
  enrichment.

## 5. Caveats carried forward from W9

Same structural limits apply (this is the same instrument on a different pair): ρ_novel is a
conservative upper bound under the amplification confound (C4); the probe is image-token-dominated
so ρ_novel/cross-check are image-heavy while R_KL is text-only (C5); both crosscoder and Diff-SAE
are sparse k=100 → shared blindness to a dense change is bounded only behaviourally by R_KL (C2);
in-sample→sealed-half firewall is enforced (C1, the W9 critic's must-fix). The N3 floor is one
random-init seed. Cross-instrument feature-level matching is deferred (agreement is at the scalar
level: W6 ρ_novel vs W9 ρ_novel).

## 6. What would make this interesting

If **both** fine-tunes re-weight (ρ_novel ≈ 0 for both), the lineage story generalises: PaliGemma
adapts a pretrained LM — at BOTH stages — by re-allocating existing features, never installing new
ones. If **PT→Mix differs** (ρ_novel ≫ 0 where Gemma→PT was ≈ 0), then task-tuning is
mechanistically distinct from multimodal pretraining — a genuinely new finding about WHERE in the
training pipeline new features (if any) get installed. Either way it is reported as it lands.
