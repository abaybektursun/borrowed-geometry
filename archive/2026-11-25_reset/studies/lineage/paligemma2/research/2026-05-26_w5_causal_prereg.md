# W5 — Causal test of the W4 gain-control hypothesis (PRE-REGISTRATION)

**Confirmatory** causal test for a promoted exploratory hypothesis (spec §2.2 / §7 W5).
Frozen BEFORE running. This file is the W5 pre-reg; the lab journal
(`2026-05-26_lineage_journal.md`) is read-only for this agent — results are reported
back to the human, not written into it.

- **Spec:** `research/2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`.
- **W4 target artifact:** `/vol/results/w4_lm_drift/lm_feature_drift.json` on `pg-results`
  (run `ap-zchMcz…`, journal §"#3 W4"). **L20 / width-16k / average_l0_71**, SAE
  `layer_20/width_16k/average_l0_71`, gate_pass=True (FVU/loss-rec inside the frozen bar).
- **Output:** `/vol/results/w5_causal/` on `pg-results` (distinct dir; `vol.commit()`).

---

## 0. The hypothesis under test (from W4, exploratory → now causal)

W4 (Gemma-Scope text-SAE lens on the LM before→after) found the LM rewrite is
**re-weighting** existing features, and the KEY inverted result: the **SUPPRESSED**
class — not emergent/amplified — is the one whose activation **mass concentrates on
image-token positions** in the multimodal forward. At **L20/16k**: suppressed class
(n=258) pooled image-mass fraction **0.709** vs preserved **0.312** (excess **+0.40**),
replicated held-out (0.709). Chance image-fraction ≈ 0.964 (image tokens dominate the
multimodal token budget), so *every* class sits below chance in pooled terms; the
load-bearing contrast is **suppressed ≫ preserved** (a feature cluster that is
disproportionately image-driven yet is turned DOWN on text in the after-LM).

**Hypothesis (H_gc):** PG2 ingests vision not by new "vision" latents but by
**suppressing, on text, a feature cluster that is disproportionately driven by image
tokens** (gain-control / re-allocation). If true, this cluster is *functionally
load-bearing for multimodal behaviour* → perturbing it must disrupt multimodal
performance (esp. image-grounded **RefCOCO**, S_B=0.00 = entirely LM-installed) **more
than perturbing a random equal-size latent set**, with a **monotone dose-response**.

**Null (H0):** the suppressed-image cluster is an epiphenomenon of the text-SAE lens;
steering it moves the battery **no more than random**, or with no monotone dose-response.
If H0 holds → **the gain-control hypothesis is NOT supported** and we say so (the finding).

---

## 1. Steering target + controls (the exact latent sets)

The W4 JSON stores only `top_candidate_clusters` (emergent/amplified) + per-class
*aggregate* stats — **NOT** the suppressed latent IDs. So W5 **recomputes** the exact
L20/16k suppressed set deterministically by re-running the *frozen* W4 estimator
(`infra/pg/lm_feature_drift.classify_latents`) on a fresh matched harvest (same Pile
protocol, same tokenizer parity, same thresholds). Determinism is asserted by
reproducing the W4 class counts (L20/16k expected: suppressed **258**, preserved
**10164**, amplified **1636**, emergent **10**, drifted **18**, dead **4298**). The
recomputed IDs + their image-mass fractions are written to
`/vol/results/w5_causal/target_latents.json` (provenance for the steered set).

- **TARGET (steered set) = `SUPPRESSED_IMG`:** the suppressed-class latents (log2 freq
  ratio ≤ −1, FDR-sig) **restricted to the image-concentrated ones** — per-latent
  multimodal `image_mass_fraction > chance`-free criterion: we take suppressed latents
  whose own image-mass fraction exceeds the **preserved-class latentwise mean** (the
  empirical within-LM position-agnostic reference, ≈0.33). These are exactly the
  "suppressed AND image-driven" latents H_gc is about. (We also report steering the
  **full 258** suppressed set as a robustness arm.)
- **CONTROL-1 (random) = `RANDOM_FREQ_MATCHED`:** an equal-size set drawn from the LIVE
  latent population, **frequency-band-matched** to the target (binned by after-firing
  frequency so the random set has the same activation-frequency profile — a fair
  energy-matched control, not trivially-dead latents). Fixed seed (1337). The
  pre-declared primary control (spec §2.2 "random equal-size set").
- **CONTROL-2 (contrast) = `AMPLIFIED_TXT`:** an equal-size set from the **amplified**
  class restricted to **text-concentrated** latents (image-mass fraction *below* the
  preserved mean). This is the directional opposite of the target (amplified-on-text vs
  suppressed-on-image) — if H_gc is specific, steering AMPLIFIED_TXT should NOT disrupt
  image-grounded RefCOCO the way SUPPRESSED_IMG does.

All three sets are equal size n = |SUPPRESSED_IMG| (cap the random/amplified draws to
match). Steering directions = the SAE **decoder directions** `W_dec[id]` (unit-normalized),
the learned local manifold axes (Gemma-Scope decoder columns).

---

## 2. The intervention — bidirectional manifold-steering (spec §2.2, §5.1; Wurgaft 2026)

Operating model = a **task-capable** PG2 (the realized "after"). Primary = **PG2-mix**
(task-tuned, ready for `detect`/VQA out-of-the-box) IF its zero-shot RefCOCO/VQA operating
point is healthy; the suppressed cluster is a property of the PT LM, and Mix only further
re-weights it (W6), so Mix is a *stronger* test (if the cluster still matters after Mix
tuning, gain-control is robust). We ALSO run PG2-pt as the faithful-to-W4 arm. The
operating-point smoke (step A below) picks which model(s) have enough RefCOCO signal to
show a dose-response; reported transparently.

Intervention site = the **L20 decoder residual stream** (the exact W4 SAE site, hooked via
`gemma_scope.ResidualHarvest`-style forward hook on `language_model.layers[20]` output).
For each token's residual `x`, with SAE encode `f = SAE.encode(x)` and per-latent decoder
unit-direction `ŵ_i`:

- **AMPLIFY (↑), dose α≥1:** push the target features harder along their own directions,
  scaled by their present (reconstructed) activation — stays on the data manifold (we add
  more of a direction the model already uses):
  `x' = x + (α−1) · Σ_{i∈S} f_i · ŵ_i`.
  (α=1 ⇒ no change; α=2 ⇒ double the cluster's feature component; etc.)
- **ABLATE (↓), dose β∈[0,1] → and overshoot β>1 toward resample:** move the target
  features toward their **resample floor** (NEVER zero — spec §5.1). Resample value
  `r_i` = the feature activation drawn from the **empirical distribution of f_i across
  the batch's other positions** (resample-ablation, Conmy/Wurgaft); mean-ablation
  (`r_i = E_batch[f_i]`) as the reported alternative floor. Ablate:
  `x' = x + Σ_{i∈S} ((1−β)·r_i − (1−1)·f_i) ... ` i.e.
  `x' = x − β·(f_i − r_i)·ŵ_i summed over i` → at β=1 the feature is replaced by its
  resample/mean value (the floor), at β=0 unchanged. **Zero-ablation is explicitly
  forbidden and never run.**

We steer the SAE **feature component** only (the projection onto the target directions),
leaving the orthogonal residual untouched — this is the "along the data manifold"
discipline (the SAE directions parameterize the local manifold; we never push into a
random off-manifold direction). Reconstruction error of the SAE is kept in `x` (we add/subtract
to the real residual, not to the recon), so the forward stays on-distribution.

**Dose ladder (pre-registered):**
- AMPLIFY α ∈ {1.0, 1.5, 2.0, 3.0, 4.0, 6.0}  (1.0 = control point / no-op)
- ABLATE  β ∈ {0.0, 0.25, 0.5, 0.75, 1.0}     (0.0 = no-op; 1.0 = full resample floor)

Each dose × each set (SUPPRESSED_IMG, RANDOM_FREQ_MATCHED, AMPLIFIED_TXT) × each task
(RefCOCO acc@0.5, VQAv2 soft-acc). Same eval data, same greedy decode, same scorer as the
A1 battery (`battery_tasks._refcoco_score`, `transfer_a1.vqa_soft_accuracy`).

**Position arms (secondary, localizes the effect):** primary = steer at **all positions**;
secondaries = **image-token positions only** and **text-token positions only** (the W4
prediction is that the cluster is gain-control for *image* ingestion — ablating it at image
positions should bite hardest; amplifying the suppressed-on-text cluster *at text positions*
re-introduces what the after-LM turned off).

---

## 3. Success criterion (PRE-REGISTERED — declared before any result)

H_gc is **SUPPORTED** iff BOTH hold on the image-grounded task (RefCOCO, the cleanest
LM-installed capability), reported with bootstrap CIs and FDR over the multi-test family:

1. **Monotone dose-response:** the SUPPRESSED_IMG steering curve (RefCOCO acc vs dose) is
   monotone in at least one direction (amplify or ablate) — Spearman |ρ| with dose ≥ 0.9
   AND the end-to-end effect (max-dose vs no-op) exceeds the eval's bootstrap noise band.
2. **Beats random:** at matched max dose, |Δacc(SUPPRESSED_IMG)| > |Δacc(RANDOM_FREQ_MATCHED)|,
   with non-overlapping bootstrap 95% CIs (or a permutation-test p<0.05 on the set-label,
   FDR-controlled across {RefCOCO, VQA} × {amplify, ablate}).

**Directional prediction (H_gc-specific, not required for "supported" but strengthens it):**
SUPPRESSED_IMG disrupts **RefCOCO more than VQA** (RefCOCO is image-grounded; S_B=0.00),
and AMPLIFIED_TXT (the contrast set) disrupts RefCOCO **less** than SUPPRESSED_IMG.

If (1) and (2) fail → **H_gc NOT SUPPORTED**; reported as-is (gain-control hypothesis
fails the causal test). No spin (hard rule 4).

---

## 4. Prong 2 — activation patching to localize the rewrite (spec §7 W5; Zhang & Nanda 2024)

Locate **which LM layers/positions carry the installed image→answer capability**. On
**RefCOCO** (primary; S_B=0.00 ⇒ entirely LM-installed) + **VQAv2** (secondary), build
clean/corrupt pairs and patch the clean LM residual into the corrupt run across all 26 LM
decoder layers, separately at **image-token** vs **text-token** positions.

**Corruption methods (varied — Zhang & Nanda best practice; report sensitivity, not one
number):**
- **C-img-resample:** corrupt = same prompt, **different image** (resampled from another
  eval example). Patch clean→corrupt: which layer restores the clean answer.
- **C-expr-swap (RefCOCO):** corrupt = same image, **referring expression from another
  example** (different referent). For VQA: **question swap**.

**Patch granularity:** per LM layer L ∈ [0..25], patch the residual at L for (a) ALL
positions, (b) image positions only, (c) text positions only. (Resample-patch: we copy the
clean activation tensor into the corrupt forward — this IS resample/mean-style, never
zero.)

**Metrics (varied — report sensitivity):**
- **logit/logprob** of the clean answer's first answer-bearing token (RefCOCO: first `<loc>`
  token of the GT box; VQA: first token of the majority answer) — the continuous patching
  metric (clean-logit recovery, normalized 0=corrupt,1=clean).
- **task metric** (RefCOCO acc@0.5; VQA soft-acc) under patching — the behavioural readout.
- **target token** varied: first vs all 4 `<loc>` tokens (RefCOCO).

**Read-out:** the layer-resolved recovery curve. W4 predicts the **lower LM** carries most
of the rewrite (depth gradient) → expect peak recovery in early/mid layers and at
**image-token positions** (where the gain-control feature lives). Reported with the
corruption × metric × target-token sensitivity grid + bootstrap CIs.

---

## 5. Statistics + discipline

- Bootstrap ≥1000 resamples for every reported acc / Δ / recovery CI (spec §5).
- **FDR** (BH q=0.05) over the multi-test family: {tasks} × {amplify, ablate} × {set
  contrasts} for steering; {corruption} × {metric} × {target} for patching.
- **NEVER zero-ablate** (resample/mean floor only). **NEVER try/except to hide errors**
  (fail loud). **Commit nothing to git** (new files only). All compute on Modal B200/H200,
  `--detach` for long runs. Local only for edits / `py_compile` / `modal run` dispatch.
- Eval N: RefCOCO testA + VQAv2 validation, ≥500 items per cell (spec §5 sample-size);
  steering uses a fixed eval subset (same items every dose/set) so deltas are paired.

---

## 6. Run plan

- **A. Smoke/discovery (one job):** recompute L20/16k suppressed IDs + image-mass (assert
  W4 counts reproduce) → write `target_latents.json`; measure PG2-pt & PG2-mix zero-shot
  RefCOCO acc@0.5 + VQA soft-acc to fix the operating point + pick steered model(s).
- **B. Steering (detached):** full dose ladder × 3 sets × 2 tasks × position arms.
- **C. Patching (detached):** layer sweep × 2 corruptions × {img,txt,all} positions × 2
  metrics, RefCOCO (primary) + VQA.
- Files: `infra/pg/lm_steering.py`, `infra/pg/lm_patching.py`, `infra/modal_pg_w5.py`.
