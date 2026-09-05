# Brainstorm — Extracting Useful Computation from Gemma 4 for OGBench

**Date:** 2026-05-27
**Status:** Divergent brainstorm + a rigor pass. NOT a plan of record. Ideas carry a verdict tag from self-review; tags are honest, not promotional.
**Anchors:** `MISSION.md` (north-star), `paper/DRAFT.md` (established results + controls), `research/2026-05-25_mps_execution_journal.md` (the retracted MPS run — read its entry-11 post-mortem), the May-2026 Gemini manifold-preservation survey (citations verified: MPS-Tuning 2508.12877, VLA-GSE 2605.06175, AEGIS 2604.16067, FRAPPE 2602.17259, Being-H0.5 2601.12993, RETAIN 2512.08333, MAPS 2511.19878, VLM2VLA 2509.22195, Robot-DIFT 2602.11934, LIDEA 2604.10677).

**How to read this.** Each idea: *Tests* (what question), *Lineage* (which method/experiment), *Review* (the confound/assumption that would bite, + a verdict). Verdicts: `KEEP` / `FIX-FIRST` / `UNDERPOWERED` / `NEEDS-PREREQ` / `DIFFERENT-PROJECT` / `WEAK`.

---

## Cross-cutting confounds (these bite most ideas — stated once, referenced by code)

- **[C1 — Power trap].** cube-double-task1 has σ≈22, seeds swing 8→86% on identical config (MPS journal entry 5; their own RT21). n=6 cannot resolve a <~15pt effect. **Any idea that compares *means* on cube-double is underpowered by default** unless it does a variance-first power analysis.
- **[C2 — Ceiling/noise bind].** scene-task1 saturates ~100% with ~zero variance (no headroom); cube-double has headroom but is seed-chaotic (no power). Mean-delta claims are squeezed between a ceiling and a noise floor. **You need a Goldilocks task (headroom + tractable variance) before any score-comparison idea is meaningful** → see N2.
- **[C3 — Random-substrate control].** The mission's own falsifier: "useful = extracted from Gemma" holds only if the pretrained substrate beats a *matched random/shuffled* substrate. Several ideas below would also "work" with random high-dim features (reservoir effect). Each must carry the random control or it proves nothing about Gemma.
- **[C4 — FT-attribution].** The moment we unfreeze and fine-tune, a gain may be the fine-tuning, not the borrowed geometry. Every FT-based idea needs a **FT-from-random-init, matched-capacity** control to attribute the gain to *borrowing* vs *training*.
- **[C5 — Drift noise floor + basis-rotation].** CKA/Gram drift has a bf16 cross-GPU noise floor (MPS S1: identical config gave drift 0.035 vs 0.022). Worse, low drift is *representational*, not *functional* — a head can rotate its basis while preserving function, or stay still simply because gradients never reached it. **Drift alone never identifies load-bearing computation; pair it with causal ablation.**
- **[C6 — Method-domain gap].** Gemini's methods target other domains: MPS-Tuning/ManiPT = VLM few-shot classification; AEGIS = flow-matching VLA; LIDEA = human-video→robot; Being-H0.5 = deployment-time. Porting any of them to *offline-RL on state-vectors* changes what is being tested. Not fatal — but name the shift each time.

> **Most important single finding of this review (see N6):** because mean-deltas on cube-double are underpowered (C1) and scene is ceilinged (C2), the highest-EV ideas are the **mechanism/structure probes** that yield *many measurements per run* (per-head, per-singular-direction, per-component), not the ones chasing *one noisy scalar* (success-rate delta). The portfolio should tilt hard toward mechanism.

---

## Cluster 1 — What survives fine-tuning ("where does it hide")

**1.1 Drift tomography.** Full-FT the slice on a task; log per-head Gram/CKA drift over training; ask which heads (e.g. the dual-measurement set L26.28, L27.x) stay put.
- *Lineage:* MPS MAR (Gram) as a microscope; paper §4 head set.
- *Review:* **[C5]** drift ≠ importance (basis rotation; un-reached heads). Alone it's correlational. **`FIX-FIRST`** — only interpretable when paired with 1.2 and a measured drift noise floor.

**1.2 Ablate-the-survivors.** After FT, zero the low-drift heads; collapse ⇒ they carried the load.
- *Review:* The causal complement to 1.1. Confound: ablation in a *fine-tuned* network tests the FT'd circuit, not necessarily the borrowed one — run on both frozen and FT'd checkpoints to separate. **`KEEP`** (as the partner of 1.1).

**1.3 Scramble dose-response.** Step the substrate from pretrained→corrupted; plot OGBench score vs corruption.
- *Lineage:* extends the NC1 random-init control into a continuum.
- *Review:* **wrong corruption operator.** Interpolating toward a *random draw* is ill-defined (which draw?) and passes through Gemma's `attention_scaling=1.0` pathology (memory: near-one-hot attention on random init) — the curve would track that artifact, not "geometry destruction." **`FIX-FIRST`** → use **shuffled-weights** corruption (N3) which preserves marginals/scaling.

## Cluster 2 — Spectral keep-vs-adapt (VLA-GSE)

**2.1 SVD-anchored IQL.** Split each weight: top singular components frozen (anchor), residual = trainable specialized experts.
- *Lineage:* VLA-GSE 2605.06175.
- *Review:* **wrong assumption** — top singular components carry the highest weight-*energy*, not necessarily the OGBench-*useful* structure. "Freeze top-k = preserve borrowed geometry" conflates variance with task-relevance. **`FIX-FIRST`** — don't assume k; measure it (2.2).

**2.2 Spectral preservation sweep.** Freeze only top-k singular directions, train the rest; find the k where transfer survives.
- *Review:* Self-correcting version of 2.1; yields a *curve* (many measurements, dodges C1). **[C4]** still needs the random-init spectral control. **`KEEP`** — high-EV mechanism probe.

**2.3 Goal-routed experts.** Shared frozen anchor + per-goal specialized experts.
- *Review:* **setup mismatch** — singletask-task1 is *one* goal; routing needs the multitask/`play` goal-conditioned variants, not the configs in use. **`NEEDS-PREREQ`** (switch datasets first).

## Cluster 3 — Gradient-space + the open gap (AEGIS)

**3.1 IQL collision test.** Full-FT + a forward-pass MAR (Gram) loss on OGBench IQL; does the cross-modal gradient collision occur, or coexist?
- *Lineage:* AEGIS's "cross-modal gradient asymmetry"; the unmapped offline-RL regime.
- *Review:* **temper the prior** — IQL's policy loss is advantage-weighted *regression* (MSE-like), so it is **not obviously gentler** than flow-matching MSE; the honest claim is "untested," not "IQL escapes." Still genuinely open and owns a gap. **[C4]** needs FT-from-random control. **`KEEP`** (reframe as open, not favorable).

**3.2 AEGIS-for-IQL.** Gram-Schmidt the control gradient orthogonal to the manifold-destroying direction.
- *Review:* **anchor-target problem (important).** AEGIS anchors to *VQA/pretraining-task* forward passes — i.e. it preserves Gemma's *language* ability. **The user does not care whether Gemma can still do VQA**; they care about preserving whatever helps OGBench, which is unidentified (that's the mission). So there is no clean anchor to project toward yet. **`NEEDS-PREREQ`** — requires first naming the directions worth preserving (Cluster 1 / 2.2).

**3.3 Destroy-direction diagnostic.** Project the IQL gradient onto the manifold-normal; measure how much control signal lives in geometry-destroying directions.
- *Review:* Pure measurement, no score-delta → dodges C1/C2. If most of the control signal *requires* destroying directions, that **explains the MPS H_null** and predicts preservation is futile. **`KEEP`** — cheap, explanatory, high-EV.

## Cluster 4 — Preserve *while* adapting (MAPS, RETAIN)

**4.1 Proximity schedule.** Lock the slice hard early, relax later.
- *Lineage:* MAPS 2511.19878.
- *Review:* **unverified premise** — assumes seed-variance is *born early*. MPS S1.5 trajectories show seeds diverging *across* training (divergence accumulates, e.g. R0 s42 2→16→56→68→74 vs s1337 →26), weakly contradicting an early-origin. **`FIX-FIRST`** — first locate *when* seeds diverge (ties to N1).

**4.2 Preserve+adapt soup.** Interpolate a frozen-backbone policy with a full-FT policy.
- *Lineage:* RETAIN 2512.08333.
- *Review:* **mis-described by me** — interpolating frozen-backbone (W0) with FT-backbone (W0+ΔW) just scales ΔW (a LoRA-magnitude knob), not a soup. The meaningful version pulls a *fully-FT'd* backbone back toward pretrained-init = WiSE-FT / L2-SP. Restate accordingly. **`FIX-FIRST`**.

**4.3 The 2×2 the MPS run should have been.** frozen / full-FT / +MAR / +HMS, variance-first, on-mission.
- *Review:* **[C1][C4]** — only valid after N1 (power) and on a non-ceilinged task (N2). On cube-double as-is it repeats the MPS underpowering. **`NEEDS-PREREQ`**.

## Cluster 5 — Meet Gemma in its own distribution (VLM2VLA + multimodal)

**5.1 Use Gemma's vision tower.** Render the scene, feed the image pathway, reuse visual-spatial priors.
- *Review:* **three wrong/under-examined assumptions.** (a) The pipeline loads only *text-decoder* layers (paper §2: L24–L29, 5376-d); the vision encoder is a *separate architecture, never loaded* — large new lift. (b) OGBench cube/scene singletask are **state-vector based** (paper §2/§3.1); there are no pixels unless we render MuJoCo ourselves. (c) My "in-distribution" claim is **wrong** — a rendered MuJoCo scene (flat-shaded primitives) is *not* a natural image; Gemma's natural-image priors may not engage, so it's a *different* OOD, not in-distribution. Still possibly high-upside, but the rationale I gave was flawed. **`FIX-FIRST`** + VERIFY rendering feasibility.

**5.2 Actions-as-language.** Encode state+goal as text/VQA, let Gemma reason, decode action.
- *Lineage:* VLM2VLA 2509.22195.
- *Review:* **different project.** Requires autoregressive *generation*, a state/action tokenization (continuous actions → lossy binning), and tests Gemma's *language generation*, not its frozen mid-layer geometry. Orthogonal to the mission's object of study. **`DIFFERENT-PROJECT`** (interesting, but a separate program).

**5.3 Tri-modal fusion.** image + text goal + state vector into Gemma's cross-modal space.
- *Review:* Inherits all of 5.1's caveats plus tokenization. **`DIFFERENT-PROJECT`**.

## Cluster 6 — Distillation (Robot-DIFT, FRAPPE, LIDEA)

**6.1 Manifold distillation.** Frozen 31B teacher → tiny student inheriting the geometry.
- *Lineage:* Robot-DIFT 2602.11934.
- *Review:* **interpretation ambiguity** — a successful student shows the *solution* is compressible, not that the *borrowed geometry* transferred. But contrasted against the paper's result (6.36M scratch transformer fails AR), "can a distilled student succeed where scratch fails?" is a sharp, well-posed test. **`KEEP-WITH-CARE`** (frame as compressibility, not identification).

**6.2 Future-latent alignment.** Aux loss: predict the frozen-Gemma latent of the *next* obs, co-optimized with IQL.
- *Lineage:* FRAPPE 2602.17259 (note: FRAPPE actually aligns to *external VFMs* for world-modeling; I overstated it as a generic "feature-loss coexists" proof — temper).
- *Review:* Aux target quality depends on the interface producing meaningful Gemma latents from OOD state-vectors (mild circularity). Provides a *dense* auxiliary signal (dodges C1). **`KEEP`**.

**6.3 Cross-task via shared manifold.** Align cube↔scene in Gemma feature space.
- *Lineage:* I stretched LIDEA — LIDEA bridges an *embodiment* gap (human↔robot), not a *task* gap (same embodiment). This is really shared-feature multitask, not LIDEA. **`WEAK`** (mislabeled; recast as multitask representation sharing if pursued).

## Cluster 7 — Lifts & manifold theory

**7.1 Koopman readout.** Learn a non-linear lift where the dynamics/value is linear.
- *Review:* **grandiosity risk** — "value linear in some feature space" is just a value approximator unless you specifically target the *transition operator*. The honest Koopman version learns observables where env transitions are linear ⇒ overlaps 6.2 (world-model). **`FIX-FIRST`** (scope to the transition operator or drop the Koopman label).

**7.2 Pure reservoir.** Train nothing in the substrate; only an input-lift + readout.
- *Review:* **[C3]** is the whole point here — a random reservoir is the control, so this *is* a borrowed-vs-random test by construction. But zero-trainable-interface will likely underperform the existing trained linear interface; the informative version is *minimal* trainable, swept. **`KEEP-WITH-FIX`** (sweep interface capacity → 0).

**7.3 Geometry-as-metric.** Goal-distance = GW/CKA distance on substrate features; do RL in that metric.
- *Review:* **tractability + arbitrariness.** Exact GW is NP-hard (use MPS's Gram upper bound). And the metric is only meaningful if the interface places goal-relevant states coherently — untested; with an arbitrary interface the metric is arbitrary. **`FIX-FIRST`**.

**7.4 RG coarse-grain.** Separate "relevant" (slow/large-scale) substrate directions from "irrelevant."
- *Review:* **hand-wavy without an operator** — there's no concrete coarse-graining defined on activations; as written it's PCA with a physics costume. **`WEAK`** unless given a real scale-separation scheme.

**7.5 Borrow only the statistics.** Replace the frozen transformer with a whitening/coloring transform fit to Gemma's activation covariance.
- *Review:* Clean, cheap, well-posed *lower-bound* probe: if 2nd-order geometry suffices, "borrowed geometry" is largely covariance; if not, higher-order structure is load-bearing. Naturally pairs with C3. **`KEEP`** — elegant ablation.

## Cluster 8 — Seed-variance as a probe (the one real MPS finding)

**8.1 Variance = substrate-task fit.** Hypothesis: per-task seed-variance tracks CKA alignment between Gemma's manifold and the task-optimal geometry.
- *Review:* **two issues.** (a) n=2 on the *task* axis (cube, scene) can't establish a correlation — needs a **task sweep** across OGBench (antmaze, cube-single/double/triple, scene, puzzle). (b) **circularity** — "task-optimal geometry" presupposes a solution; resolve via N5 (use from-scratch GCIQL features as the proxy target). **`FIX-FIRST`** but high-value — turns their noise into signal.

**8.2 Train-time manifold gating.** Detect a seed leaving the good manifold early; intervene.
- *Lineage:* Being-H0.5 (inverted from deploy-time to train-time — flag: not what the paper does).
- *Review:* **hindsight leakage** — "the good manifold" is defined by which seeds *eventually* succeed; you don't know that early without leakage. Hard to operationalize cleanly. **`WEAK`**.

## Cluster 9 — Circuit surgery (exploit dual-measurement)

**9.1 Head-graft.** Transplant the 4 named heads into a scratch OGBench net.
- *Review:* **input-dependence confound (real).** A head's computation depends on the residual-stream distribution feeding it; dropped into a scratch net it receives different inputs and won't reproduce its function. Heads aren't modular plugins. **`FIX-FIRST`** → recast as *in-context sufficiency*: ablate everything in the slice *except* the 4 heads, test in place.

**9.2 Cross-modality ablation.** Zero L24's heads on Walker2d, L26's on cube.
- *Review:* Already flagged in paper §1 as "the next decisive experiment." Low-confound, causal, on-mission. **[C5]** interpret against an ablation-of-random-heads baseline. **`KEEP`** — strongest surgery idea.

**9.3 Attention-pattern transplant.** Reuse QK routing, not values.
- *Review:* **input-dependence again** — attention patterns are computed from the actual tokens; on OOD state-vectors the QK patterns are whatever the interface yields, *not* the borrowed text-copying patterns. You'd have to hard-fix patterns, which breaks the premise. **`WEAK`**.

---

## New ideas surfaced *during* the review

**N1 — Variance/power budget FIRST (gating meta-experiment).** Before any cube-double comparison: run k frozen seeds, estimate σ, compute the minimum detectable effect, set n (or declare the comparison infeasible). This is RT21 operationalized as a *gate* every score-idea must pass. Cheap, prevents another $1180 null. **Prerequisite for 3.1, 4.1, 4.3, 8.1.**

**N2 — Goldilocks-task search.** Survey OGBench for a task with *both* headroom (not scene-saturated) and tractable variance (not cube-chaotic) — candidates: cube-single, scene harder variants, antmaze-medium. Without one, every mean-delta idea is trapped by C2. **Prerequisite for all score-comparison ideas.**

**N3 — Shuffled-weights as the canonical corruption.** Replace frozen→random interpolation (3.3's confound) with within-matrix weight shuffling: preserves marginal statistics and attention scaling, destroys learned structure. The clean "destroy geometry, keep statistics" control — and a better C3 than random-init.

**N4 — Functional (not representational) preservation map.** Since drift is basis-rotation-confounded (C5), define preservation *behaviorally*: how much does perturbing/ablating a component change the OGBench action? A causal preservation map replaces the correlational drift map. Merges 1.1+1.2+9.2 into one principled instrument.

**N5 — Use from-scratch GCIQL value-geometry as the "task-optimal manifold" target.** Resolves the circularity in 7.3 and 8.1: a working from-scratch GCIQL baseline already exists; its learned representation *is* an estimate of task-optimal geometry. Align Gemma to that, and measure alignment, without needing the unknown true optimum.

**N6 — Tilt the whole portfolio toward mechanism (strategic conclusion).** Given C1+C2, ideas producing *one* success-rate scalar per run are statistically starved. Ideas producing *many* measurements per run — per-head drift/ablation (1.1/1.2/9.2/N4), per-singular-direction transfer (2.2), gradient-decomposition (3.3), capacity sweeps (7.2), covariance-only (7.5) — extract far more bits per GPU-hour and sidestep the seed noise. **Prioritize mechanism probes; gate score-deltas behind N1+N2.**

---

## Triage summary

- **Run-soon, low-confound, high bits/run:** 3.3 (destroy-direction diagnostic), 2.2 (spectral sweep), 7.5 (covariance-only), 9.2 (cross-modality ablation), N4 (functional preservation map).
- **High-value but FIX-FIRST:** 1.1+1.2 (pair them), 3.1 (reframe as open), 8.1 (task sweep + N5).
- **Gate behind prerequisites:** anything comparing cube-double means → N1 (power) + N2 (Goldilocks task).
- **Park as separate programs:** 5.2/5.3 (actions-as-language), and 5.1 (vision tower) pending feasibility + a corrected rationale.
- **Weak as stated:** 7.4 (RG, no operator), 8.2 (hindsight leakage), 9.3 (attention input-dependence), 6.3 (LIDEA mislabel).

*If new ideas arise in later sessions, append them under "New ideas" with the date and a Review line.*
