# Second pass (2026-08-12) — angles the first four lenses missed

## 7.1 Readout re-attachment: REPAIR pi0 (the biggest miss)
Our whole arc says loss = disconnection, not deletion; HUMBOLDT F8 says pi0's image content
sits IN the core (54% of patch energy at L7). If the content is present but unread, then a
SMALL trained reader should resurrect the ability: freeze pi0's trunk, train a rank-32
probe/adapter that reads U^T h (per layer) and feeds the text readout path; test captioning/
VQA recovery. If even partial captioning returns, disconnection is proven CAUSALLY and
"repair kits for fine-tuned models" becomes a product category (undelete a lost faculty
without retraining the model). First test: linear/2-layer reader on frozen pi0 re-shell,
COCO captions, ~2-4 GPU-h.

## 7.2 FT-durable model edits (the watermark generalized to function)
The surgery model (A4) wrote INTO the core; gradient FT cannot follow it there (F1).
So: place deliberate FUNCTIONAL edits (a factual correction, a disclaimer behavior) into
core coordinates via closed-form editing -> downstream fine-tuning by customers cannot
erase them, by the same mechanism that protects the watermark. Test: ROME-style edit
projected into core vs into random subspace; fine-tune on top; measure edit survival.

## 7.3 Reset-button fine-tuning (unlearning by construction)
Dual of 7.2: to make knowledge REMOVABLE, constrain the FT update to the highway only
(it wants to live there anyway, F5). Unlearning = subtract the stored highway coefficients;
provable by construction (the update IS those coefficients). Rentable/deletable
capabilities; audit-friendly. Test: highway-restricted FT, then reset, verify bit-exact
return to base + no residual task skill.

## 7.4 OOD / anomaly detection from energy bands (free instrument)
B1 established per-(model, layer, token-class) NORMAL bands of core/highway energy on
clean corpora. Inputs that push energies outside bands = distribution shift, prompt-
injection-style weirdness, or domain drift — detectable from 32-dim projections, ~zero
cost at inference. First test: ROC of band-deviation score separating wikitext vs
pathological repetition vs code (already recorded in atlas!) — computable TODAY, no GPU.

## 7.5 Data attribution + conflict detection
(a) Which pretraining data BUILT the core? Score documents by gradient-core alignment
    during (public-checkpoint) pretraining replay -> "skeleton data" identification ->
    curriculum design and dataset distillation.
(b) During any FT: per-example gradient-core projection = "this example fights the
    pretrained infrastructure" flag. Data-quality dial: drop/downweight core-attacking
    examples, predict less forgetting at same task gain. Test: rank refcoco examples by
    core-attack score, retrain without top decile, compare ppl retention.

## 7.6 Vital-signs telemetry (production interpretability lite)
Log Uᵀh (32 floats/layer) in production as the model's continuous self-report: faculty
signatures (image vs text vs code have distinct measured profiles), drift over deployment,
per-request "what mode is the model in". Cheap enough to ALWAYS be on — interpretability
as monitoring infrastructure, not offline analysis.

## 7.7 Training-recipe forensics (extends fingerprinting from WHO to HOW)
A4 separated gradient vs surgery vs recipe-class. Extension: do SFT / DPO / RLHF write
different subspace signatures? (Ruscio et al. predict objective-dependent write pathways.)
If yes: classify from weights alone what training a released model underwent. Audit tool;
also tests AGA's objective-dependence claim on our banks. CPU-only on public checkpoints.

## 7.8 Core-aware KV-cache compression
Keys/queries are computed FROM the stream the core lives in; the core is removal-critical
but noise-tolerant (F3). Quantize KV cache with the core components of k at higher
precision, rest aggressive. Test: long-context ppl vs uniform KV quantization at equal
memory.

## 7.9 Registers-in-width (architecture transfer of the discovery)
ViTs fixed artifact tokens by adding explicit register TOKENS (sequence dimension).
Transformers apparently self-organize a protected lane in the WIDTH dimension (the core).
Architecture: reserve explicit width-registers at init — n dedicated dimensions with
norm-gain frozen, excluded from per-coordinate optimizer scaling (or given the subspace
second-moment of 1.2). Prediction: the network adopts them as its core, and quantization/
stability improve because the outlier machinery now has a sanctioned home. Test: small
pretrains with/without width-registers; look for (a) natural core forming IN the reserved
block, (b) fewer wild outlier magnitudes elsewhere.

## 7.10 Loss-spike early warning
Massive-activation coordinates are implicated in training instability. The core energy
statistics are O(1)/step. Hypothesis: core-band anomalies LEAD loss spikes in pretraining.
Test: OLMo/Pythia public checkpoints + published spike logs; retrodict.

## Ranking additions to 05_synthesis:
TIER 1 add: 7.1 (repair pi0 — mission-central + practical), 7.4 (OOD — computable today)
TIER 2 add: 7.2, 7.3, 7.5b, 7.7
TIER 3 add: 7.6, 7.8, 7.9, 7.10, 7.5a
