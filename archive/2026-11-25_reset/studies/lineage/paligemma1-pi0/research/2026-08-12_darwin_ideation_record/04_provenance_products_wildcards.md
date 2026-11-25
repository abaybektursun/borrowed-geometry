# Lens 4 — auditor / product person / trickster: PROVENANCE + WILDCARDS

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

## 4.1 Checkpoint paternity testing (already works — F9)
The A4 profile correlation found an undisclosed shared checkpoint (Octopus-v2 ==
gemma-2b-aps-it, r=1.000) on its FIRST contact with the wild, for pennies of CPU.
Product: a HF-scale scan service — build the profile for every derivative of a base,
cluster, publish the family tree. Uses: license compliance, dedup of storage,
"which checkpoint did this really come from" disputes. First test: scan the full
gemma-2b derivative list (~hundreds), CPU-days, zero GPU. Also pure fun.

## 4.2 Fine-tune-proof watermarking (the vault survives tenants)
An open problem: watermarks in weights die under downstream fine-tuning. The core is the
one subspace where (a) gradient FT provably barely writes (F1: 0.2x motion + external
0.6–0.9x chance energy), and (b) additive perturbation is behaviorally harmless at low
amplitude (F3/B4 measured!). So embed the vendor signature as a low-amplitude pattern
INSIDE core coordinates: delta_W = a bᵀ with a,b in-core, amplitude below B4's harmless band.
Readout: correlate suspect weights with the key. The two properties a watermark needs —
harmlessness and FT-survival — are EXACTLY the two properties HUMBOLDT measured. Defensive
/provenance use. First test: stamp gemma-2b, run one full FT (recipe from the 24), check
recovery statistic + battery unchanged. ~3 GPU-h.

## 4.3 Training-run odometer / order parameter
A1 pipeline on any checkpoint pair gives a drift measurement in a 2-decimal-stable
fingerprint space (F9 sensitivity). Uses: detect silent continued-training of a deployed
model; date a leaked checkpoint between two releases; monitor a pretraining for the
core-crystallization phase change (skeleton-first curriculum's instrument, 1.3).

## 4.4 The intercom (spare-capacity side channel) — WILD
F3: additive core noise is behaviorally inert; F4: the lane is wide (14–21% energy). So the
core has SPARE CAPACITY at inference: superimpose a low-amplitude vector encoding metadata
(task id, agent role, safety tier) at layer 0; train a 32-dim linear probe to read it at
layer 17; the model's computation is (measurably) undisturbed. An internal bus for agent
pipelines that costs zero tokens of context. Silly until it isn't. First test: capacity
curve — bits recoverable vs amplitude vs ppl delta, one afternoon on an L40S.

## 4.5 Basis cards — an ecosystem standard
Every base-model release ships its consensus banks (5MB/type) the way model cards ship
metadata: then 1.1/2.1/2.2/3.3/4.2 become ecosystem-wide tooling instead of lab tricks.
The census (CURIOSITY 4.12) becomes: compute the banks for the top-20 open bases, publish.

## 4.6 Core-relative interpretability gauge — RESEARCH WILD
The core is inherited, stable, coordinate-anchored (F2, F11): the closest thing trained
transformers have to a canonical reference frame. Express features/circuits in
core-relative coordinates to compare ACROSS models of one family (crosscoders currently
re-learn alignment per pair). If the frame works, cross-model feature transport gets a
fixed gauge. Test: express a few known Gemma Scope features of gemma-2b in core coords,
check stability across the 24 FTs.

## 4.7 Inference-time ICL amplifier — WILD
F7: the useful part of a context shift is its core component. At inference, scale the
core-projected component of the residual delta induced by the context (gain g>1 on
Uᵀ(h - h_no_ctx)). Does 4-shot behave like 16-shot? Free lunch if yes. One-afternoon test
piggybacking on the B3 harness.
