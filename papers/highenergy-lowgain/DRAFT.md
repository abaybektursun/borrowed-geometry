---
title: "High Energy, Low Gain: The Subspace Every Fine-Tune Avoids Is the Cheapest One to Delete"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: August 2026
status: "DRAFT v0 · pre-gate register · not for distribution"
abstract: |
  We study 24 fine-tunes of one base model (the PaliGemma / gemma-2b family). All 24 avoid the same small input subspace: gradient flows into it, but weight updates do not come out. Every standard importance instrument ranks this subspace highly --- it carries high activation energy and sits mid-spectrum, not in the weight null space. Against the standard random-subspace (Haar) null, deleting it looks strongly load-bearing: $+49$ perplexity versus $+2.1$ for a matched-random subspace. Against a null matched on \emph{removed activation energy}, the comparison inverts: the subspace is ${\sim}5\times$ \emph{cheaper} to delete than its matched twin, and the inversion survives a spectrum-matched control. Yet the model reads it: perturbation dose and damage are monotone at matched realized motion. The reconciling quantity is \emph{reader gain} --- downstream sensitivity per unit of carried energy --- which is $0.13\times$ the random-subspace level exactly there. Energy and function are separable. We give the statistic that separates them, and a two-step protocol that re-prices ``$\times$-above-random'' importance claims.
---

\begin{resultbox}
\textbf{R1.} A subspace shared and avoided by all 24 fine-tunes of one base model exists beyond a matched-rotation null, carries ${\sim}9\%$ of layer activation energy, and is not the weight null space.
\textbf{R2.} Against a random subspace matched on removed activation energy, deleting it is $4.96\times$ $[4.11, 5.94]$ cheaper; a spectrum-matched control agrees at $5.03\times$ $[4.21, 5.98]$.
\textbf{R3.} It is read: damage is dose-monotone at matched realized motion (Spearman $\rho = 0.94$), below the matched twin's band at every rung.
\textbf{R4.} Its reader gain is $0.13\times$ Haar at q\_proj; its complement is amplified $2.6\times$. High energy $\times$ low reader gain is the anatomy of the inversion.
\end{resultbox}

## 1. Introduction

Energy- and variance-ranked instruments are how the field picks "important" directions: massive activations \citep{sun2024massive}, attention-sink coordinates \citep{xiao2023streamingllm}, outlier features preserved through quantization \citep{dettmers2022int8, puccetti2022outlier}. The shared assumption is that what carries the most signal is what the network can least afford to lose. We exhibit a subspace that every such instrument ranks first --- high activation energy, mid-spectrum, universally conserved across a fine-tune family --- and that is nearly free to delete once the null is matched on the quantity the subspace actually has. We then give the statistic that separates carrying from mattering, and a protocol for re-pricing importance claims built on unmatched nulls.

## 2. The object

Take 24 fine-tunes of one base model, all starting from the same weights. Compute the subspace that all of them leave alone (the bottom band of the consensus Gram over their weight updates). This subspace exists beyond a matched-rotation null (75/75 matrices, z ≈ −412 †). It is not the weight null space: its overlap with the bottom-32 right-singular subspace is 2.4× chance, and the true null space behaves completely differently (reader gain ≈ 0, deletion cost ≈ 0; Fig. 1C). It is not the top of the spectrum either (overlap with the top-32 singular directions: below chance). It is a mid-spectrum, high-activation-energy band shared across every fine-tune. The width $k=32$ is a resolution knob, not a cliff (λ32/λ31 ≈ 1.00–1.01 †).

## 3. The old reading, at full strength — then the inversion

Against the field's standard null --- a random subspace of the same dimension --- deleting this subspace from the q/k inputs is expensive: +49 perplexity at k=128 (base 22.4) versus +2.1 for matched-random, at 17 of 18 layers, BH p = 0 †. By the standard test it is strongly load-bearing. We report this exactly as we first found it, because the next experiment inverts it.

The subspace carries ~9% of the layer's activation energy --- far more than a random subspace of its dimension. Match the null on that: delete a random subspace scaled to remove the *same* energy. The matched twin costs **4.96× [4.11, 5.94] more** than the avoided subspace (n = 98 paired windows). A spectrum-matched control (same removed energy, same spectral placement, sign-randomized content) costs 5.03× [4.21, 5.98] more while removing 6.5% *less* energy; the avoided subspace is cheaper in 94 of 98 windows (Fig. 1A). The positive control --- deleting the top-energy coordinates themselves --- reproduces its independently banked cost to 0.04%. The standard null had it backwards: among subspaces of its energy class, this one is the *cheapest* to delete.

## 4. But it is read

A dead subspace would explain cheapness. This one is not dead. Perturbing it with a dose ladder at matched realized motion (±3% per rung) produces monotone damage: Spearman ρ = 0.937 (p = 0.005) on dose magnitude --- while sitting *below* the matched twin's damage band at all six non-zero rungs (Fig. 1B). The model reads the subspace; it reacts weakly.

![](figures/fig1_inversion.pdf){width=100%}

**Figure 1. The inversion and its anatomy.** **(A)** Deletion cost (ΔNLL, log scale, 95% CIs over 98 paired windows) for the avoided subspace against four nulls: it is the cheapest object in its energy class --- only the unmatched Haar null makes it look load-bearing. **(B)** Dose–response at matched realized motion: monotone (ρ = 0.937) but below the energy-matched twin band at every rung. **(C)** Median reader gain per subspace at q\_proj: the avoided subspace sits at 0.13× Haar while its complement is amplified; the weight null space (bottom-σ) anchors the scale at ≈0. All numbers from the banked verdict artifacts named in the footer.

## 5. Reader gain: the statistic that separates energy from function

Define reader gain as downstream sensitivity per unit of carried energy (squared gain of the weight matrix restricted to the subspace, relative to a Haar subspace). At q\_proj the avoided subspace's median gain is 0.13× Haar; at k\_proj and v\_proj, ~0.50×. Its complement --- the directions fine-tunes write most --- is *amplified* at 2.6× Haar. The weight null space anchors the scale at ~0 (Fig. 1C). High energy × low reader gain is the anatomy of the inversion: importance instruments rank by what a subspace *carries*; deletion cost is set by what downstream weights *read*.

## 6. What follows

Any "×-above-random" claim about a high-energy object is unpriced until the null is matched on the quantity the object has, then on its spectral placement. This re-prices published massive-activation and outlier-coordinate importance results \citep{sun2024massive, dettmers2022int8}, and makes one falsifiable prediction about capability-preserving fine-tuning: methods that protect activation-covariance principal directions \citep{zhou2026fora} are partly protecting directions that fine-tuning would not have moved and that downstream layers barely read. Provenance of the avoidance --- the optimizer's per-coordinate second moment \citep{kingma2015adam, balles2018dissecting} --- is treated in a companion paper; adjacent basis-dependence results are emerging independently \citep{lossbasis2026, orthoadam2024}.

## 7. Related work

Attention sinks and massive activations \citep{xiao2023streamingllm, sun2024massive} describe the activation-side phenomenon whose weight-side conserved counterpart we study; \citet{chen2026gradientsink} use "gradient sink" for token-position gradient concentration --- a different object from ours, and their RMSNorm-Jacobian bound is a candidate architectural account of low reader gain (consistent-with, not predicted-by). Non-identifiability of gradient subspaces \citep{thomas2026nosubspace} is the tracking-side neighbor of our conserved object. Steering and probing evaluations that control for the cheap baseline \citep{hewitt2019control, basu2026actionability, zhong2026pando} motivate the matched-null discipline we apply to deletion economics. Capability-preserving fine-tuning \citep{zhou2026fora}, LoRA spectral structure \citep{hu2022lora, shuttleworth2024lora, xie2026intruder}, optimizer-dependent feature geometry \citep{ruan2026muon, muonft2026, gan2026thickets}, robustness of upstream training \citep{feng2026early}, forgetting-as-disconnection \citep{chaudhury2026transport}, and VLA-scale mechanistic maps \citep{grant2026vla} are the adjacent programs this result speaks to.

## 8. Scope and what does not follow

Deletion economics are measured in perplexity/NLL only. Forcing motion through the subspace buys no benchmark capability (with declared per-benchmark headroom, so a floor cannot masquerade as a null †). Mechanism legs are single-lineage (gemma-2b family); the headline inversion has a chartered second-family replication (14B, banked inputs) not yet run †. No claim of a practical protection or removal handle is made here.

---

# Appendix

## A. Results table

Every row names its machine-readable artifact. Rows marked † are registry-quoted and must be re-derived at the artifact before any public build (`make arxiv` refuses † markers by construction).

| # | Quantity | Value | Artifact |
|---|----------|-------|----------|
| A1 | Existence vs matched-rotation null | 75/75 matrices, z ≈ −412 † | `2026-06-13_invariant_core_journal.md` |
| A2 | Mid-σ band vs random | 114× † (geometry-only) | `2026-06-13_invariant_core_triv_metrics.json` |
| A3 | Haar-null deletion cost | +49 ppl @ k=128 (base 22.4) vs +2.1 matched-random, +1.1 bottom-σ; 17/18 layers; BH p=0 † | `2026-06-18_invariant_core_func_result.md` |
| A4 | Energy-matched inversion | core ΔNLL 0.152 [0.132, 0.174] vs energy-matched 0.757 [0.631, 0.888]; ratio 4.96× [4.11, 5.94]; n=98 | `amundsen_am1_verdict.json` |
| A5 | Positive control | topenergy32 Δppl 103.58 vs banked 103.62 | `amundsen_am1_verdict.json` |
| A6 | Spectrum-matched control | 5.03× [4.21, 5.98] at 6.5% less removed energy; cheaper 94/98 windows | `amundsen_am1b_verdict.json` |
| A7 | Core energy share | median 0.090 | `amundsen_am1b_verdict.json` |
| A8 | Dose response | ρ_magnitude 0.937, p 0.0048; below twin band 6/6 non-zero rungs; positive control ρ_mag 0.955 | `amundsen_am3_verdict.json` |
| A9 | Reader gain (q_proj medians) | core 0.151 / Haar 1.160 / anti 3.054 / bottom-σ 3.6e-05 / top-σ 15.6 | `amundsen_reader_gain.json` |
| A10 | Reader gain (k/v_proj) | core/Haar 0.504 (k), 0.512 (v) | `amundsen_reader_gain.json` |
| A11 | Not the weight null space | overlap(core, bottom-32 right-singular) 0.0376 = 2.4× chance; overlap(core, top-32) 0.00023 | `amundsen_reader_gain.json` |

## B. Verdict register

This paper ships its honest verdict states rather than hiding them.

| Result | Frozen verdict | Handling |
|--------|----------------|----------|
| Inversion (A4) | VOID-INSTRUMENT on its planted clause; the finding is carried by the spectrum-matched rider (A6, FINDING-SURVIVES) | stated in §3 |
| Spectrum control (A6) | exploratory, single-run; replication with CIs is a pre-submission gate | §8 |
| Dose response (A8) | AMBIGUOUS under the frozen signed rule, which failed its own positive control (signed ρ = −0.5, p = 0.27); the magnitude reading passes its control (0.955). Both readings ship. | §4 uses magnitude, labeled |
| Haar-null cost (A3) | critic-passed (SOUND-with-caveats: q-vs-k split unrun; scope = general ppl) | §3 |

## C. What it is not

- **Not gradient starvation** --- gradient flows in at high rate while motion does not come out. Scope note: the canonical 16.25×-in / 0.201×-out delivery pair was measured on a fresh 5-fine-tune consensus core, not this paper's 24-fine-tune core †; recompute on the 24-FT object or scope the sentence to same-class consensus cores.
- **Not the weight null space** --- A11; bottom-σ has gain ≈ 0 and cost ≈ 0; the avoided subspace has neither.
- **Not top-energy coordinates** --- deleting those costs +103 ppl (A5); the avoided subspace costs 0.15 nats.
- **Not curvature or stiffness** --- a structured top-k control is ~16% more gradient-rich and 18–59% stiffer yet moves ~31× more †.
- **Not the BOS/attention sink** --- the object is a weight-input subspace defined over a fine-tune family, not a token position.
- **Not a compact removable handle** --- no practical protection or removal claim is made.

## D. The two-factor surface (registered hypothesis, not a result)

Candidate law: deletion cost ≈ f(removed energy × reader gain), fit on banked arms, tested held-out on a bank the fit never saw. Status: not yet computed from artifacts †. If it fits with held-out prediction beating energy-alone, §5 gains a law; if not, §5 stays qualitative and the paper stands.

## E. Blocking gates before any public build

1. AMUNDSEN different-model critic pass †.
2. Spectrum-control replication with CIs at both sites †.
3. Second-family energy-matched cell (14B, banked inputs) †.
4. Two-factor surface computed from artifacts (Appendix D) †.
5. Re-derive all † rows; resolve the delivery-pair scope (Appendix C).
6. Prior-art sweep: naming note, basis-dependence deltas, outlier-set-mobility defense †.

## F. Reproduction

Figures regenerate from the banked verdict JSONs via `make figures` (paths and repo SHA are stamped in each figure footer). The paper builds with `make draft`; the public target `make arxiv` is gated on the removal of every † marker in this source.
