---
title: "High Energy, Low Gain: The Subspace Every Fine-Tune Avoids Is the Cheapest One to Delete"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: August 2026
status: "DRAFT v1 · post-GUTENBERG · not for distribution"
abstract: |
  We study 24 fine-tunes of one base model (PaliGemma / gemma-2b). All 24 avoid the same small input subspace of every decoder matrix: gradient flows into it, but weight updates do not come out. Every standard importance instrument ranks this subspace highly --- it carries $24\%$ of the layer's activation energy at width 32, sits mid-spectrum, and is not the weight null space. Against the standard random-subspace (Haar) null, deleting it looks strongly load-bearing: $23\times$ the Haar cost at width 32, and $+49$ perplexity against $+2.1$ at width 128. Against a null matched on \emph{removed activation energy}, the comparison inverts on the same object, in the same run: the avoided subspace is $2.90\times$ $[2.74, 3.08]$ \emph{cheaper} to delete than its energy-matched twin, cheaper in $98$ of $98$ paired windows, and a spectrum-matched control agrees. The inversion replicates on a second family (Qwen2.5-14B, $4.96\times$), on an arm whose own frozen verdict is VOID-INSTRUMENT for a separate planted clause and whose finding is carried by its spectrum-matched control. Yet the model reads the subspace: perturbation dose and damage are monotone at matched realized motion. The reconciling quantity is \emph{reader gain} --- downstream sensitivity per unit of carried energy --- which is $0.13\times$ the random-subspace level at gemma-2b and $0.26\times$ at 14B, while the most-written directions are amplified. Per coordinate, on the same substrate, gain and carried energy are \emph{negatively} rank-correlated ($\rho = -0.40$). Energy and function are separable. We give the statistic that separates them, and a two-step protocol that re-prices ``$\times$-above-random'' importance claims.
---

\begin{resultbox}
\textbf{R1.} A subspace shared and avoided by all 24 fine-tunes of one base model exists far beyond a matched-rotation null (79/79 matrices below null at every width tested), carries ${\sim}24\%$ of layer activation energy at width 32, and is neither the weight null space nor the top of the spectrum.
\textbf{R2.} On that same object, against a random subspace matched on removed activation energy, deleting it is $2.90\times$ $[2.74, 3.08]$ \emph{cheaper} --- in $98/98$ paired windows --- while against an unmatched Haar null it looks $23\times$ \emph{more} load-bearing. Both readings come from one run of one instrument.
\textbf{R3.} The inversion is not substrate-specific: it reproduces at $4.96\times$ on a Qwen2.5-14B census core --- an arm carrying a VOID-INSTRUMENT verdict on a separate planted clause, its finding carried by the spectrum-matched control --- and it is not instrument-specific: $2.03\times$ under a second ablation site.
\textbf{R4.} It is read: damage is dose-monotone at matched realized motion (Spearman $\rho = 0.94$), yet below the matched twin's damage band at every rung.
\textbf{R5.} Its reader gain is $0.13\times$ Haar (gemma-2b) and $0.26\times$ (14B) at q\_proj, near parity off the read path, while the most-written directions are amplified $2.5$--$2.6\times$. Per coordinate, gain falls as carried energy rises ($\rho = -0.40$). High energy $\times$ low reader gain is the anatomy of the inversion.
\end{resultbox}

## 1. Introduction

Energy- and variance-ranked instruments are how the field picks "important" directions: massive activations \citep{sun2024massive}, attention-sink coordinates \citep{xiao2023streamingllm}, outlier features preserved through quantization \citep{dettmers2022int8, puccetti2022outlier}. The shared assumption is that what carries the most signal is what the network can least afford to lose. We exhibit a subspace that every such instrument ranks first --- high activation energy, mid-spectrum, universally conserved across a fine-tune family --- and that is *cheaper* to delete than a random subspace carrying the same energy. We then give the statistic that separates carrying from mattering, and a protocol for re-pricing importance claims built on unmatched nulls.

Two disciplines make the claim survive. First, **the null must be matched on the quantity the object has**: an object holding 24% of a layer's activation energy compared against a Haar subspace holding 1.5% is not being tested, it is being flattered. Second, **the comparison must live on one object**: importance claims assembled across substrates and across constructions can produce a chain in which no single link is false and the conjunction is still not about anything. §2--§3 report the whole chain --- existence, the Haar reading, the inversion, the spectrum-matched control --- from one object measured in one run, and Appendix E states exactly which object every number in this paper belongs to.

## 2. The object

Take 24 fine-tunes of one base model (`google/paligemma-3b-pt-224`), all starting from the same weights. For each decoder matrix, form the consensus Gram of their weight updates, $G = \sum_i \Delta W_i^{\!\top} \Delta W_i / \lVert \Delta W_i \rVert_F^2$, and take its bottom eigenspace: the input directions every fine-tune leaves alone. Against a matched-rotation null this band is not a selection artifact: **79 of 79 decoder matrices** fall below the null at widths 8, 32 and 128, and the effect *grows* with width. We lead with the effect size rather than the $z$: the $z$ values are enormous ($-386$, $-535$, $-759$ on average) largely because a rotation null has very little variance in this statistic, so a 500-sigma deviation is a fact about the null's tightness as much as about the band. The effect size is that the real bottom-$k$ eigenvalue mass sits at a median $0.19$, $0.33$ and $0.45$ of the null's at widths 8, 32 and 128 (range $7\times 10^{-6}$ to $0.64$; the extreme low values are layer 0, whose band holds almost no activation energy). The gate is also not one that cannot fail: a consensus band is only well posed when the family is large enough that the Gram has no forced kernel, which requires at least $d/\mathrm{rank}(\Delta W)$ fine-tunes --- 8 for the multi-query $k$\_proj matrices at $d = 2048$, and 1 for the square ones. With 24 fine-tunes every matrix type clears that bar, which is not true of the smaller consensus cores used elsewhere in this program (Appendix C).

It is not the weight null space: its overlap with the bottom-32 right-singular subspace of the same matrix is $0.038$, only $2.4\times$ chance, and the true null space behaves completely differently (reader gain $4\times10^{-5}$, deletion cost $-0.0004$ nats --- indistinguishable from zero; Fig. 1A, 1C). It is not the top of the spectrum either: overlap with the top-32 singular directions is $0.0002$, below chance. It is mildly low-$\sigma$ but not degenerate ($\bar\sigma$-ratio $0.65$/$0.82$/$0.91$ at widths 8/32/128), and it carries **24% of the layer's activation energy at width 32 --- $16\times$ a Haar subspace's share** of the same dimension. The band is $q$/$k$-shared: at a given layer the $q$-defined and $k$-defined bands overlap at $114\times$ chance, while the same band across different layers overlaps at chance. The width $k=32$ is a resolution knob rather than a cliff (Appendix A, A2b †).

## 3. The old reading at full strength, then the inversion

**The old reading.** Against the field's standard null --- a random subspace of the same dimension --- deleting this band from the attention inputs is expensive. At width 128 it costs $+49.1$ perplexity against $+2.1$ for matched-random and $+1.1$ for the base's lowest-$\sigma$ directions (base $22.43$; ratios $23.8\times$ and $44.4\times$; paired 95% CI over 120 windows excludes zero for both; BH-adjusted $p = 0$ at every width). At width 32, in the run that produces everything else in this section, it costs $23.1\times$ the Haar band's cost. By the standard test this subspace is strongly load-bearing. We report it exactly as we first found it, because the next experiment inverts it.

**The inversion.** The band carries $24\%$ of the layer's activation energy, so match the null on that. The matched twin is built to remove the same energy *at the same width and by the same operation*: a random 32-dimensional subspace drawn inside the span of the activation Gram's top-$m$ eigenvectors, with $m$ chosen per layer so that a Haar 32-frame of that span removes the band's energy fraction in expectation, then resampled until the realized fraction is within tolerance. Both arms are therefore rank-32 orthogonal projections of the same input tensor --- neither is a widened subspace nor an amplitude-scaled over-subtraction, so dimension and operation type are held fixed and only the directions differ. The match is verified by measurement in both directions (realized share $0.2425$/$0.2419$/$0.2450$ across three draws against the band's $0.2414$; worst per-layer mismatch $1.8\%$). The energy-matched twin then costs $0.4418$ $[0.4285, 0.4564]$ nats against the band's $0.1522$ $[0.1455, 0.1594]$ --- **the twin costs $2.90\times$ $[2.74, 3.08]$ more, with disjoint confidence intervals, and the band is cheaper in $98$ of $98$ paired windows.** A spectrum-matched control --- the band's own footprint in the activation Gram's eigenbasis with every entry's sign randomized, preserving the per-eigendirection energy profile while destroying the directions --- costs $2.44\times$ $[2.31, 2.59]$ more *while removing about 15% less energy*. The positive control (deleting the top-energy coordinates themselves) costs $+10838$ perplexity, four orders of magnitude above the Haar band, so the instrument can express a large effect where one exists.

So the standard null had it backwards. Among subspaces of its energy class, this one is the *cheapest* to delete --- and the unmatched-null reading and the matched-null reading come from the same object, the same corpus, and the same run.

**It is not one substrate and not one instrument.** On a second family --- a Qwen2.5-14B census core, a *distinct* object by direct measurement (Appendix E) --- the same protocol gives $4.96\times$ $[4.11, 5.94]$ with a spectrum-matched control at $5.03\times$ $[4.21, 5.98]$, cheaper in 94 of 98 windows. Ratios are compared across families; values never are. Under a second ablation site (projecting the shared input out of both $q$ and $k$, the instrument the width-128 Haar reading used) the inversion holds at $2.03\times$ $[1.96, 2.10]$, again $98/98$.

## 4. But it is read

A dead subspace would explain cheapness. This one is not dead. Perturbing it with a dose ladder at matched realized motion produces monotone damage: Spearman $\rho = 0.937$ ($p = 0.005$) on dose magnitude, while sitting *below* the energy-matched twin's damage band at all six non-zero rungs (Fig. 1B). The model reads the subspace; it reacts weakly. This arm was run on the gemma-2b census core, a distinct object from §2--§3's band (Appendix E), and its frozen signed decision rule failed its own positive control --- both readings ship (Appendix B). Two limits of the surviving reading, stated rather than left for a reader to find: the magnitude rule asks only whether a larger perturbation does more damage, which any subspace that is not the null space would pass, so it separates *read* from *dead* and nothing finer; and switching to it after seeing the signed rule's control fail is a real degree of freedom, which is why §4 claims only that the band is read.

## 5. Reader gain: the statistic that separates energy from function

Define **reader gain** as downstream sensitivity per unit of carried energy: the squared Frobenius gain of the reading matrix restricted to the subspace, $\lVert W U \rVert_F^2 / k$, relative to a Haar subspace of the same width at the same site.

At $q$\_proj the avoided band's median gain is $0.13\times$ Haar on gemma-2b and $0.26\times$ on Qwen2.5-14B. At $k$\_proj and $v$\_proj --- which read the same tensor but do not define the band --- it is $0.50\times$/$0.51\times$ (gemma-2b) and $0.42\times$/$0.25\times$ (14B). At `gate_proj`, which reads a *different* tensor and is off the path, it rises toward parity ($0.87\times$, $0.74\times$). The complement --- the directions fine-tunes write most --- is *amplified*: $2.6\times$ Haar on gemma-2b, $2.5\times$ at 14B. The complement stays amplified off-path too ($1.5\times$ at `gate_proj`, Fig. 1D), which the selection story does not predict and we do not explain; the band's own attenuation is what returns toward parity off-path. The weight null space anchors the scale at $\approx 0$ (Fig. 1C). The definitional site is partly selection --- the band is defined from $q$\_proj's accumulated motion --- so the load-bearing evidence is the non-definitional half: attenuation at $k$/$v$\_proj, parity off-path, on two families.

The same mechanism appears **without any subspace at all**. Per residual coordinate on gemma-2b, reader gain and carried activation energy are *negatively* rank-correlated (median Spearman $\rho = -0.40$ across 18 layers; $-0.29$ after partialling out the normalization gain). Coordinates that carry more energy are read less. High energy $\times$ low reader gain is the anatomy of the inversion: importance instruments rank by what a subspace *carries*; deletion cost is set by what downstream weights *read*.

A candidate architectural account does *not* survive its own test. \citet{chen2026gradientsink} bound the RMSNorm Jacobian by $\lVert \gamma \rVert_\infty / \mathrm{rms}(x)$, which suggests the normalization gain should organize per-coordinate reader gain. Operationalized per coordinate on this substrate it fails: median $\rho(\text{gain}, (1+\gamma)^2) = -0.46$ with the sign unstable across layers ($+0.78$ to $-0.85$). Their theorem is an operator-norm bound and is not refuted by this; the per-coordinate extension of it is. We report the failure because it was our own proposed mechanism.

## 6. What follows

Any "$\times$-above-random" claim about a high-energy object is unpriced until the null is matched on the quantity the object has, then on its spectral placement. **The protocol is two steps and cheap**: (i) measure the removed quantity for both arms and report both realized values, not the construction's intent; (ii) report the ratio against the matched null beside the ratio against the unmatched one, since our own object moves from $23\times$ load-bearing to $2.9\times$ cheap between them. What this does *not* say is that high-energy objects are generally cheap to delete: our own positive control refutes that, since deleting the top-energy coordinates themselves --- the objects the massive-activation and outlier-coordinate literature studies \citep{sun2024massive, dettmers2022int8} --- costs four orders of magnitude more than the Haar band. The claim is narrower and about method: an unmatched null cannot distinguish those two cases, so a $\times$-above-random number does not by itself locate a result on that spectrum. We re-price no published result here; we give the control that would, and we make one falsifiable prediction about capability-preserving fine-tuning: methods that protect activation-covariance principal directions \citep{zhou2026fora} are partly protecting directions that fine-tuning would not have moved and that downstream layers barely read.

The provenance of the avoidance --- the optimizer's per-coordinate second moment \citep{kingma2015adam, balles2018dissecting} --- is treated in a companion paper; adjacent basis-dependence results are emerging independently \citep{lossbasis2026, orthoadam2024}.

## 7. Related work

Attention sinks and massive activations \citep{xiao2023streamingllm, sun2024massive} describe the activation-side phenomenon whose weight-side conserved counterpart we study; recent work attributes the sink to structural causes --- variance discrepancy, super neurons, dimension disparity \citep{li2026structural} --- and surveys the area \citep{su2026sinksurvey, sun2026anatomy}. \citet{chen2026gradientsink} use "gradient sink" for token-position gradient concentration in the backward pass: a different object from ours, which is a weight-input subspace defined over a fine-tune family with no reference to token position. The two nonetheless land on largely the same residual coordinates (Appendix C), which we measure rather than assert. Non-identifiability of gradient subspaces \citep{thomas2026nosubspace} is the tracking-side neighbor of our conserved object, and motivates the reproducibility ceiling we report in Appendix E. Steering and probing evaluations that control for the cheap baseline \citep{hewitt2019control, basu2026actionability, zhong2026pando} motivate the matched-null discipline we apply to deletion economics. Capability-preserving fine-tuning \citep{zhou2026fora}, LoRA spectral structure \citep{hu2022lora, shuttleworth2024lora, xie2026intruder}, optimizer-dependent feature geometry \citep{ruan2026muon, muonft2026, gan2026thickets}, robustness of upstream training \citep{feng2026early}, forgetting-as-disconnection \citep{chaudhury2026transport}, and VLA-scale mechanistic maps \citep{grant2026vla} are the adjacent programs this result speaks to. We are not aware of prior work pricing deletion cost against an energy-matched null, or reporting a per-carried-energy sensitivity statistic; a four-phrasing prior-art sweep found none.

## 8. Scope and what does not follow

Deletion economics are measured in perplexity and NLL only. Forcing motion through the subspace produced no measured benchmark gain, but the instrument available to us cannot settle the question either way: blank-image MMLU sits $1.08\sigma$ above chance on the untouched base, so it has no headroom in which a gain could have appeared. The honest statement is that this benchmark cannot speak to the question, not that the answer is no.

**This paper is about more than one object, and says which.** The §2--§3 chain is one object: the 24-fine-tune invariant core on PaliGemma/gemma-2b. The §4 dose ladder and the gemma-2b half of §5 are measured on a *census* core of the same base model, which direct measurement shows is a distinct object (median subspace overlap $0.059$ against a rotation-null floor of $0.008$: far above chance, far below identity). The §3 replication and the 14B half of §5 are a Qwen2.5-14B census core. Appendix E is the full map, and no number crosses a substrate boundary except as a ratio.

No claim of a practical protection or removal handle is made here. The avoided band does not carry transferable probe content (Appendix C), and we do not show that protecting it helps anything.

---

# Appendix

## A. Results table

Every row names the machine-readable artifact it was recomputed from at write time, and the object it belongs to (Appendix E). Full paths, S3 run prefixes and content hashes for every artifact named here are in `ARTIFACTS.md`, regenerated by `make_manifest.py`. Rows marked † are not yet resolved and block the public build (`make arxiv` refuses † markers by construction).

| # | Quantity | Value | Artifact |
|:-----|:----------------|:-------------------------------------|:-----------------------------|
| A1 · O1 | Existence vs matched-rotation null | 79/79 matrices below null at k=8/32/128; mean z −385.6 / −535.1 / −758.9; all BEYOND_NULL_below | `invariant_core_full2_partial.json` |
| A2a · O1 | Mid-σ, not degenerate | $\bar\sigma$-ratio 0.651 / 0.824 / 0.911 (k=8/32/128); top-σ overlap below random 27/36 at k=32 | `invariant_core_triv_metrics.json` |
| A2b · O1 | Width is a knob, not a cliff | λ32/λ31 and λ33/λ32 per layer † | pending --- see §F |
| A2c · O1 | q/k-shared band | same-layer q-vs-k overlap 114× chance at k=8; cross-layer q-vs-q at chance | `invariant_core_triv_metrics.json` |
| A3 · O1 | Haar-null deletion cost, width 128, q+k site | +49.138 ppl vs +2.063 matched-random, +1.106 bottom-σ (base 22.4258); 23.82× / 44.43×; CI(unt−rand) [+43.95, +50.50]; BH p=0; positive control top-σ +3651 | `invariant_core_func.json` |
| A4 · O1 | **Energy-matched inversion, width 32, q site** | core ΔNLL 0.15221 [0.14550, 0.15942] vs energy-matched 0.44175 [0.42851, 0.45641]; **E/C 2.902 [2.738, 3.084]**; cheaper 98/98 windows; n=98 paired | `gutenberg_gb1_verdict.json` |
| A4b · O1 | Haar reading, same run | haar32 ΔNLL 0.00658 [0.00571, 0.00746] → core/haar 23.1× | same |
| A4c · O1 | Second ablation site (q+k) | core 1.16830, energy-matched 2.36573 → E/C 2.025 [1.962, 2.095]; 98/98 | same |
| A5 · O1 | Positive + negative controls, same run | topenergy32 Δppl +10837.7 (52694× the max Haar draw); bottom-σ ΔNLL −0.00037 [−0.00078, +0.00002]; top-σ 4.09743 | same |
| A6 · O1 | Spectrum-matched control | specmatched32 0.37080 [0.35720, 0.38485] → S/C 2.436 [2.307, 2.589] at ~15% less removed energy | same |
| A7 · O1 | Core energy share, width 32 | 0.2414 vs Haar 0.01506 → 16.0×; energy match verified, worst layer 1.84%, 1/18 layers below the k/d floor | `gutenberg_gb1_arm_shares.json`, `gutenberg_gb1_act_gate.json` |
| A8 · O1 | Anchor gate | base ppl 22.0297 (frozen band [18,28]; the sdpa mis-masking failure mode reads ≈36.8) | `gutenberg_gb1_verdict.json` (`.gates`) |
| A9 · O3 | Inversion, second family | core 0.15247 vs energy-matched 0.75698 → 4.96× [4.11, 5.94]; spectrum-matched 5.03× [4.21, 5.98] at 6.5% less energy; cheaper 94/98; base ppl 6.187 | `amundsen_am1_verdict.json`, `amundsen_am1b_verdict.json` |
| A9b · O3 | Second-family replication with CIs at both sites | † | pending --- see §F |
| A10 · O2 | Dose response | ρ_magnitude 0.937, p 0.0048; below twin band 6/6 non-zero rungs; positive control ρ_mag 0.955 | `amundsen_am3_verdict.json` |
| A11 · O2 | Reader gain, gemma-2b | q_proj core/Haar 0.131; k 0.504; v 0.512; gate_proj (off-path) 0.870; anti/Haar 2.63; bottom-σ 3.6e-05; top-σ 15.6 | `amundsen_reader_gain.json` |
| A12 · O3 | Reader gain, second family | q_proj core/Haar 0.255; k 0.421; v 0.247; gate_proj 0.741; anti/Haar 2.55; bottom-σ 2e-05; top-σ 27.05. Instrument reproduces every deterministic gemma-2b row to rel ≤ 1e-3 (153 checks) | `gutenberg_gb2_reader_gain.json` |
| A13 · O2 | Not the weight null space | overlap(core, bottom-32 right-singular) 0.0376 = 2.4× chance; overlap(core, top-32) 0.00023 $\ll$ chance | `amundsen_reader_gain.json` |
| A14 · O2 | Gain vs energy, per coordinate | median ρ(gain, energy) −0.396; −0.294 partialling out (1+γ)²; median ρ(gain, (1+γ)²) −0.459, sign unstable across layers | `gutenberg_gb5_rmsnorm.json` |
| A15 · O1 vs O2 | Object identity | median subspace Jaccard 0.0586 (per-layer 0.029–0.145) vs rotation-null p95 0.0080; 18/18 layers above the null; verdict DISTINCT | `gutenberg_gba_overlap.json` |
| A16 · O1 | Same-object reproducibility ceiling | disjoint 12-fine-tune halves of the same family, same statistic † | pending --- see §F |
| A17 · O2 | Benchmark headroom | blank-image MMLU base 27.19% vs chance 25%, n=456 → 1.08σ, declared uninformative | `amundsen_am7_verdict.json` (`.headroom`) |
| A18 · O3 | Two-factor surface | † | pending --- see §F |

## B. Verdict register

This paper ships its honest verdict states rather than hiding them.

| Result | Frozen verdict | Handling |
|--------|----------------|----------|
| Inversion, primary object (A4) | INVERSION-HOLDS under the pre-registered rule (energy-matched cost exceeds the band's with disjoint 95% CIs) | §3 headline |
| Inversion, second family (A9) | VOID-INSTRUMENT on its planted clause; the finding is carried by the spectrum-matched rider (FINDING-SURVIVES). The VOID token travels with every use of this row | §3, A9 |
| Second-family replication (A9b) | exploratory, single-run until the hardening cell lands | §8, A9b |
| Dose response (A10) | AMBIGUOUS under the frozen signed rule, which failed its own positive control (signed ρ = −0.5, p = 0.27); the magnitude reading passes its control (0.955). Both readings ship | §4 uses magnitude, labeled |
| Haar-null cost (A3) | critic-passed, SOUND-with-caveats: the q-vs-k split was unrun at the time; scope is general perplexity | §3 |
| Reader gain (A11, A12) | exploratory; the definitional site is partly selection, so the claim rests on the non-definitional sites | §5 states this |
| Per-coordinate gain–energy (A14) | exploratory rider; consistent-with, not a law | §5 |
| Object identity (A15) | DISTINCT, pending the reproducibility ceiling (A16) that prices estimator noise | §8, Appendix E |

## C. What it is not

- **Not gradient starvation** --- gradient flows in at high rate while motion does not come out: median gradient share $16.25\times$ matched-random ($p_5$--$p_{95}$ $0.0008$--$25.56$, $n = 432$ cells) against displacement $0.201\times$ ($0.080$--$0.280$, $n = 72$) at $q$\_proj. Scope, stated rather than smoothed: this pair was measured on a **5-fine-tune consensus core drawn from this paper's own 24-fine-tune family** (cococap, okvqa, refcoco-seg, textvqa, vqav2), not on the 24-fine-tune core itself, and the $k$\_proj half of the same split is a rank-kernel artifact of multi-query attention (gradient ratio $0.906$, at random) and carries nothing. The pooled $q{+}k$ figure once quoted for this pair was retired as a mixture of the two.
- **Not the weight null space** --- A13; the base's lowest-$\sigma$ directions have gain $\approx 0$ and deletion cost $-0.0004$ nats; the avoided band has neither property.
- **Not top-energy coordinates** --- deleting those costs $+10838$ perplexity (A5); the band costs $0.15$ nats.
- **Not curvature or stiffness** --- a structured top-$k$ control is more gradient-rich and stiffer yet moves far more; on the same 5-fine-tune core the gradient/displacement dissociation survives it.
- **Not the BOS/attention-sink phenomenon, but not unrelated to it either.** The object is a weight-input subspace defined over a fine-tune family, with no reference to token position, and position 0 carries only $0.13\%$ of total activation energy. But the band's top-32 leverage coordinates and the top-32 position-0 energy coordinates share a median of **15 of 32 coordinates against a chance level of $0.5$ --- about $30\times$ chance** (per layer 3 to 20, rising with depth). Shared coordinates, not shared position-energy. We report this because the reverse claim would have been convenient.
- **On multi-query $k$\_proj, twice, for two different reasons.** Appendix C dismisses the $k$\_proj half of the *gradient/displacement* split because that statistic selects a bottom-$k$ eigenspace, and on a 5-fine-tune family a multi-query $k$\_proj Gram has a forced kernel, so the selection is arbitrary and the gate cannot fail. §5 uses $k$\_proj as a *reader-gain* site, which involves no bottom-$k$ selection at all: it multiplies an already-fixed bank by a weight matrix. The same architectural fact disqualifies the first use and leaves the second intact, and we flag the apparent double standard rather than let a reader find it.
- **Not a transferable feature subspace** --- a frozen token probe read through the band reaches $R^2 = 0.089$ against $0.201$ through the most-written directions and $0.080$ through Haar (ceiling $0.402$): it loses to the structured control on every stratum.
- **Not a compact removable handle** --- no practical protection or removal claim is made.

## D. The two-factor surface (registered hypothesis, not a result)

Candidate law: deletion cost $\approx f(\text{removed energy} \times \text{reader gain})$, fit on banked arms and tested on held-out banks the fit never saw, against an energy-alone baseline with the same parameter count. The held-out set (`anti32`, `topenergy128`) and the decision rule were frozen before any fit. Status: † --- blocked on A9b, which supplies the realized energies for every costed arm on one substrate. If the held-out error beats energy-alone with a bootstrap interval clear of parity, §5 gains a law; if not, §5 stays qualitative and the paper stands unchanged.

## E. Objects, substrates, and what is comparable

| Tag | Object | Base model | Construction | Base ppl | Used in |
|---|---|---|---|---|---|
| **O1** | 24-fine-tune **invariant core** (the primary object) | PaliGemma-3b-pt-224 / gemma-2b decoder | bottom-32 eigenspace of the consensus Gram over 24 same-init fine-tunes, $q$\_proj | 22.03 (this work), 22.43 (A3) | §2, §3, A1--A8 |
| **O2** | gemma-2b **census core** | google/gemma-2b | bottom-32 eigenspace of the consensus Gram over a *census* of public fine-tunes of that base model, same construction as O1 but a different (and smaller) family, $q$\_proj | --- | §4, §5 (gemma-2b half), A10--A14 |
| **O3** | Qwen2.5-14B **census core** | Qwen/Qwen2.5-14B | same census construction on that base model's fine-tune census, $q$\_proj | 6.19 | §3 replication, §5 (14B half), A9, A12 |

O1 and O2 are **distinct objects** by direct measurement: median subspace Jaccard $0.0586$ (per layer $0.029$--$0.145$), against a matched-rotation floor whose 95th percentile is $0.0080$ --- so they share roughly $7\times$ chance structure while being far from identical, and all 18 layers exceed the floor. Two caveats we state rather than bury. First, a *floor* is not a *ceiling*: without knowing what two independent estimates of the same object score, "distinct" is a claim against chance only, which is why A16 measures the same statistic between two disjoint 12-fine-tune halves of one family †. Second, related work shows fitted subspaces of this kind are not always identifiable across re-draws \citep{thomas2026nosubspace}, so the ceiling is expected to sit well below 1.

**Firewall.** Numbers never cross a substrate boundary; only ratios are compared. One coincidence is worth naming so no reader mistakes it for agreement: O1's band costs $0.15221$ nats to delete and O3's costs $0.15247$, on models with base perplexities of $22.03$ and $6.19$. These are unrelated quantities that happen to agree to three digits. Two checks say it is a coincidence rather than a shared pipeline default: the two numbers were produced by different code paths on different hardware with different tokenizations, and --- the disconfirming one --- if a shared default were propagating a value, the *ratios* built from it would agree too. They do not: $2.90\times$ against $4.96\times$. The comparable quantities are those ratios, and they differ.

## F. Blocking gates before any public build

1. Second-family replication with CIs at both sites (A9b) †.
2. Two-factor surface computed from artifacts (Appendix D) †.
3. Same-object reproducibility ceiling and the width-knob spectrum (A16, A2b) †.
4. Blind different-model score and adversarial critic pass on this manuscript.

Resolved since v0: the different-model critic pass on the second-family arms (its VOID qualifier now travels with A9); the estimator declaration (§3 and A4 quote the per-window paired estimator throughout; the corpus-aggregate reading of the same contrast is a different number and is not mixed with it); every registry-quoted † row in the v0 results table, each corrected where it was wrong --- the existence row was 79/79 with mean $z$ of $-386$ to $-759$, not "75/75, $z \approx -412$" (that $z$ was one matrix's value); the "$114\times$" row was a $q$/$k$-shared-band statistic, not a mid-$\sigma$ one; the "17 of 18 layers" figure was the count of energy-carrying layers, not a per-layer cost result, and the lone exception (layer 0, holding no energy in the band, selected by the identical rule) is the falsifier against circularity; and the delivery pair's provenance is now stated in full.

## G. Reproduction

Figures regenerate from the banked verdict JSONs via `make figures`; paths and the repo SHA are stamped in each figure footer. The paper builds with `make draft`. The public target `make arxiv` is gated on the removal of every † marker in this source, and on the provenance lint that checks each results-table row names a resolvable artifact.
