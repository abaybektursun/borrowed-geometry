---
title: "High Energy, Low Gain: The Subspace Every Fine-Tune Avoids Is the Cheapest One to Delete"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: August 2026
status: "DRAFT v1 · post-GUTENBERG · not for distribution"
abstract: |
  To test whether a subspace matters, the field deletes it: project it out of a layer's input, measure how much next-token loss rises on held-out text, and compare against deleting a random subspace of the same dimension. That control holds the dimension fixed. It does not hold fixed how much of the input's squared norm the deletion removes. We show the two comparisons can disagree in sign, on one object, in one run.

  The object is built from 24 fine-tunes of one base model (PaliGemma / gemma-2b). For each decoder matrix, take the consensus Gram of the 24 weight updates and keep its bottom eigenspace: the input directions no fine-tune changes. At width 32 this band holds $24\%$ of the layer's activation energy, $16\times$ a random subspace's share. It is not the weight null space and not the top of the spectrum.

  Against a random subspace of the same dimension, deleting the band looks strongly load-bearing: $23\times$ the random cost at width 32, and $+49$ perplexity against $+2.1$ at width 128. Now redraw the random subspace to remove the same activation energy. The sign flips. The band is $2.90\times$ $[2.74, 3.08]$ \emph{cheaper} to delete than its energy-matched twin, cheaper in $98$ of $98$ paired windows, and a spectrum-matched control agrees at $2.44\times$. The inversion reproduces on a second family (a Qwen2.5-14B census core, $4.96\times$, an arm carrying a VOID-INSTRUMENT verdict on a separate planted clause) and at a second ablation site ($2.03\times$). This is not a claim that high-energy directions are cheap to delete: in the same run, deleting the top-energy coordinates costs $+10838$ perplexity.

  The band is not dead. Damage rises monotonically with perturbation dose at matched realized motion ($\rho = 0.94$), while staying below the band spanned by its two controls. We propose one statistic to separate carrying energy from mattering: \emph{reader gain}, the mean squared gain the downstream matrices apply to a subspace relative to a random one of the same width. It is $0.13\times$ and $0.26\times$ on two census cores and $0.72\times$ on the primary object, while the most-written directions are amplified $1.5$--$3.8\times$. Per coordinate on the gemma-2b census core, gain falls as carried energy rises ($\rho = -0.40$). Gain alone does not close the gap on the primary object, so we pre-register its predictive test rather than assert it.

  Two further properties of the object. It survives the base model's whole production lineage: add the robot-policy descendants, trained on a different modality under a different objective, and the band still clears a matched-rotation null on $36/36$ matrices, while that hop writes into it at $0.39\times$ a matched-random write and rewrites the backbone at effective rank ${\approx}1181$. And the avoidance comes from the optimizer, not the loss surface: convergence-gated SGD from the same snapshot moves the band freely.

  Finally, an audit of this program's own record finds 24 further claims that a properly matched control later absorbed or reversed, 13 of them activation-side. The failure mode has a shape, not a single example.
---

\begin{resultbox}
\textbf{R1.} A subspace shared and avoided by all 24 fine-tunes of one base model clears a matched-rotation null on all 79 decoder matrices at widths 8, 32 and 128, with real bottom-$k$ eigenvalue mass at a median $0.19$--$0.45$ of the null's (strongest at the narrowest width); it carries ${\sim}24\%$ of layer activation energy at width 32, and is neither the weight null space nor the top of the spectrum.
\textbf{R2.} On that same object, against a random subspace matched on removed activation energy, deleting it is $2.90\times$ $[2.74, 3.08]$ \emph{cheaper} --- in $98/98$ paired windows --- while against an unmatched Haar null it looks $23\times$ \emph{more} load-bearing. Both readings come from one run of one instrument.
\textbf{R3.} The inversion is not substrate-specific: it reproduces at $4.96\times$ on a Qwen2.5-14B census core --- an arm carrying a VOID-INSTRUMENT verdict on a separate planted clause, its finding carried by the spectrum-matched control --- and it is not instrument-specific: $2.03\times$ under a second ablation site.
\textbf{R4.} It is read: damage is dose-monotone at matched realized motion (Spearman $\rho = 0.94$), yet below the band spanned by its Haar and energy-matched controls at all six non-zero rungs.
\textbf{R5.} Reader gain --- mean squared gain per dimension, relative to a Haar subspace --- is attenuated for the avoided band at every site that reads the tensor and near parity off the read path, on three objects ($0.13\times$, $0.26\times$, $0.72\times$ at q\_proj), while the most-written directions are amplified at every site on all three objects ($1.5$--$3.8\times$). Per coordinate on the gemma-2b census core, gain falls as carried energy rises ($\rho = -0.40$). High energy $\times$ low reader gain is the proposed anatomy of the inversion; Appendix D is the test that would make it a law rather than a description.
\textbf{R6.} The object is conserved across a production lineage: with the base model's robot-policy descendants inside the family the band still clears the rotation null on $36/36$ matrices, and the robot hop --- a different modality under a different objective --- writes into it at $0.39\times$ a matched-random write of the same norm, while rewriting the backbone at effective rank ${\approx}1181$. Swapping Adam for convergence-gated SGD removes the suppression entirely.
\end{resultbox}

## 1. Introduction

Energy- and variance-ranked instruments are how the field picks "important" directions: massive activations \citep{sun2024massive}, outlier feature dimensions \citep{dettmers2022int8, puccetti2022outlier}, and the residual coordinates that carry attention sinks \citep{xiao2023streamingllm} --- the last of which is defined over token positions rather than coordinates, and is cited here for the phenomenon it names, not as an energy-ranking instrument. That variance and importance can come apart is not news --- removing top principal components can *help* \citep{mu2018allbutthetop}, a few rogue dimensions can dominate geometry while contributing little \citep{timkey2021rogue}, and high-variance directions can be largely uncorrelated with predictive ones \citep{salfati2026variance}. What is missing is not the observation but the *control*: an ablation compared against a random subspace of the same dimension silently answers a different question than one compared against a random subspace carrying the same energy, and almost all published deletion evidence uses the former. We exhibit a subspace that an energy-ranked instrument ranks first --- high activation energy, mid-spectrum, universally conserved across a fine-tune family --- and that is *cheaper* to delete than a random subspace carrying the same energy. We then give the statistic that separates carrying from mattering, and a protocol for re-pricing importance claims built on unmatched nulls.

Two disciplines make the claim survive. First, **the null must be matched on the quantity the object has**: an object holding 24% of a layer's activation energy compared against a Haar subspace holding 1.5% is not being tested, it is being flattered. Second, **the comparison must live on one object**: importance claims assembled across substrates and across constructions can produce a chain in which no single link is false and the conjunction is still not about anything. §2--§3 report the whole chain --- existence, the Haar reading, the inversion, the spectrum-matched control --- from one object measured in one run, and Appendix E states exactly which object every number in this paper belongs to.

## 2. The object

Take 24 fine-tunes of one base model (`google/paligemma-3b-pt-224`), all starting from the same weights. For each decoder matrix, form the consensus Gram of their weight updates, $G = \sum_i \Delta W_i^{\!\top} \Delta W_i / \lVert \Delta W_i \rVert_F^2$, and take its bottom eigenspace: the input directions every fine-tune leaves alone. Against a matched-rotation null this band is not a selection artifact: **79 of 79 measured decoder matrices** fall below the null at widths 8, 32 and 128. The coverage is partial and we state it rather than let "79 of 79" imply completeness: the roster planned 126 matrices, `gate_proj` was measured at 7 of 18 layers, and `up_proj` and `down_proj` were not run. The claim is therefore unanimity over what was measured, not over the decoder. We report the effect size rather than the $z$, and the direction of the trend matters. The real bottom-$k$ eigenvalue mass sits at a median $0.19$, $0.33$ and $0.45$ of the null's at widths 8, 32 and 128 (range $7\times10^{-6}$ to $0.64$; the extreme low values are layer 0, whose band holds almost no activation energy) --- so the effect is **strongest at the narrowest width and weakens as the band widens**. The $z$ statistic moves the other way ($-386$, $-535$, $-759$ on average) only because the null's relative spread shrinks about $2.6\times$ across that range: a 500-sigma deviation here is a fact about a rotation null's tightness, not a measure of importance. For the same reason the per-matrix $p$ values are pinned at the null's resolution floor ($1/21$ with 20 draws) for every matrix at every width, so they bound the effect's significance from below and cannot rank the widths. The gate is also not one that cannot fail: a consensus band is only well posed when the family is large enough that the Gram has no forced kernel, which requires at least $d/\mathrm{rank}(\Delta W)$ fine-tunes --- 8 for the multi-query $k$\_proj matrices at $d = 2048$, and 1 for the square ones. With 24 fine-tunes every matrix type clears that bar, which is not true of the smaller consensus cores used elsewhere in this program (Appendix C).

It is not the weight null space. Measured on this object's own banks against this model's own weights, its overlap with $q$\_proj's bottom-32 right-singular subspace has median $0.044$ across layers ($2.8\times$ chance; mean $0.052$, $3.4\times$) and with the bottom-256 subspace median $0.275$ ($2.2\times$) --- elevated but far from containment --- while the actual null space behaves completely differently: deleting the base's lowest-$\sigma$ directions costs $-0.0004$ nats, indistinguishable from zero (Fig. 1A). It is not the top of the spectrum either, though here the honest statement is weaker than we first wrote: overlap with the top-32 singular directions has median $0.015$, which is *at* chance ($0.93\times$), not below it. The lowest- and highest-$\sigma$ reader gains quoted later are the analytic floor and ceiling of $\lVert WU\rVert_F^2$ over all 32-dim subspaces, so they fix the scale and cannot fail; they are anchors, not evidence. It is mildly low-$\sigma$ but not degenerate ($\bar\sigma$-ratio $0.65$/$0.82$/$0.91$ at widths 8/32/128), and it carries **24% of the layer's activation energy at width 32 --- $16\times$ a Haar subspace's share** of the same dimension. The band is $q$/$k$-shared: at a given layer the $q$-defined and $k$-defined bands overlap at $114\times$ chance at width 8 (falling to $21\times$ at width 32 and $4.9\times$ at 128, again because the chance level rises with width). Across layers the bands are mostly unrelated --- three of the four sampled pairs sit at or below the random baseline --- with one exception we flag rather than average away: layers 9 and 17 overlap at $0.194$, about $50\times$ the baseline. The width $k=32$ is a resolution knob rather than a cliff: at that boundary the consensus spectrum is smooth, $\lambda_{32}/\lambda_{31}$ and $\lambda_{33}/\lambda_{32}$ both at a median $1.007$ (range $1.002$--$1.018$ across layers), so no eigengap selects the width.

## 3. The old reading at full strength, then the inversion

**The old reading.** Against the field's standard null --- a random subspace of the same dimension --- deleting this band from the attention inputs is expensive. At width 128 it costs $+49.1$ perplexity against $+2.1$ for matched-random and $+1.1$ for the base's lowest-$\sigma$ directions (base $22.43$; ratios $23.8\times$ and $44.4\times$; paired 95% CI over 120 windows excludes zero for both; BH-adjusted $p$ below the bootstrap's resolution at every width --- no replicate of 1000 crossed zero, which is a different and finer resolution limit than the 20-draw existence null in §2, and the two should not be read as the same $p$). At width 32, in the run that produces everything else in this section, it costs $23.1\times$ the Haar band's cost. By the standard test this subspace is strongly load-bearing. We report it exactly as we first found it, because the next experiment inverts it.

**The inversion.** The band carries $24\%$ of the layer's activation energy, so match the null on that. The matched twin is built to remove the same energy *at the same width and by the same operation*: a random 32-dimensional subspace drawn inside the span of the activation Gram's top-$m$ eigenvectors, with $m$ chosen per layer so that a Haar 32-frame of that span removes the band's energy fraction in expectation, then resampled until the realized fraction is within tolerance. Both arms are therefore rank-32 orthogonal projections of the same input tensor --- neither is a widened subspace nor an amplitude-scaled over-subtraction, so dimension and operation type are held fixed and only the directions differ. The match is verified by measurement in both directions (realized share $0.2425$/$0.2419$/$0.2450$ across three draws against the band's $0.2414$; worst per-layer mismatch $1.8\%$). The energy-matched twin then costs $0.4418$ $[0.4285, 0.4564]$ nats against the band's $0.1522$ $[0.1455, 0.1594]$ --- **the twin costs $2.90\times$ $[2.74, 3.08]$ more, with disjoint confidence intervals, and the band is cheaper in $98$ of $98$ paired windows.** (On the second family the same sign test gives 91 of 98 for the energy-matched contrast and 94 of 98 for the spectrum-matched one --- two different controls, two different counts.) A spectrum-matched control --- the band's own footprint in the activation Gram's eigenbasis with every entry's sign randomized, preserving the per-eigendirection energy profile while destroying the directions --- costs $2.44\times$ $[2.31, 2.59]$ more *while removing about 15% less energy*. The positive control (deleting the top-energy coordinates themselves) costs $+10838$ perplexity, four orders of magnitude above the Haar band, so the instrument can express a large effect where one exists.

So the standard null had it backwards. Among subspaces of its energy class, this one is the *cheapest* to delete --- and the unmatched-null reading and the matched-null reading come from the same object, the same corpus, and the same run.

**It is not one substrate and not one instrument.** On a second family --- a Qwen2.5-14B census core, a *distinct* object by direct measurement (Appendix E) --- the same protocol gives $4.96\times$ $[4.11, 5.94]$, with a spectrum-matched control at $5.03\times$ $[4.21, 5.98]$. That arm's readout is per-window $\Delta$perplexity where this one's is per-token $\Delta$NLL, so the two cost *values* are in different units and are never compared; the ratios are dimensionless and are. Both exceed parity by a wide margin, and the second family's is the larger of the two. Its own frozen verdict is VOID-INSTRUMENT on a separate planted clause, and that token travels with the row wherever it is used. Under a second ablation site (projecting the shared input out of both $q$ and $k$, the instrument the width-128 Haar reading used) the inversion holds at $2.03\times$ $[1.96, 2.10]$, again $98/98$.

## 4. The band survives an entire model lineage

The object is cheap to delete against a matched null. It is also conserved across every descendant its base model has --- and the two facts together are what make it worth naming.

Our base model sits at the head of a real production lineage: a text model, its multimodal descendants (the 24-fine-tune family of §2), and that family's robot-policy descendants, which are trained on a different input modality under a different objective (flow matching on continuous actions, not next-token prediction). Add the two robot policies to the family and rerun §2's existence test: the 26-unit consensus band still clears the matched-rotation null on **36 of 36** $q$/$k$ matrices at widths 8, 32 and 128 (median $z$ $-269$, $-365$, $-580$), with the 24-unit family reproducing the same 36 of 36 [L1]. The robot hop's own writes enter the band at **0.388$\times$** what matched-random writes of the same norm would place there, on 36 of 36 matrices [L2].

This is not the trivial reading that robot training barely moves the backbone. The $\pi_{0.5}$ hop rewrites it by 0.94 of its own Frobenius norm at effective rank ${\approx}1181$ [L3]. Two further measurements point the same way, and we state plainly that they are not one result: the $\pi_0$ hop writes *into* the family's consensus-**write** subspace above chance at every projection type [L3b], and the $\pi_{0.5}$ hop writes below chance into every conserved core at 6 of 6 sites [L3c]. Those are different hops, measured by different jobs on different checkpoints. Read together they suggest a two-sided anatomy — ride the written subspace, avoid the conserved one — but each leg is one hop, and we report them as two observations rather than as one anatomy.

**What we do not claim.** Priced against a null built from inherited activation traffic rather than from rotation, the two robot hops clear it (address overlap exceeds the traffic prediction by $+0.053$ $[+0.031, +0.073]$ and $+0.024$ $[+0.006, +0.043]$ at width 32) while the *multimodal* install does not ($-0.135$ $[-0.197, -0.077]$) [L4]. So conservation beyond what inherited activation statistics alone predict is supported at the far hops and absent at the near one, and the two hops that clear correlate with each other at $r = 0.86$, which makes them closer to one observation than two. The hop designed to break the remaining circularity --- scoring each of the 24 fine-tunes against a band defined without it --- was specified and never run. There is also no robot-native band: the far hop is measured against the *parent's* band, which is the right object for a lineage question and the wrong one for a claim about the policy in isolation.

**Why every descendant avoids it.** The suppression is a property of the update rule, not of the loss surface. On a five-fine-tune core drawn from this family, gradient enters the band at $16.1$--$16.5\times$ the matched-random share while displacement leaves at $0.19$--$0.20\times$; run from the same snapshot on the same data under convergence-gated SGD, the displacement ratio rises to $16.3$--$22.3\times$, i.e. to the gradient ratio itself [L5]. Same weights, same data, same subspace: only the optimizer changed, and the wall changed with it. Adam divides each coordinate's step by the square root of its running second moment, so a coordinate fed consistently large gradients grows a large divisor and moves little --- which is what a high-energy, low-gain band is. Two further interventions in our record bear on this (that the suppression follows the coordinate frame the second moment is counted in, and that a scalar denominator releases it); neither has completed this program's different-model critic pass, so neither is used here, and the full causal treatment with held-out confirmations by model family is the companion paper. The scope caveat of Appendix C applies to the delivery pair and to the SGD arm alike: both are the five-fine-tune core, a related but measurably different object from O1.

## 5. But it is read

A dead subspace would explain cheapness. This one is not dead. Perturbing it with a dose ladder at matched realized motion produces monotone damage: Spearman $\rho = 0.937$ ($p = 0.005$) on dose magnitude, while sitting *below* the damage band spanned by its two controls --- the Haar draw and the energy-matched twin --- at all six non-zero rungs, the seventh being the identity rung where every arm is zero by construction (Fig. 1B). The band's two edges are those two controls, not two draws of one of them, so the band is wider than a single-control band would be and the band claim is correspondingly weaker than "below the energy-matched twin"; the band claim is what we make. The model reads the subspace; it reacts weakly. This arm was run on the gemma-2b census core, a distinct object from §2--§3's band (Appendix E), and its frozen signed decision rule failed its own positive control --- both readings ship (Appendix B). Two limits of the surviving reading, stated rather than left for a reader to find: the magnitude rule asks only whether a larger perturbation does more damage, and we can say exactly how weak that is because the controls were scored on the same statistic --- the Haar draw passes it at $\rho = 0.847$ ($p = 0.025$) and the energy-matched twin at the same value, against the band's $0.937$. Monotonicity separates *read* from *dead* and nothing finer; the discriminating evidence is the band's *level*, not its slope; and switching to it after seeing the signed rule's control fail is a real degree of freedom, which is why §5 claims only that the band is read.

## 6. Reader gain: the candidate statistic behind the inversion

Define **reader gain** as the mean squared gain a reading matrix applies to a subspace: $\lVert W U \rVert_F^2 / k$, reported relative to a Haar subspace of the same width at the same site. The denominator is the subspace's *dimension*, not its carried energy, and the statistic uses weights only --- no activation statistics enter it. We are explicit about this because an earlier framing of ours called it "sensitivity per unit of carried energy", which would have made the energy comparisons below partly definitional. They are not: energy and gain are measured by separate instruments on separate objects, and it is their *product* that the two-factor hypothesis (Appendix D) proposes as the quantity governing deletion cost.

Measured on all three objects (Appendix E), the avoided band is attenuated at every site that reads its tensor and closest to parity off the read path:

| site | O1 (24-FT core) | O2 (gemma-2b census) | O3 (14B census) |
|:--------------------|:------|:------|:------|
| $q$\_proj (defines the band) | 0.72 | 0.13 | 0.26 |
| $k$\_proj | 0.71 | 0.50 | 0.42 |
| $v$\_proj | 0.44 | 0.51 | 0.25 |
| `gate_proj` (off path) | 0.80 | 0.87 | 0.74 |

The ordering is the same on all three, and the dramatic number is not the primary object's: on O1 the band reads at $0.72\times$ a Haar subspace, not $0.13\times$. We state that plainly because the $0.13\times$ has been the headline of this result and it belongs to O2.

**Does gain account for the inversion on the object where the inversion was measured?** Haar is not the right comparison for that question --- the inversion is the band against its *energy-matched twin*, so the mechanism predicts that the twin reads more than the band by roughly the cost ratio. We registered that test with its three outcomes before running it, using the twin matrices the ablation itself used. The twin reads $2.23\times$ the band at $q$\_proj (band $0.897$, twin $2.003$, Haar $1.253$) against a cost ratio of $2.90$ $[2.74, 3.08]$: the sign is right and the magnitude is short, so the frozen verdict is **MECHANISM-DIRECTIONAL**, not MECHANISM-EXPLAINS. In log terms the gain gap covers about **75%** of the cost gap; the spectrum-matched twin behaves the same way ($1.57\times$ gain against $2.44\times$ cost). So reader gain is a real and large part of why this subspace is cheap on its own object, and it is not the whole of it --- a quarter of the effect, in logs, is unaccounted for by any quantity we measure. The complement --- the directions fine-tunes write most --- is *amplified*: $2.6\times$ Haar on gemma-2b, $2.5\times$ at 14B. The complement stays amplified off-path too ($1.5\times$ at `gate_proj`, Fig. 1D), which the selection story does not predict and we do not explain; the band's own attenuation is what returns toward parity off-path. The weight null space anchors the scale at $\approx 0$ (Fig. 1C). The definitional site is partly selection --- the band is defined from $q$\_proj's accumulated motion --- so the load-bearing evidence is the non-definitional half: attenuation at $k$/$v$\_proj, parity off-path, on two families.

The same mechanism appears **without any subspace at all**. Per residual coordinate on gemma-2b, reader gain and carried activation energy are *negatively* rank-correlated (median Spearman $\rho = -0.40$ across 18 layers; $-0.29$ after partialling out the normalization gain). Coordinates that carry more energy are read less. High energy $\times$ low reader gain is the anatomy of the inversion: importance instruments rank by what a subspace *carries*; deletion cost is set by what downstream weights *read*.

A candidate architectural account does *not* survive its own test. \citet{chen2026gradientsink} bound the RMSNorm Jacobian's operator norm by $\lVert \gamma \rVert_\infty / \mathrm{rms}(x)$. An $\infty$-norm bound on an operator is weak grounds for a per-coordinate prediction, and the extension to one was ours, not theirs; we tested it because it was the obvious mechanical candidate. Operationalized per coordinate on this substrate it fails: median $\rho(\text{gain}, (1+\gamma)^2) = -0.46$ with the sign unstable across layers ($+0.78$ to $-0.85$). Their theorem is an operator-norm bound and is not refuted by this; the per-coordinate extension of it is. We report the failure because it was our own proposed mechanism.

## 7. What follows

Any "$\times$-above-random" claim about a high-energy object is unpriced until the null is matched on the quantity the object has, then on its spectral placement. **The protocol is two steps and cheap**: (i) measure the removed quantity for both arms and report both realized values, not the construction's intent; (ii) report the ratio against the matched null beside the ratio against the unmatched one, since our own object moves from $23\times$ load-bearing to $2.9\times$ cheap between them. What this does *not* say is that high-energy objects are generally cheap to delete. Our own positive control says the opposite for the objects the massive-activation and outlier-coordinate literature actually studies \citep{sun2024massive, dettmers2022int8}: deleting the top-energy coordinates costs four orders of magnitude more than the Haar band, which *reproduces* their finding rather than re-pricing it. Those papers also do not use a random-subspace null at all --- \citet{sun2024massive} compare against median-magnitude coordinates --- so there is no $\times$-above-random number of theirs for us to re-price. The claim is narrower and about method: an unmatched null cannot distinguish those two cases, so a $\times$-above-random number does not by itself locate a result on that spectrum. We re-price no published result here; we give the control that would, and we make one falsifiable prediction about capability-preserving fine-tuning: methods that protect activation-covariance principal directions \citep{zhou2026fora} are partly protecting directions that fine-tuning would not have moved and that downstream layers barely read.

The generic form of the readout lesson --- that perplexity parity does not imply fidelity --- is established independently: INT7 quantization of Gemma-2-2B improves perplexity while degrading 18.7\% of active sparse-autoencoder features \citep{duan2026perplexity}, and 50\% Wanda pruning of Mistral-7B holds perplexity within 3.5\% while raising stereotype reliance by 83.7\% \citep{rath2026pruning}. Both compare a model to its own compressed copy and neither carries a matched null. The claim here is the narrower one: a subspace identified by cross-fine-tune consensus, priced against controls matched on removed energy and spectral placement on both readouts (deletion cost and reader gain), is mispriced by the standard instrument in a stated direction and by a measured factor.

The provenance of the avoidance --- the optimizer's per-coordinate second moment \citep{kingma2015adam, balles2018dissecting} --- is treated in a companion paper; adjacent basis-dependence results are emerging independently \citep{lossbasis2026, orthoadam2024}.

## 8. Related work

**Variance is not importance --- established, and we are not claiming it.** That high-variance
directions need not be functionally important is documented for static embeddings
\citep{mu2018allbutthetop}, for transformer similarity geometry \citep{timkey2021rogue}, and for
transformer compressibility, where high-variance activation directions are reported to be almost
entirely uncorrelated with predictive ones \citep{salfati2026variance}. Our contribution is not
that thesis; it is the *control* that prices it in a deletion, and a conserved weight-input
object to price.

**The nearest weight-space neighbour reports the opposite sign --- and its own numbers dissolve
the conflict, in a way that is evidence for this paper's method.** \citet{ruscio2026asymmetry}
find that alignment deltas in text-only decoders "concentrate in the read pathway ($W_Q$, $W_K$),
along principal directions of attention-input activations", which reads as the reverse of a
family of fine-tunes *avoiding* the high-energy $q$/$k$ input subspace. Their concentration
statistic is measured against an **isotropic, dimension-count null**; because the top activation
directions in their models already carry 43--61% of the activation trace, an update that is
proportionally *under*-weighted toward those directions still lands above a uniform $k/d$
baseline. Their own per-direction, energy-normalized diagnostic --- update mass per unit of
carried energy --- comes out at 0.053--0.156, well below parity, which they state as
"anti-aligned with the top activation PCs relative to their eigenvalue mass". Normalized by
energy rather than by dimension, their finding points the same way as ours. We take this as the
strongest available external evidence for §7: the same data supports opposite-sounding headlines
depending only on which null is chosen. Scope differences remain real and we do not paper over
them --- their models are text-only decoders up to 8B and their effect is *larger* under
supervised fine-tuning than under preference optimization, so this is a null-construction
distinction rather than an alignment-versus-supervision one.

**What we believe is new**, narrowly: comparing a deleted subspace against a random subspace
matched on **removed activation energy**, rather than on dimension count or steering-vector norm.
Dimension-matched subspace controls are the norm \citep{thomas2026nosubspace}, and norm-matched
random-direction controls are standard in the steering literature; a search across four
phrasings surfaced no deletion compared against an energy-matched subspace. The closest
neighbour in spirit is \citet{kim2026notdimension}, who decompose gradient-free weight
*perturbations* into subspace and norm and find that subspace identity stops mattering once a
single scale factor is matched --- the opposite conclusion to ours, on a different object
(updates applied during search, not deletions of activation subspaces), which is why we read it
as a boundary on where identity survives matching rather than as a contradiction. \citet{ruscio2026asymmetry}
compute a per-carried-energy statistic on the **write** side (update mass per unit energy); reader
gain is its read-side counterpart (downstream sensitivity per unit energy), and we did not find
the read-side version in prior work.

**The rest of the neighbourhood.** Attention sinks and massive activations
\citep{xiao2023streamingllm, sun2024massive} describe the activation-side phenomenon whose
weight-side conserved counterpart we study; recent work attributes the sink to structural causes
--- variance discrepancy, super neurons, dimension disparity \citep{li2026structural} --- with a survey of the area \citep{su2026sinksurvey} and an anatomy of the
co-occurrence \citep{sun2026anatomy}. That literature's 2026 evidence runs toward *function* for the spike
coordinates: \citet{sun2026anatomy} read massive activations as near-constant implicit parameters, and
\citet{vemula2026robust} find, in a ``Ledger Residuals'' architecture at 160M/290M, that splitting the
residual stream into protected and mutable channels does not remove the start-token outlier --- the model
rebuilds it inside the protected channel, more persistently and more concentrated under a stronger sparsity
penalty. We contest neither result: our positive control reproduces the spikes'
load-bearing cost (A5), and the band we price overlaps that coordinate set (Appendix C) while inverting its
deletion economics. Re-emergence is also a live alternative reading of the band's own conservation and
re-formation: a structure that rebuilds under pressure is not obviously unused mass, and the observation
that separates the readings --- the energy-matched deletion cost of a *re-formed* band --- has not been
measured. \citet{chen2026gradientsink} use
"gradient sink" for token-position gradient concentration in the backward pass: a different
object from ours, which is a weight-input subspace defined over a fine-tune family with no
reference to token position. The two nonetheless land on largely the same residual coordinates
(Appendix C), which we measure rather than assert. Non-identifiability of gradient subspaces
\citep{thomas2026nosubspace} is the tracking-side neighbour of our conserved object and
motivates the reproducibility ceiling in Appendix E. Steering and probing evaluations that
control for the cheap baseline \citep{hewitt2019control, basu2026actionability, zhong2026pando}
motivate the matched-null discipline we apply to deletion economics. Capability-preserving
fine-tuning \citep{zhou2026fora}, LoRA spectral structure \citep{hu2022lora,
shuttleworth2024lora, xie2026intruder}, optimizer-dependent feature geometry
\citep{ruan2026muon, muonft2026}, the density of task experts around pretrained weights
\citep{gan2026thickets}, robustness of upstream training
\citep{feng2026early}, forgetting-as-disconnection \citep{chaudhury2026transport}, and
VLA-scale mechanistic maps \citep{grant2026vla} are the adjacent programs this result speaks to.

## 9. Scope and what does not follow

Deletion economics are measured in perplexity and NLL only. Forcing motion through the subspace produced no measured benchmark gain. Of the two benchmarks run, blank-image MMLU sits $1.08\sigma$ above chance on the untouched base and was declared uninformative before unblinding; cloze MMLU has headroom ($4.5\sigma$ above chance) and on it the de-sinked arm reads $-0.012$ with a confidence interval straddling zero (A17). The honest statement is that the one benchmark able to speak found no gain and a non-significant loss, not that the answer is no.

An earlier draft claimed that the band selectively carries position information (decodability $0.93 \to 0.10$ under band ablation against $0.80$ under an energy-matched control). That number was registry-quoted and never re-derived, and the successor routing test reversed sign against the energy-matched null (Appendix F, row F2). No positional or addressing claim is made here. The behavioral readout that would license one --- copying and induction accuracy and positional retrieval under the same matched controls --- and the weights-only check that the band's image under $W_q$ is not a rotary-frequency artifact (Appendix C) are both registered and unrun.

**This paper is about more than one object, and says which.** The §2--§3 chain is one object: the 24-fine-tune invariant core on PaliGemma/gemma-2b. The §5 dose ladder and the gemma-2b half of §6 are measured on a *census* core of the same base model, which direct measurement shows is a distinct object (median subspace overlap $0.059$ against a rotation-null floor of $0.008$: far above chance, far below identity). The §3 replication and the 14B half of §6 are a Qwen2.5-14B census core. Appendix E is the full map, and no number crosses a substrate boundary except as a ratio.

No claim of a practical protection or removal handle is made here. The avoided band does not carry transferable probe content (Appendix C), and we do not show that protecting it helps anything.

---

# Appendix

## A. Results table

Every row names the machine-readable artifact it was recomputed from at write time, and the object it belongs to (Appendix E). Full paths, S3 run prefixes and content hashes for every artifact named here are in `ARTIFACTS.md`, regenerated by `make_manifest.py`. During drafting, any row not yet re-derived carried a pending marker and blocked the public build; the build target refuses those markers by construction, and none remain.

| # | Quantity | Value | Artifact |
|:-----|:----------------|:-------------------------------------|:-----------------------------|
| A1 · O1 | Existence vs matched-rotation null | 79/79 **measured** matrices below null at k=8/32/128 (79 of 126 planned; gate_proj 7/18 layers; up_proj and down_proj unrun); mean z −385.6 / −535.1 / −758.9; all BEYOND_NULL_below | `invariant_core_full2_partial.json` |
| A2a · O1 | Mid-σ, not degenerate | $\bar\sigma$-ratio 0.651 / 0.824 / 0.911 (k=8/32/128); top-σ overlap below random 27/36 at k=32 | `invariant_core_triv_metrics.json` |
| A2b · O1 | Width is a knob, not a cliff | λ32/λ31 median 1.0071 (1.0021--1.0173); λ33/λ32 median 1.0072 (1.0016--1.0178) across 18 layers — no eigengap at the k=32 boundary | `gutenberg_gba2_ceiling.json` |
| A2c · O1 | q/k-shared band | same-layer q-vs-k overlap 114× chance at k=8; cross-layer q-vs-q at chance | `invariant_core_triv_metrics.json` |
| A3 · O1 | Haar-null deletion cost, width 128, q+k site | +49.138 ppl vs +2.063 matched-random, +1.106 bottom-σ (base 22.4258); 23.82× / 44.43×; CI(unt−rand) [+43.95, +50.50]; BH p=0; positive control top-σ +3651 | `invariant_core_func.json` |
| A4 · O1 | **Energy-matched inversion, width 32, q site** | core ΔNLL 0.15221 [0.14550, 0.15942] vs energy-matched 0.44175 [0.42851, 0.45641]; **E/C 2.902 [2.738, 3.084]**; cheaper 98/98 windows; n=98 paired | `gutenberg_gb1_verdict.json` |
| A4b · O1 | Haar reading, same run | haar32 ΔNLL 0.00658 [0.00571, 0.00746] → core/haar 23.1× | same |
| A4c · O1 | Second ablation site (q+k) | core 1.16830, energy-matched 2.36573 → E/C 2.025 [1.962, 2.095]; 98/98 | same |
| A5 · O1 | Positive + negative controls, same run | topenergy32 Δppl +10837.7 (52694× the max Haar draw); bottom-σ ΔNLL −0.00037 [−0.00078, +0.00002]; top-σ 4.09743 | same |
| A6 · O1 | Spectrum-matched control | specmatched32 0.37080 [0.35720, 0.38485] → S/C 2.436 [2.307, 2.589] at ~15% less removed energy | same |
| A7 · O1 | Core energy share, width 32 | 0.2414 vs Haar 0.01506 → 16.0×; energy match verified, worst layer 1.84%, 1/18 layers below the k/d floor | `gutenberg_gb1_arm_shares.json`, `gutenberg_gb1_act_gate.json` |
| A8 · O1 | Anchor gate | base ppl 22.0297 (frozen band [18,28]; the sdpa mis-masking failure mode reads ≈36.8) | `gutenberg_gb1_verdict.json` (`.gates`) |
| A9 · O3 | Inversion, second family (readout: per-window Δppl, NOT nats) | core 0.15247 vs energy-matched 0.75698 → 4.96× [4.11, 5.94], cheaper 91/98; spectrum-matched 5.03× [4.21, 5.98] at 6.5% less energy, cheaper 94/98; base ppl 6.187; core cost in nats 0.024. Frozen verdict VOID-INSTRUMENT on a separate planted clause | `amundsen_am1_verdict.json`, `amundsen_am1b_verdict.json` |
| A9b · O3 | **Second-family replication with CIs** | fresh independent draws on the same image, per-token ΔNLL paired over 98 windows: core 0.02413 [0.01989, 0.02834], energy-matched 0.13310 [0.10555, 0.16265], spectrum-matched 0.12479 [0.10166, 0.15239]. **S/C 5.172 [4.382, 6.068]** $\Rightarrow$ **AM1B-CONFIRMED** (CI excludes 1; not the same unit as A9's Δppl --- the two rows compare only as ratios); E/C 5.516 [4.678, 6.428]; cheaper 96/98 vs spectrum, 91/98 vs energy-matched. Reproduction gate passed on 10 banked arms at rel ≤ 1e-3 (base ppl 6.1854 vs 6.18695 banked). q+k bridge E/C 7.617 [6.861, 8.509] | `gutenberg_gb3_verdict.json` |
| A10 · O2 | Dose response | ρ_magnitude 0.937, p 0.0048; below twin band 6/6 non-zero rungs; positive control ρ_mag 0.955 | `amundsen_am3_verdict.json` |
| A10b · O1 | **Reader gain on the primary object** | q_proj core/Haar 0.716; k 0.712; v 0.443; gate_proj (off path) 0.800; anti/Haar 2.77; sigma anchors 5.8e-05 / 16.04 | `gutenberg_gb2b_o1gain.json` |
| A10c · O1 | **Mechanism test on the primary object** (pre-registered) | gain(energy-matched twin)/gain(band) = 2.232 at q_proj (band 0.897, twin 2.003, Haar 1.253) vs cost ratio 2.902 [2.738, 3.084] → **MECHANISM-DIRECTIONAL**: right sign, ~75% of the log cost gap, outside the interval. Spectrum-matched: gain 1.571 vs cost 2.436. Reproduces A10b to 1e-9 on 16 medians | `gutenberg_gb2c_o1twin.json` |
| A10d · O1 | Overlap with q_proj singular subspaces | bottom-32 median 0.0436 (2.79× chance; mean 0.0524, 3.36×); bottom-256 median 0.2747 (2.20×); top-32 median 0.0146 (0.93× — *at* chance) | `gutenberg_gb2b_o1gain.json` |
| A11 · O2 | Reader gain, gemma-2b | q_proj core/Haar 0.131; k 0.504; v 0.512; gate_proj (off-path) 0.870; anti/Haar 2.63; bottom-σ 3.6e-05; top-σ 15.6 | `amundsen_reader_gain.json` |
| A12 · O3 | Reader gain, second family | q_proj core/Haar 0.255; k 0.421; v 0.247; gate_proj 0.741; anti/Haar 2.55; bottom-σ 2e-05; top-σ 27.05. Instrument reproduces every deterministic gemma-2b row to rel ≤ 1e-3 (153 checks) | `gutenberg_gb2_reader_gain.json` |
| A13 · O2 | Not the weight null space | overlap(core, bottom-32 right-singular) 0.0376 = 2.4× chance; overlap(core, top-32) 0.00023 $\ll$ chance | `amundsen_reader_gain.json` |
| A14 · O2 | Gain vs energy, per coordinate | median ρ(gain, energy) −0.396; −0.294 partialling out (1+γ)²; median ρ(gain, (1+γ)²) −0.459, sign unstable across layers | `gutenberg_gb5_rmsnorm.json` |
| A15 · O1 vs O2 | Object identity | median subspace Jaccard 0.0586 (per-layer 0.029–0.145) vs rotation-null p95 0.0080 (median-of-layers field; the 18/18 count is against the per-layer p95 field, 0.0085); 18/18 layers above the null; verdict DISTINCT | `gutenberg_gba_overlap.json` |
| A16 · O1 | **Same-object reproducibility ceiling** | two disjoint 12-fine-tune halves of the same family: median J 0.3070 (per layer 0.182--0.447); each half vs the full 24 core 0.532 / 0.570. Verdict **CEILING-CLEAR** (bar: median ≥ 0.30 and GB-A's 0.0586 below half of it) $\Rightarrow$ A15's DISTINCT is an object difference. Preflight: the full-24 bottom-32 reproduces the banked core at J = 1.00000 on all 18 layers | `gutenberg_gba2_ceiling.json` |
| A17 · O2 | Benchmark headroom and the one informative benchmark | blank-image MMLU base 27.19% vs chance 25%, n=456 → 1.08σ, declared uninformative (Δ +0.012 [−0.009, +0.034], p 0.31); cloze MMLU 34.21% → 4.54σ, informative: Δ −0.012 [−0.028, +0.001], p 0.098, BH not rejected; verdict TRANSIENT-ONLY | `amundsen_am7_verdict.json` (`.headroom`) |
| A18 · O3 | Two-factor surface | **CURVE** by the frozen rule's auto-CURVE branch: 33.5% of bootstrap replicates discarded (guard 20%), triggered by one near-degenerate arm (the weight null space: cost 1.0e-04 nats, gain 2e-05). Point estimate also favours energy-alone (Δ = −0.180 in log space) but shares that arm's leverage, so it is not independent corroboration. 16 fit banks, held-out {anti32, topenergy128} | `gutenberg_gb4_surface.json` |
| L1 · O1-family | Existence with the robot descendants inside the family | 26-unit consensus band beyond the matched-rotation null on 36/36 q/k matrices at k=8/32/128 (median z −269 / −365 / −580); 24-unit control reproduces 36/36 | `tessera_s_full2_metrics.json` |
| L2 · O1-family | Robot-hop write-avoidance, structured control | VLA writes enter the band at 0.3883× matched-random writes of the same norm; 36/36 matrices below 1.0 | `tessera_c3b_metrics.json` |
| L3 · lineage (π0.5) | Hop magnitude | median rel-Frobenius 0.94, median effective rank ≈1181 | VLAT (result-doc table) |
| L3b · lineage (π0) | Writes into the consensus-write subspace | above chance at every projection type | COMWRITE A5/R7 (`comwrite_a_anatomy.py` extracts the **π0** decoder) |
| L3c · lineage (π0.5) | Writes below chance into every conserved core | 6/6 sites | ENDOW J3 (`endow_j_writefrac.py` extracts the **π0.5** decoder). CORRECTED 2026-08-20: L3b and L3c were previously stated as one two-sided result about a single hop. They are two hops measured by two jobs; the paired claim was a synthesis defect and is retracted as a pairing while both legs stand individually. |
| L4 · lineage | Address transport vs a traffic null | robot hops +0.053 [+0.031, +0.073] and +0.024 [+0.006, +0.043]; multimodal install −0.135 [−0.197, −0.077]; the two clearing hops correlate r = 0.86; the de-circularizing fourth hop was specified and never run | `mendel/mn1_metrics.json` |
| L5 · 5-FT core | Optimizer swap | AdamW 16.13–16.50× gradient in / 0.191–0.201× motion out; convergence-gated SGD from the same snapshot rises to 16.28 / 22.32, i.e. to the gradient ratio | TENANT / ERLANGEN (result-doc tables) |
| L6 · O3 | Band mass on top-energy coordinates | median 0.300 (max 0.463) vs chance 0.00625 (48×). An earlier row added "argmax is the #1 energy coordinate at two layers"; the artifact carries no argmax field, so that clause is withdrawn (2026-08-25) | `amundsen_core_topenergy_overlap.json` |

## B. Verdict register

This paper ships its honest verdict states rather than hiding them.

| Result | Frozen verdict | Handling |
|--------|----------------|----------|
| Inversion, primary object (A4) | INVERSION-HOLDS under the pre-registered rule (energy-matched cost exceeds the band's with disjoint 95% CIs) | §3 headline |
| Inversion, second family (A9) | VOID-INSTRUMENT on its planted clause; the finding is carried by the spectrum-matched rider (FINDING-SURVIVES). The VOID token travels with every use of this row | §3, A9 |
| Second-family replication (A9b) | exploratory, single-run until the hardening cell lands | §9, A9b |
| Dose response (A10) | AMBIGUOUS under the frozen signed rule, which failed its own positive control (signed ρ = −0.5, p = 0.27); the magnitude reading passes its control (0.955). Both readings ship | §5 uses magnitude, labeled |
| Haar-null cost (A3) | critic-passed, SOUND-with-caveats: the q-vs-k split was unrun at the time; scope is general perplexity | §3 |
| Reader gain (A11, A12) | exploratory; the definitional site is partly selection, so the claim rests on the non-definitional sites | §6 states this |
| Per-coordinate gain–energy (A14) | exploratory rider; consistent-with, not a law | §6 |
| Object identity (A15) | DISTINCT, pending the reproducibility ceiling (A16) that prices estimator noise | §9, Appendix E |

## C. What it is not

- **Not gradient starvation** --- gradient flows in at high rate while motion does not come out: median gradient share $16.25\times$ matched-random ($p_5$--$p_{95}$ $0.0008$--$25.56$, $n = 432$ cells) against displacement $0.201\times$ ($0.080$--$0.280$, $n = 72$) at $q$\_proj. Scope, stated rather than smoothed: this pair was measured on a **5-fine-tune consensus core drawn from this paper's own 24-fine-tune family** (cococap, okvqa, refcoco-seg, textvqa, vqav2), not on the 24-fine-tune core itself — and A16 prices that gap: a 12-fine-tune half of this family already agrees with the full core only at $J \approx 0.53$, so a 5-fine-tune core is a related but measurably different object — and the $k$\_proj half of the same split is a rank-kernel artifact of multi-query attention (gradient ratio $0.906$, at random) and carries nothing. The pooled $q{+}k$ figure once quoted for this pair was retired as a mixture of the two.
- **Not the weight null space** --- A13; the base's lowest-$\sigma$ directions have gain $\approx 0$ and deletion cost $-0.0004$ nats; the avoided band has neither property.
- **Not top-energy coordinates behaviourally --- but not disjoint from them either.** Deleting the top-energy coordinates costs $+10838$ perplexity (A5) where the band costs $0.15$ nats, which is the point: the two objects behave oppositely under deletion. They are nonetheless not separate sets. On O3 the band's mass on the 32 highest-activation-energy coordinates has median $0.300$ against a chance level of $0.00625$ --- about $48\times$ chance (L6). Overlapping the spike set while inverting its deletion economics is the sharper statement, and the one the artifacts support.
- **Not curvature or stiffness** --- a structured top-$k$ control is more gradient-rich and stiffer yet moves far more; on the same 5-fine-tune core the gradient/displacement dissociation survives it.
- **Not the BOS/attention-sink phenomenon, but not unrelated to it either.** The object is a weight-input subspace defined over a fine-tune family, with no reference to token position, and position 0 carries only $0.13\%$ of total activation energy. But the band's top-32 leverage coordinates and the top-32 position-0 energy coordinates share a median of **15 of 32 coordinates against a chance level of $0.5$ --- about $30\times$ chance** (per layer 3 to 20, rising with depth). Shared coordinates, not shared position-energy. We report this because the reverse claim would have been convenient.
- **Not shown to be free of rotary structure --- unrun.** Rotary position embedding acts after the projection, on two-dimensional pairs of head dimensions, so an input-space band has no RoPE structure of its own; the exclusion that matters is whether the band's image under $W_q$ concentrates on a few frequency planes, which would give conservation, energy and low gain one architectural generator. That weights-only computation is registered and has not been run; until it runs, this list does not exclude an architectural generator.
- **On multi-query $k$\_proj, twice, for two different reasons.** Appendix C dismisses the $k$\_proj half of the *gradient/displacement* split because that statistic selects a bottom-$k$ eigenspace, and on a 5-fine-tune family a multi-query $k$\_proj Gram has a forced kernel, so the selection is arbitrary and the gate cannot fail. §6 uses $k$\_proj as a *reader-gain* site, which involves no bottom-$k$ selection at all: it multiplies an already-fixed bank by a weight matrix. The same architectural fact disqualifies the first use and leaves the second intact, and we flag the apparent double standard rather than let a reader find it.
- **Not a transferable feature subspace, with one stratum that says otherwise.** A frozen token probe read through the band reaches $R^2 = 0.089$ against $0.201$ through the most-written directions and $0.080$ through Haar (ceiling $0.402$): it loses to the structured control on every stratum, which is the verdict. But the pooled tie against Haar hides a split we report rather than average away: on the six same-family fine-tune units the band *beats* Haar by $+0.047$ $[+0.034, +0.059]$, and the pooled result is dragged to a tie by two units whose full-stream probe ceiling is itself negative, meaning the instrument does not reach them at all. This measurement is also on a fourth roster of models, not on O1--O3.
- **Not a compact removable handle** --- no practical protection or removal claim is made.

## D. The two-factor surface (registered hypothesis, not a result)

Candidate law: deletion cost $\approx f(\text{removed energy} \times \text{reader gain})$, fit on banked arms and tested on held-out banks the fit never saw, against an energy-alone baseline with the same parameter count. The held-out set (`anti32`, `topenergy128`) and the decision rule were frozen before any fit. **Outcome: CURVE.** §6 stays qualitative and the paper stands unchanged, which is what the rule pre-committed to.

The rule fired through its auto-CURVE branch rather than through the held-out comparison, and we report why rather than only the token. One of the 16 fit arms is the weight null space, whose deletion cost (1.0e-04 nats) is within noise of zero and whose reader gain (2e-05) sits orders of magnitude below every other arm; in log space it is an extreme leverage point, and across the window bootstrap its replicate mean crossed zero in 33.5% of draws, above the 20% discard guard. The point estimate also favours the energy-alone baseline (Δ = −0.180), but it is fitted through the same degenerate arm and so is not independent corroboration. The honest summary is therefore stronger than "the law failed" and weaker than "the law was tested": **this run does not establish the two-factor law, and it does not cleanly test it either.**

The defect is a pre-registration defect of ours, recorded rather than repaired after the fact: the guard was written to catch "too few usable banks" and instead caught one degenerate bank. The repaired rule — pre-exclude any arm whose deletion-cost interval includes zero, before fitting — is registered here as a **forward** pre-registration for a future run and is deliberately not applied to this data.

## E. Objects, substrates, and what is comparable

| Tag | Object | Base model | Construction | Base ppl | Used in |
|---|---|---|---|---|---|
| **O1** | 24-fine-tune **invariant core** (the primary object) | PaliGemma-3b-pt-224 / gemma-2b decoder | bottom-32 eigenspace of the consensus Gram over 24 same-init fine-tunes, $q$\_proj | 22.03 (this work), 22.43 (A3) | §2, §3, A1--A8 |
| **O2** | gemma-2b **census core** | google/gemma-2b | bottom-32 eigenspace of the consensus Gram over a *census* of public fine-tunes of that base model, same construction as O1 but a different (and smaller) family, $q$\_proj | --- | §5, §6 (gemma-2b half), A10--A14 |
| **O3** | Qwen2.5-14B **census core** | Qwen/Qwen2.5-14B | same census construction on that base model's fine-tune census, $q$\_proj | 6.19 | §3 replication, §6 (14B half), A9, A12 |

**O1-family** denotes the same 24-fine-tune family extended with the base model's two robot-policy descendants; it is used only in §4 (rows L1--L3) and is O1's construction on a 26-unit family, not a fourth object. The lineage transport statistic of row L4 is measured per hop and never pooled across hops. A fourth roster appears once, in Appendix C's probe bullet, and is not one of these three; no claim in the main text rests on it. O1 and O2 are **distinct objects** by direct measurement: median subspace Jaccard $0.0586$ (per layer $0.029$--$0.145$), against a matched-rotation floor whose 95th percentile is $0.0080$ --- so they share roughly $7\times$ chance structure while being far from identical, and all 18 layers exceed the floor. A floor, however, is not a ceiling: on its own, "distinct" would be a claim against chance only. So we measured the ceiling. Two **disjoint 12-fine-tune halves of this same family**, put through the identical construction and statistic, agree at median $J = 0.3070$ (per layer $0.182$--$0.447$), and each half agrees with the full 24-fine-tune core at $0.53$/$0.57$. That gives three separated levels: same object at half sample $0.31$, these two objects $0.059$, chance $0.008$. O1 versus O2 sits $7\times$ above chance and $5\times$ *below* the same-object ceiling, so the frozen rule returns **CEILING-CLEAR** and the distinctness is an object difference rather than estimator noise. The ceiling is also a result in its own right, and a caution: even the same family at $n = 12$ reproduces itself only at $J \approx 0.31$, which is the concrete form of the non-identifiability \citet{thomas2026nosubspace} argue for generally. Any claim that a consensus subspace has been *identified* should be read against a number like this one.

**Firewall, and a correction to how we stated it.** Numbers never cross a substrate boundary; only dimensionless ratios do. An earlier version of this appendix pointed out that O1's band costs $0.15221$ and O3's $0.15247$ and called the agreement a coincidence worth naming. That was our own error, and the more instructive kind: the two numbers are not in the same units. O1's is per-token $\Delta$NLL in nats; O3's is per-window $\Delta$perplexity, and O3's cost in nats is $0.024$. There was no coincidence to explain, only a unit conflation to catch --- which is exactly the failure mode this appendix exists to prevent, committed inside the appendix that prevents it. The readouts are stated per row in Appendix A, and the only cross-substrate comparisons anywhere in the paper are the ratios: $2.90\times$ on O1 against $4.96\times$ on O3, each computed within one run in one unit.

## F. The failure mode has a shape: 24 landed instances

§7's protocol claim would be weak if this paper were the only place the failure fires. An audit
of this program's own record finds **24 landed instances** — a claim cleared a Haar, uniform or
matched-random null, a structured control was then run, and both sides resolve to a
machine-readable artifact or a result-doc table — of which **13 are activation-side**. Six with
both sides in machine-readable files:

| # | Claim as first read (null it passed) | Structured control that absorbed or inverted it |
|:---|:---|:---|
| F1 | the untouched q/k band is load-bearing: +49.1 ppl vs +2.1 matched-random (23.8×) | energy-matched twin at the same removed energy costs +260 mean → the band is 5.3× cheaper |
| F2 | the band carries induction/routing: F1 excess vs random +0.063 [+0.057, +0.068] | excess vs the energy-matched null −0.462 [−0.487, −0.438] — the sign reverses in the same artifact |
| F3 | the band is load-bearing at 14B: +0.153 vs haar +0.024 (6.4×) | energy-matched 4.96×, spectrum-matched 5.03× at 6.5% *less* removed energy |
| F4 | the core clears its Haar band at every width (+0.88 to +1.22) | two top-energy coordinates at matched removed energy invert it to −0.481; deepens to −0.730 on unseen windows |
| F5 | 25 dictionary atoms are a compact causal handle (+0.285 over random unions) | union-energy-matched atom unions reproduce the damage (ratio 0.91) |
| F6 | late-layer activation concentration 25–42× the random-32 twin | excluding bottom-decile-γ coordinates cuts it to 3.8–9.4× — a *weight* profile absorbing an *activation* statistic |

Provenance note, recorded rather than smoothed. An earlier draft of this appendix asserted "six
absorbed results," a figure that traced to an internal memory note and had never been enumerated
anywhere in the record — the same class of unsourced-number error this paper's own audit exists
to catch, committed in the appendix arguing for the audit. The count above is the audited one.

## G. Blocking gates before any public build

None outstanding. Cleared for this version:

1. Second-family replication with CIs at both sites (A9b): **AM1B-CONFIRMED**.
2. Two-factor surface computed from artifacts (Appendix D): **CURVE**, with the instrument defect recorded there.
3. Also cleared: the same-object reproducibility ceiling and the width-knob spectrum (A16, A2b, both now measured), and the blind different-model score plus the adversarial critic pass on this manuscript (both run; their findings are folded in above and recorded below).
4. Opened 2026-08-25, not cleared: three citations carried over from the superseded draft at abstract level (`duan2026perplexity`, `rath2026pruning`, `vemula2026robust`) must be verified at source before any public build; the RoPE-image exclusion and the behavioral position readout (Appendix C, §9) are registered and unrun --- they block any positional claim (none is made), not this build. Two earlier gates were not cleared but *withdrawn* with the claim they guarded (the positional readout and the RoPE check of the superseded draft); this line records that distinction.

A second adversarial pass over this manuscript re-derived every numeric claim from its artifact
and checked every citation at the claim level. It found sixteen numbers that did not match and
five mis-attached citations, all corrected above; the ones a reader should know about, because
they changed what the paper says rather than only how it says it, are: the two substrates' costs
were quoted in different units and compared anyway (Appendix E); the width trend was stated
backwards, since only the $z$ grows with width while the effect shrinks (§2); reader gain was
defined as a per-energy quantity and computed as a per-dimension one (§6); the primary object's
overlap figures were its neighbour's (§2, A10d); the "94 of 98 windows" count belonged to the
spectrum-matched control rather than the energy-matched one (§3, A9); and §7 claimed to re-price
a literature that this paper's own positive control reproduces. We report these in full because a
caught error is a working process, and because the same audit confirmed the other ~124 numbers.

Resolved since v0: the different-model critic pass on the second-family arms (its VOID qualifier now travels with A9); the estimator declaration (§3 and A4 quote the per-window paired estimator throughout; the corpus-aggregate reading of the same contrast is a different number and is not mixed with it); every registry-quoted row in the v0 results table that had never been re-derived, each corrected where it was wrong --- the existence row was 79/79 with mean $z$ of $-386$ to $-759$, not "75/75, $z \approx -412$" (that $z$ was one matrix's value); the "$114\times$" row was a $q$/$k$-shared-band statistic, not a mid-$\sigma$ one; the "17 of 18 layers" figure was the count of energy-carrying layers, not a per-layer cost result, and the lone exception (layer 0, holding no energy in the band, selected by the identical rule) is the falsifier against circularity; and the delivery pair's provenance is now stated in full.

## H. Reproduction

Figures regenerate from the banked verdict JSONs via `make figures`; paths and the repo SHA are stamped in each figure footer. The paper builds with `make draft`. The public target `make arxiv` is gated on a provenance lint: it refuses to build while any pending-derivation marker remains in this source, and checks that each results-table row names a resolvable artifact.
