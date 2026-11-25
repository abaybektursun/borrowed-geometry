### LANE 0 — The mechanism itself

**Claim to kill (verbatim):** *No published work identifies a subspace of a pretrained model's weights that fine-tuning systematically avoids, attributes the avoidance to Adam's second-moment normalization, and demonstrates it by an optimizer-swap intervention.*

**VERDICT: NARROWED.**

No paper found holds all three elements. But the claim as written implies more headroom than we have. Each element is separately published, and **two of the three pairwise combinations are published**:

- **(a) alone — a consensus subspace fine-tuning avoids — is published, repeatedly, including with our exact object.** arXiv:2605.16600 measures weight deltas against the eigenbasis of the input-activation covariance, energy-normalizes, and reports anti-alignment with the top activation PCs across six base architectures and three model families. That is our observation, on our object, with our normalization. It contains **zero occurrences of "Adam" or "SGD"** (verified by full-text grep) and explains the pattern by *anisotropic gradient accumulation* instead.
- **(a)+(c), no Adam:** arXiv:2511.08567 reports a model-conditioned avoided subspace consistent across runs and largely invariant to data/recipe, and runs a *causal* intervention (basis scramble) that destroys the bias. Adam appears only in its hyperparameters and reference list.
- **(b)+(c), no directional subspace:** arXiv:2211.09359 states our mechanism sentence verbatim and runs the AdamW↔SGD swap plus a targeted freeze intervention — but at **layer** granularity, not a directional subspace. arXiv:2608.05136 runs a genuine **preconditioner edit** (a one-parameter family interpolating coordinate-wise → shared-scalar preconditioning) and isolates Adam's coordinate anisotropy as the cause of a different implicit bias — but on factored matrix sensing and gauge orbits, not a pretrained model's avoided subspace.

**The sharpened claim (each qualifier names what it excludes):**

> No published work (i) identifies a **directionally defined** subspace — defined by the **input-activation energy of the layer**, not by the weight spectrum, parameter magnitude, or a layer/parameter block *[the "directional" qualifier excludes arXiv:2211.09359, which has (b)+(c) at layer granularity; the "activation-energy" qualifier excludes arXiv:2511.08567, arXiv:2606.07082, arXiv:2606.13657, arXiv:2605.07302, arXiv:2506.00772, all of which define their avoided set by weight spectrum or weight magnitude]* — (ii) that fine-tuning avoids **relative to an energy-matched null** *[this qualifier does **not** save us from arXiv:2605.16600 — see below]*, (iii) **attributes the avoidance to Adam's second-moment normalization** *[excludes arXiv:2605.16600 (anisotropic gradient accumulation), arXiv:2511.08567 (KL leash + model geometry + bf16 precision), arXiv:2605.07302 (pretraining scale)]*, and (iv) **demonstrates it by an optimizer-swap intervention that moves the delta into those directions** *[excludes arXiv:2608.05136 (preconditioner edit, no pretrained avoided subspace), arXiv:2602.07729 (AdamW→SGD swap, no subspace geometry measured), arXiv:2606.30226 (optimizer-dependent Hessian eigenvector dynamics, toy MLPs)]*.

**What we must stop claiming.** Element (a) with our object is prior art (arXiv:2605.16600), and the direction-avoidance framing more broadly is a crowded 2026 cluster (the Zhu et al. off-principal lineage). Our defensible novelty reduces to **(b)+(c): the Adam attribution and the optimizer-swap demonstration**, plus the reader-gain half. Cite arXiv:2605.16600 as the prior observation and position our contribution as *the cause*, not *the phenomenon*.

**Closest paper:** arXiv:2605.16600 — *Where Pretraining writes and Alignment reads: the asymmetry of Transformer weight space*. The single sentence that makes it closest (Abstract / §1, verbatim): *"A finer per-direction diagnostic shows that this elevation is not covariance-proportional: alignment deltas are anti-aligned with the top activation PCs relative to their eigenvalue mass, with above-null RSF surviving because activation covariance is highly spiked."*

**Rounds run: 12 · Queries run: ~107** (≈50 WebSearch, 21 arXiv API metadata searches, 12 Semantic Scholar bulk searches, 11 S2 citation/reference traversals, 13 OpenReview searches) · **New in-lane papers per round: [6, 6, 6, 7, 3, 0, 1, 0, 1, 3, 0, 0]** — dry after rounds 11 and 12 (6 queries each, zero new in-lane).

---

## ⚠ NAMING COLLISION — read before writing another word of the paper

**"Gradient sink" is taken, published, and means something else.**

arXiv:2603.17771, *Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers*, coins the term for **backward-pass gradient concentration at attention-sink tokens** — a token/sequence-position object, not a weight-space object. Verbatim (Abstract): *"Empirically and theoretically, we show that under causal masking, attention sinks can induce pronounced gradient concentration, which we term gradient sinks."* It also does an intervention (V-scale) on backpropagated gradients.

Worse, it lives adjacent to our topic (massive activations), so a reviewer *will* collide the two. If we keep the house term, every use will read as a reference to their object. Recommend renaming before submission. (Verification: FULL-TEXT of abstract; ABSTRACT-ONLY for body.)

---

## Papers

#### 1. Where Pretraining writes and Alignment reads: the asymmetry of Transformer weight space — arXiv:2605.16600 · preprint (2026-05-15) · **NEAR-MISS (missing (b) Adam attribution and (c) optimizer swap)**
*Authors: Valeria Ruscio, Eli-Shaoul Khedouri, Keiran Thompson.*

Problem the paper solves: where in weight space alignment (preference) training accumulates its effect relative to where pretraining does, and why.

What it measures: **object** = weight deltas ΔW of alignment fine-tunes vs their base. **Statistic** = "relative subspace fraction" (RSF) of ΔW in the principal subspace of residual-stream/attention-input activations, plus a per-direction allocation ratio ĉ_i = (‖ΔW q_i‖²/‖ΔW‖_F²)/(λ_i/tr Σ_h). **Nulls** = *isotropic* null (k/d) for the headline RSF result, and an *eigenvalue-mass (energy-matched)* normalization for the per-direction diagnostic. Held out: six base architectures, three model families. **Intervention: yes** — a closed-form rank-1 intervention with matched direction controls, plus a graded contrastive-objective control.

Why it matters to the lane: this is element (a) on our exact object with our exact normalization. It is the reason the verdict is NARROWED and not SURVIVES. It has **no optimizer content whatsoever**, so elements (b) and (c) are untouched, and its proposed cause (gradient-side anisotropy) is a live **rival hypothesis** to Adam that we must beat, not ignore.

**Sign / null check (rule 4):** the two sides do *not* disagree. Against an **isotropic** null this paper reports *elevated* delta mass in the top activation subspace (concentration). Against an **eigenvalue-mass (energy-matched)** null it reports *under*-allocation (anti-alignment). Our claim uses the energy-matched null and so agrees with their ĉ diagnostic, not with their headline RSF. Any writeup must state which null each side used or the two results will look contradictory.

Verbatim quotes with location:
- §1 (Introduction), also Abstract: *"A finer per-direction diagnostic shows that this elevation is not covariance-proportional: alignment deltas are anti-aligned with the top activation PCs relative to their eigenvalue mass, with above-null RSF surviving because activation covariance is highly spiked."*
- §5 / Appendix H.1.1 (per-direction allocation): *"At ℓ* = ⌊2L/3⌋, ĉ_topk ranges from 0.053 to 0.156, indicating anti-alignment with the highest-variance activation directions. Nevertheless, RSF remains above k/d because activation covariance is highly spiked: the top-k directions account for ρ_R = 0.43–0.61 of activation trace."*
- Abstract (their causal account, i.e. the rival to Adam): *"We explain this pattern through anisotropic gradient accumulation: updates to a matrix W are sums of outer products δ_t a_t^⊤, and inherit directional structure from whichever side has concentrated covariance."*
- Full-text grep result (negative evidence, load-bearing): occurrences of `Adam` = 0, `SGD` = 0, `second moment` = 0, `second-moment` = 0, `preconditio` = 0 in the v1 HTML full text.

Verification: **FULL-TEXT** (arxiv.org/html/2605.16600v1, 161,113 chars extracted, keyword counts computed on it).

---

#### 2. The Path Not Taken: RLVR Provably Learns Off the Principals — arXiv:2511.08567 · preprint (2025-11-11), heavily cited (45 citers) · **NEAR-MISS (missing (b) Adam attribution; has (a) and a non-optimizer (c))**

Problem the paper solves: why RLVR appears to modify only a tiny fraction of parameters, and where those modifications land.

What it measures: **object** = weights / update masks of RLVR runs vs base. **Statistic** = overlap ratio of the update mask with a "principal mask" (top-α weights by magnitude of the rank-k SVD reconstruction of W₀), spectral drift, principal-subspace rotation, Jaccard overlap across independent runs. **Null** = random-level overlap. Held out: multiple RLVR variants (GRPO, DAPO, Reinforce++), multiple model families, agentic + RLHF checkpoints. **Intervention: yes, but geometric not optimizer** — loss-preserving orthogonal rotation of O/V and lossless head permutation of Q/K/V/O (Appendix D, "Intervention 1 / Intervention 2").

Why it matters to the lane: it establishes a **consensus avoided subspace across fine-tunes** — element (a) — with a causal intervention. It kills any claim by us that "no one has shown fine-tuning systematically avoids a subspace" or "no one has shown the avoided set is consistent across runs and invariant to data." What it does **not** do is name the optimizer: `Adam` occurs 4× (reference list + hyperparameters), `SGD` 1×, `second moment` 0×.

**Object / sign check (rule 4):** their avoided set is defined by **weight magnitude after low-rank truncation** (a proxy they justify for *high loss curvature*), not by input-activation energy. And their sign for SFT is the **opposite** of ours: §4.2 is titled *"RLVR Avoids Principal Weights, While SFT Targets Them."* Since weight-principal ≠ activation-energy-principal, this is not a contradiction of our claim — but it is the first objection a reviewer will raise, and we must show the two masks are not the same set.

Verbatim quotes with location:
- Abstract: *"for a fixed pretrained model, updates consistently localize to model-preferred parameter regions, remain highly consistent across runs, and are largely invariant to datasets and RL recipes."*
- Abstract: *"Gate II (Model Geometry) steers steps off principal directions into low-curvature, spectrum-preserving subspaces"*
- §4.2: *"Principal weights as a proxy for high-curvature directions. Directly identifying high-curvature directions is computationally prohibitive... Instead, we adopt a powerful proxy from recent work Liu et al. 2025c, principal weights, which is defined as the weights with the largest magnitude after low-rank approximation."*
- §4.3: *"we deliberately 'scramble' the geometry of specific layers in a Qwen3-4B-Base model using orthogonal rotations for O/V layers (Rotate) and head permutations for all Q/K/V/O layers (Permute)... the update overlap collapsed to a random level in the intervened layers, while remaining high in all untouched layers. This provides strong causal evidence that the pretrained model's geometry is the source of the optimization bias."*

Verification: **FULL-TEXT** (arxiv.org/html/2511.08567v1; note the v3 HTML endpoint returns a stub — use v1).

---

#### 3. How to Fine-Tune Vision Models with SGD — arXiv:2211.09359 · ICLR 2023 (OpenReview: https://openreview.net/forum?id=rnFOPhTMB0Y) · **NEAR-MISS (has (b) and (c); missing (a) — its object is a layer, not a directional subspace)**

Problem the paper solves: when and why SGD underperforms AdamW for fine-tuning modern vision backbones, and how to close the gap cheaply.

What it measures: **object** = per-layer gradient norms at pretrained initialization, and ID/OOD accuracy after fine-tuning. **Statistic** = average gradient norm per layer across minibatches; accuracy deltas. **Null** = the other optimizer (matched data/weights). Held out: yes, five benchmarks with OOD splits. **Intervention: yes, two** — (i) the AdamW↔SGD optimizer swap itself, (ii) "SGD (freeze-embed)", freezing the embedding layer, which recovers most of AdamW's advantage.

Why it matters to the lane: this is the **oldest and cleanest published statement of our mechanism**, plus the optimizer-swap intervention. It removes any claim of novelty for the *mechanism sentence* on its own. What it does not have is a directional subspace: its "avoided" object is the first embedding layer, identified by layer-level gradient magnitude. Our differentiation must be that we localize the avoidance to *directions inside* a weight matrix, defined by activation geometry, and that the effect is a consensus across many fine-tunes of one base.

Verbatim quotes with location:
- §1 (Introduction): *"A key difference between AdamW and SGD, is that AdamW normalizes the gradient update of each parameter using an estimate of their second moments. Thus, parameters with consistently high gradients will change less when using AdamW than with SGD."*
- §3.2 ("Examining layer gradients"): *"A key operational difference between AdamW and SGD is that AdamW divides the gradient update for each parameter by a weighted running average of its second moments. So parameters with consistently high gradients will change less when using AdamW than with SGD. This suggests examining the gradients across different components of the neural network (at pretrained initialization)—if they vary a lot, then AdamW and SGD will behave very differently."*
- §1: *"We find that for the models where AdamW significantly outperforms SGD, the gradients at pretrained initialization of the first 'embedding' layer are much larger than the gradients of the other layers."*

Verification: **FULL-TEXT** (arxiv.org/html/2211.09359, 94,773 chars extracted; `subspace` = 0 occurrences, confirming the absence of element (a)).

---

#### 4. The Loss Does Not See the Basis, but Adam Does — arXiv:2608.05136 · preprint (2026-08) · **NEAR-MISS (has (b) and a preconditioner-edit (c); missing (a) — no pretrained-model avoided subspace)**

Problem the paper solves: why gradient descent on a factored model W = UV^⊤ is implicitly biased toward low rank while Adam from the same init is not.

What it measures: **object** = update rules and the solutions they select (recovery error against a planted ground truth on underdetermined matrix sensing; per-head invariants W_Q^⊤W_K in transformers). **Statistic** = recovery error, relative Frobenius distance between gauge-equivalent runs, effective rank. **Null** = gauge-equivalent re-parameterizations of the same loss (an unusually strong control). **Intervention: yes, a preconditioner edit** — "A one-parameter family from coordinate-wise to shared-scalar preconditioning restores the bias monotonically, isolating anisotropy as the cause."

Why it matters to the lane: this is the strongest published instance of *"Adam's coordinate-wise second-moment anisotropy causally determines which directions the weights move, shown by editing the preconditioner."* It does not study a pretrained model's avoided subspace, so element (a) is absent — but it means our preconditioner-edit control, if we run one, is a *replication in a new setting*, not a new idea. Cite it or a reviewer will.

Verbatim quotes with location (Abstract):
- *"Gradient descent, momentum, 'shared-scalar' Adam, Muon, and Shampoo satisfy it. Adam, RMSProp, and the other coordinate-wise methods do not."*
- *"A one-parameter family from coordinate-wise to shared-scalar preconditioning restores the bias monotonically, isolating anisotropy as the cause."*
- *"In transformers, Adam separates two gauge-equivalent initializations at the first step, where the equivariant optimizers stay at float precision, and ends with the per-head invariants W_Q^⊤W_K 56% apart in relative Frobenius distance, a gap no per-head rotation can close."*

Verification: **ABSTRACT-ONLY.** Tag not upgraded.

---

#### 5. Pretraining Induces a Reusable Spectral Basis for Downstream Task Adaptation — arXiv:2605.07302 · preprint (2026-05-08) · **NEAR-MISS (has (a); missing (b) and (c); offers a rival cause)**

Problem the paper solves: not which directions fine-tuning uses, but *why certain directions remain unexplored* — explicitly our question, asked in our words.

What it measures: **object** = SVD of pretrained vs fine-tuned weight matrices. **Statistic** = singular-vector alignment (|u_i^pt · u_i^ft|) by rank, across tasks. **Null** = none stated beyond rank-dependence and a constructed failure case (Appendix E) where transfer compatibility is deliberately destroyed. Held out: vision, language, EEG, fMRI models; FFN and attention projections. **Intervention:** exploitative only — they freeze the singular vectors and train coefficients (a PEFT method), which is not an intervention that *moves* the avoided set.

Why it matters to the lane: it independently establishes element (a) at the level of the weight spectrum, across four modalities, and it **explicitly assigns the cause to pretraining rather than to optimization** — a second live rival hypothesis to ours, and one stated adversarially against the optimizer account. Their §4 "swap the top-30 singular vectors between differently fine-tuned models, performance does not degrade" result is a strong consensus-subspace demonstration.

Verbatim quotes with location:
- Abstract: *"Prior work has focused on characterizing this optimization subspace, but largely ignored the complementary question: why do certain directions remain unexplored during finetuning?"*
- Abstract: *"the leading singular vectors of pretrained weight matrices remain highly stable under finetuning and are shared across unrelated downstream tasks, revealing that pretraining establishes a reusable spectral coordinate system."*
- §2 (Related work) — the rival cause, verbatim: *"Our work addresses this gap by systematically characterizing the spectral stability of pretrained weights and tracing its origin to the pretraining process itself."*
- §4: *"even when swapping the top 30 singular vectors, overall performance does not significantly degrade and sometimes even improves."*
- §1 (against the optimizer account): *"the low-dimensional structure of finetuning reflects this inherited geometry rather than an accidental byproduct of optimization."*

Verification: **FULL-TEXT** (arxiv.org/html/2605.07302v1, 95,279 chars extracted; `SGD` = 0, `second moment` = 0, `activation` = 0, `preconditio` = 0; all 6 `Adam`/`AdamW` occurrences are hyperparameter listings, inspected individually).

---

#### 6. On the Geometry of On-Policy Distillation — arXiv:2606.07082 · preprint (2026-06) · **NEAR-MISS (has (a); missing (b) and (c))**

Problem the paper solves: where on-policy distillation sits, in parameter space, between SFT and RLVR.

What it measures: **object** = cumulative parameter updates. **Statistic** = a suite of parameter-space diagnostics — fraction of weights touched, overlap with principal directions, cumulative-update rank. **Null** = the comparison regimes (SFT, RLVR) rather than a randomized null. **Intervention: yes** — constraining training to the update subspace formed early, plus token-sparsification and off-policy rollout controls.

Why it matters to the lane: extends the off-principal avoidance finding to a third training regime and adds "subspace locking." Reinforces that the *phenomenon* half of our story is crowded. No optimizer attribution.

Verbatim quote (Abstract): *"A suite of parameter-space diagnostics consistently places OPD in a relaxed off-principal regime: compared with SFT, its updates affect fewer weights and avoid principal directions more strongly, while compared with RLVR, they remain less tightly constrained."*

Verification: **ABSTRACT-ONLY.**

---

#### 7. Dense Supervision, Sparse Updates: On the Sparsity and Geometry of On-Policy Distillation — arXiv:2606.13657 · preprint (2026-06) · **NEAR-MISS (has (a); missing (b) and (c))**

Problem the paper solves: how the OPD training regime shapes weight-space structure.

What it measures: **object** = OPD parameter updates across language and vision-language model pairs. **Statistic** = coordinate sparsity, per-matrix rank/spectral concentration, overlap of the visible support with the source's principal structure and with low-magnitude source coordinates. **Null** = not an explicit randomized null; comparisons are to the source model's own structure. **Intervention: yes** — masked training on the discovered subnetwork.

Why it matters to the lane: an independent, second-team confirmation that updates avoid the source's principal coordinates. Same object caveat as #2 (weight magnitude/principal structure, not activation energy). No optimizer content.

Verbatim quote (Abstract): *"Their visible supports avoid coordinates emphasized by the source's principal structure and favor low-magnitude source coordinates, while the source singular-value spectra change little."*

Verification: **ABSTRACT-ONLY.**

---

#### 8. Fora: From Weight-Space to Function-Space Protection in Capability-Preserving Fine-Tuning — arXiv:2606.31092 · preprint (2026-06-30), code at github.com/zrui239/FORA · **SIBLING**

Problem the paper solves: how to fine-tune without eroding an existing capability, by protecting the *activation* directions that capability uses rather than weight-space proxies.

What it measures: **object** = a constructed update ΔW = P_U M P_Q + U₂D_δV₂^⊤. **Statistic** = preservation vs new-task accuracy. **Null** = a controlled ablation that swaps the projection source (capability-derived vs weight-derived directions) — a genuinely well-designed control. Held out: yes (COGS, GSM8K, translation, math on Qwen3-1.7B). **Intervention: yes** (the method itself is a projection).

Why it matters to the lane: FORA **estimates per-layer principal directions Q of the input-activation covariance** — our exact object — and then *imposes* avoidance of them by construction, finding that this preserves capability better than weight-derived projection. Two implications: (i) the object and its practical value are already in the literature; (ii) FORA is evidence *for* the "low reader gain / capability lives in high-activation-energy directions" half of our story, and simultaneously the strongest existing evidence that the field believes fine-tuning does *not* naturally avoid them (else the method would be unnecessary). Their framing sentence is worth quoting against us.

Verbatim quote (Abstract): *"Existing remedies protect through proxies such as parameter distances, importance penalties, output matching, or dominant singular directions of the weights, but none directly asks which activation directions the preserved capability relies on."*

Verification: **ABSTRACT-ONLY.**

---

#### 9. Does the Adam Optimizer Exacerbate Catastrophic Forgetting? — arXiv:2102.07686 · preprint (2021) · **SIBLING — and a sign tension we must address**

Problem the paper solves: whether the choice of gradient-based optimizer changes how much a network forgets, and whether forgetting metrics are even comparable.

What it measures: **object** = task performance over sequential/interleaved tasks (RL and supervised testbeds). **Statistic** = four existing forgetting metrics (retention, relearning, pairwise interference, …). **Null** = cross-optimizer comparison; no weight-space null. **Intervention: yes** — the optimizer swap, across several optimizers.

Why it matters to the lane: it is the canonical published optimizer-swap-vs-forgetting result, and its **sign runs against the naive reading of our story**. If Adam is what keeps deltas out of the high-energy, capability-carrying directions, the naive prediction is *Adam forgets less*. This paper reports the opposite in its testbeds. We must either show the quantities differ (activation-energy avoidance ≠ less forgetting) or explain the discrepancy — a reviewer will find this paper.

Verbatim quote (Abstract): *"provide evidence that the choice of which modern gradient-based optimization algorithm is used to train an ANN has a significant impact on the amount of catastrophic forgetting and show that-surprisingly-in many instances classical algorithms such as vanilla SGD experience less catastrophic forgetting than the more modern algorithms such as Adam."*

Verification: **ABSTRACT-ONLY.**

---

#### 10. Adaptive Gradient Methods at the Edge of Stability — arXiv:2207.14484 · preprint (2022) · **SIBLING — second sign tension**

What it measures: **object** = sharpness (raw and preconditioned) along the training trajectory. **Statistic** = preconditioned vs raw sharpness. **Intervention:** adaptive vs non-adaptive optimizer comparison.

Why it matters to the lane: it reports that Adam's adaptivity lets training **enter** high-curvature regions that non-adaptive methods are blocked from. Framed loosely, that is the opposite of "Adam keeps the weights out of the loud directions." The quantities differ (raw loss curvature vs input-activation energy), but the framing collision is real and must be pre-empted in the writeup, with a statement of which quantity each side measures.

Verbatim quote (from the paper's summary of its own finding, as surfaced): *"adaptive gradient methods... can enter high-curvature regions of parameter space via their ability to adapt the preconditioner"* — **UNVERIFIED at this exact wording**; treat the paper's *claim* as established but re-quote from the PDF before citing.

Verification: **UNVERIFIED** (abstract not fetched in full; wording above came from a search-engine summary, not the paper).

---

#### 11. Understanding Adam Requires Better Rotation Dependent Assumptions — arXiv:2410.19964 · NeurIPS 2025 (OpenReview: https://openreview.net/forum?id=KD4wgunbhO) · **SIBLING (element (b) precedent)**

What it measures: **object** = Adam's training performance under random and structured rotations of the parameter space. **Statistic** = degradation under rotation; orthogonality of the update as a candidate explanatory quantity. **Intervention: yes** — the rotation itself, applied to the parameter basis.

Why it matters to the lane: it establishes, with a basis intervention, that **Adam is basis-dependent and reads a preferred coordinate frame**. That is the general form of our claimed mechanism. Our specific contribution would be identifying *which* frame matters for fine-tuning (the activation-covariance eigenbasis) — not the fact of basis dependence.

Verbatim quote: **UNVERIFIED** — abstract paraphrased from search results only; fetch before quoting.

Verification: **UNVERIFIED.**

---

#### 12. Systematic Outliers in Large Language Models — arXiv:2502.06415 · ICLR 2025 (OpenReview: https://openreview.net/forum?id=rLX7Vyyzus) · **SIBLING**

What it measures: **object** = activation outliers, weight outliers, attention outliers, in pretrained *and* fine-tuned checkpoints. **Statistic** = outlier magnitude/location distributions. **Null** = none. **Intervention:** none for the fine-tuning claim.

Why it matters to the lane: it is the published, citable observation that the high-energy activation structure of a base model **survives fine-tuning essentially untouched** — the activation-side shadow of our weight-side claim. Useful supporting citation; not a scoop (no weight-delta geometry, no optimizer).

Verbatim quote with location (Appendix A.2 "Fine-tuned LLMs", bullet "Persistence of Outliers"): *"Systematic outliers persist after fine-tuning, with their magnitudes and distributions largely unchanged from the corresponding pretrained models."* and *"Instruction fine-tuning does not significantly alter the structural patterns of systematic outliers."*

Verification: **FULL-TEXT** (arxiv.org/html/2502.06415v2).

---

#### 13. Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs — arXiv:2602.07729 (known prior) · preprint (2026-02) · **SIBLING (has the swap, lacks the geometry)**

What it measures: **object** = RLVR performance and update sparsity under AdamW / RMSProp / SGD+momentum / SGD. **Statistic** = accuracy, fraction of parameters updated, distribution of √v and of the effective per-parameter learning rate η/(√v+ε). **Intervention: yes** — a clean *component-wise* ablation of AdamW (drop first moment → RMSProp; drop second moment → SGD+momentum; drop both → SGD).

Why it matters to the lane: it is the closest thing to our optimizer-swap design, on LLMs, at scale — but it never measures **where** the updates go geometrically after the swap. It reports the sparsity, not the subspace. That gap is precisely our opening: run their swap, then measure the activation-energy allocation.

Verbatim quotes with location:
- §3: *"SFT exhibits approximately 22× higher standard deviation in √v compared to RLVR (σ_SFT = 5.11×10⁻⁶ vs. σ_RL = 2.29×10⁻⁷)."*
- Abstract: *"SGD updates fewer than 0.02% of parameters without any explicit sparsity regularization, revealing that effective RL fine-tuning operates in a surprisingly low-dimensional subspace."*
- §4.1: *"Despite AdamW's nominal learning rate of 10⁻⁶, the effective rates span 10⁻¹ to 10², with the bulk concentrated between 10⁰ and 10¹."*

Verification: **FULL-TEXT** (arxiv.org/html/2602.07729v2, 73,065 chars; `activation` = 1 occurrence, `eigen` = 1, both in related work — confirming no geometric measurement).

---

#### 14. Characterizing Optimizer-Dependent Training Dynamics Through Hessian Eigenvector Displacement and Localization — arXiv:2606.30226 · preprint (2026-06) · **SIBLING**

What it measures: **object** = leading Hessian eigenvectors over training. **Statistic** = eigenvector displacement + inverse participation ratio. **Null** = an architecture-induced random Hessian null model (a good control). **Intervention:** SGD vs Adam comparison. Scale: MLPs on a classification problem.

Why it matters to the lane: closest published "optimizer swap changes which directions are stable" result — but the directions are Hessian eigenvectors during *training from scratch* on toy MLPs, and the reported sign is again inverted relative to a naive reading of ours.

Verbatim quote (Abstract): *"SGD leads to progressively more stable leading curvature directions, while Adam exhibits substantially stronger reorganization of eigenvectors throughout training."*

Verification: **ABSTRACT-ONLY.**

---

#### 15. Dead-Direction Conditioners: Gauge-Equivariant Preconditioning for Deep Networks — arXiv:2606.29176 · preprint (2026-06) · **SIBLING**

What it measures: **object** = the optimizer's trajectory relative to the loss's symmetry quotient. **Intervention: yes, a preconditioner construction** (DDC lifts Adam or Muon into a G-equivariant optimizer).

Why it matters to the lane: another published "Adam's per-coordinate preconditioner drags the trajectory somewhere the loss does not care about, and editing the preconditioner fixes it" result — reinforcing that the *preconditioner-edit intervention design* is established practice, not novel. Also note it reads a diagnostic it calls the "dead-direction rate," another term collision to avoid.

Verbatim quote (Abstract): *"Adam's per-coordinate preconditioner drifts along each symmetry orbit, which pulls the trajectory off the symmetry quotient where the optimization lives and blurs the singular-learning rate the quotient makes readable."*

Verification: **ABSTRACT-ONLY.**

---

#### 16. Parameter Efficient Fine-tuning via Explained Variance Adaptation (EVA) — arXiv:2410.07170 · NeurIPS 2025 (OpenReview: https://openreview.net/forum?id=movsqor65f) · **SIBLING — the field's opposite prior, worth citing against ourselves**

What it measures: **object** = LoRA initialization. **Statistic** = incremental SVD of minibatch activation vectors; explained activation variance per rank. **Intervention:** the initialization scheme.

Why it matters to the lane: EVA deliberately initializes adapters **in the top activation-variance directions**, on the stated theory that those directions maximize the gradient signal. That is the field's default assumption, and it is the inverse of our finding. It is the single best "here is what everyone assumed" citation, and also a hazard: if EVA works, the top activation-variance directions are *useful* to move — which our result says Adam declines to do. Reconciling those is load-bearing.

Verbatim quote: **UNVERIFIED** — the "maximizes the expected gradient signal" phrasing came from a search summary; fetch the paper before quoting.

Verification: **UNVERIFIED.**

---

#### 17. Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers — arXiv:2603.17771 · preprint (2026-03) · **WRONG-OBJECT (but see the naming-collision warning above)**

What it measures: **object** = backward-pass gradient magnitude at token positions; massive activations. **Intervention: yes** — "V-scale," a modification of backpropagated gradients on the value path, which preserves attention sinks while suppressing massive activations.

Why it matters to the lane: not a weight-space avoidance result at all. Recorded here (a) so the next agent does not re-find it, and (b) because it owns the term "gradient sink" in print.

Verbatim quote (Abstract): *"under causal masking, attention sinks can induce pronounced gradient concentration, which we term gradient sinks."*

Verification: **ABSTRACT-ONLY.**

---

#### 18. Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models — arXiv:2402.19449 · NeurIPS 2024 (OpenReview: https://openreview.net/forum?id=msW3fL8J1D) · **SIBLING**

The canonical mechanistic account of the Adam–SGD gap in language models (heavy-tailed class imbalance; GD is slow on infrequent classes, Adam/sign methods are not). Reviewers will expect this and arXiv:2606.14259 (*Beyond a Single Explanation of the Adam–SGD Gap*, which finds no single factor explains the gap and reports a batch-size crossover) as the standard citations for "why Adam behaves differently from SGD." Neither concerns a fine-tune-avoided weight subspace.

Verification: **ABSTRACT-ONLY** for both.

---

#### 19. Short rows — SIBLING, adjacent, cite-if-asked

- **arXiv:2605.10468 — Can Muon Fine-tune Adam-Pretrained Models?** (known prior). Optimizer-mismatch fine-tuning: switching Adam→Muon degrades performance, disruption scales with update strength, LoRA mitigates. Has the optimizer swap and an implicit-bias framing (max-norm vs spectral-norm margin); no measurement of an avoided activation-energy subspace. ABSTRACT-ONLY.
- **arXiv:2607.19331 — ISO: An RLVR-Native Optimization Stack.** Direct follow-up to #2 by the same group; introduces "spectral inheritance" and an ISO-Optimizer that applies AdamW or Muon to *frame* variables with the base spectra held fixed. The nearest published thing to "engineer around the avoided subspace." ABSTRACT-ONLY.
- **arXiv:2605.12492 — Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation.** Optimizer that updates via left/right orthogonal transforms, preserving singular values by construction. ABSTRACT-ONLY.
- **arXiv:2605.07067 — PolarAdamW.** Explicitly separates spectral control from gauge-equivariance and proves AdamW's coordinatewise step is basis-dependent. Supporting citation for element (b). ABSTRACT-ONLY.
- **arXiv:2309.00079 — On the Implicit Bias of Adam.** Backward-error analysis; Adam/RMSProp implicit regularization depends on hyperparameters and training stage, penalizing (or impeding) a perturbed one-norm of loss gradients. Theory-side element (b). ABSTRACT-ONLY.
- **arXiv:2605.04269 — Adapt or Forget: Provable Tradeoffs Between Adam and SGD in Nonstationary Optimization.** Theory only; identifies a drift regime where vanilla SGD attains a smaller tracking floor than Adam. ABSTRACT-ONLY.
- **arXiv:2506.00772 — LIFT.** Source of the "principal weights" definition used by #2; argues SFT should *target* those weights. ABSTRACT-ONLY.
- **arXiv:2505.14742 — Quaff (Outlier Spatial Stability Hypothesis).** Activation outlier channels hold stable positions across fine-tuning iterations. Activation-side support, quantization framing. ABSTRACT-ONLY.
- **arXiv:2508.00161 — Watch the Weights.** Principal directions of the weight *difference* encode capabilities introduced by fine-tuning — the complement of our object (what deltas *do* span, not what they avoid). ABSTRACT-ONLY.
- **arXiv:2512.05117 — The Universal Weight Subspace Hypothesis** (known prior) and **arXiv:2606.18024 — Catastrophic Forgetting is Low-Rank** (known prior): both concern shared/low-rank structure of what fine-tunes *contain*, not what they avoid, and neither names the optimizer.

#### 20. WRONG-OBJECT — recorded so the next agent does not re-find them

- arXiv:2512.05489 *Beyond Adam: Disentangling Optimizer Effects in the Fine-Tuning of Atomistic Foundation Models* — benchmarks 7 optimizers for MLIP fine-tuning; curvature conditioning and PES smoothness, no weight subspace.
- arXiv:2605.17787 *Revisiting the Adam-SGD Gap in LLM Pre-Training* — pretraining, learning-rate magnitudes, not fine-tune geometry.
- arXiv:2606.09658 *Muon Learns More Robust and Transferable Features than Adam* — feature robustness/effective rank, not an avoided subspace.
- arXiv:2502.05790 *Breaking the Frozen Subspace* — "frozen subspace" is the low-rank *optimizer projection* in GaLore-style pretraining, not weights fine-tuning avoids.
- arXiv:2605.27662 *How the Optimizer Shapes Learned Solutions in Equivariant Neural Networks* — equivariant nets, learned solution structure.
- arXiv:2606.30384, arXiv:2607.16821, arXiv:2606.18521, arXiv:2603.12228, arXiv:2607.09287, arXiv:2606.31813, arXiv:2601.09361 — training-dynamics scalars, pairwise task-adaptation fragility, RLVR merging, expert density around pretrained weights, activation-aware sparse fine-tuning, RLVR-native LoRA init: adjacent 2026 weight-space work, none with the three-element conjunction.
- arXiv:2509.21413 (null-space filtering for merging), arXiv:2505.14185 (safety subspaces), arXiv:2505.11235 (PSOFT), arXiv:2605.11872 (LOFT), arXiv:2603.21584 (SSAM) — "null space" / "principal subspace" here are *method-imposed* constraints for merging or PEFT, the misreading hazard flagged in the brief. Not observations of spontaneous avoidance.
- arXiv:2401.14069 *Neural Sinkhorn Gradient Flow* — pure keyword collision on "sink."

---

## Reported failures

- **arXiv API (export.arxiv.org) returned HTTP 429 for ~4 minutes** mid-session (verified with `curl -v`: `HTTP/2 429`, `x-cache: MISS`). Six batch `id_list` verification calls returned 0 bytes during that window. Worked around by resolving titles from `https://arxiv.org/abs/<id>` HTML instead; **every ID in this file was resolved to a matching title by that route** and the resolution output is reproducible with the loop in the session log.
- **arxiv.org/html/2511.08567v3 and /2603.17771 and /2211.09359v3 return a 7,715-byte stub** (no full text). For 2511.08567 the v1 endpoint (549,250 bytes) has the full text and was used. For arXiv:2211.09359 the un-versioned `/html/2211.09359` endpoint worked (517,888 bytes).
- **Semantic Scholar relevance-search endpoint (`/paper/search`) returned HTTP 429** on all 5 attempts (`{"message": "Too Many Requests..."}`). Fell back to `/paper/search/bulk` (works, but matches titles/abstracts only, which is why its recall was poor — e.g. `"fine-tuning" + "activation energy" + directions` returned a *sodalite mineralogy* paper).
- **WebSearch budget exhausted at 200/200 calls** during round 11. The final two rounds (11, 12) were run entirely on arXiv API, Semantic Scholar bulk, and OpenReview. Four planned round-11 web queries could not be run; they are listed below under queries-not-run.
- **arXiv:2605.16600 has 0 citers in Semantic Scholar** — it is too new for citation-graph traversal to help. Its 44 *references* were traversed instead (listed in session log): they contain **no** optimizer-mechanism paper, no Adam analysis, and no SGD paper. That is negative evidence worth keeping: the nearest prior on our object never considered the optimizer as a cause.
- **Could not verify from the paper's own text** (tagged UNVERIFIED, must be fetched before any citation): arXiv:2207.14484, arXiv:2410.19964, arXiv:2410.07170, arXiv:2608.05136 (abstract from arXiv listing only), arXiv:2606.29176, arXiv:2606.07082, arXiv:2606.13657.
- **Sources in the brief that I could not productively search:** Google Scholar (no API access from this environment; the WebSearch proxy surfaced workshop/thesis material only incidentally) and lab blogs beyond transformer-circuits.pub. Anthropic / OpenAI / GDM / FAIR / AI2 / Physical Intelligence / Moonshot blogs and Alignment Forum / LessWrong were probed only via two WebSearch queries each and returned nothing in-lane; **this is a genuine coverage gap** — a follow-up agent with web budget should sweep them directly.
- **No paper was found that exists only on OpenReview and is in-lane.** All in-lane OpenReview hits resolved to arXiv preprints. The OpenReview `notes/search` API is dominated by *Official_Review* notes; `source=forum` was required to see submissions, and that filter was applied to the last 9 of 13 OpenReview queries. The first 4 OpenReview queries returned mostly review notes and were re-run with the filter.

---

## Queries that returned nothing (full list)

Every query below was run and produced **no new in-lane paper**. Empty-result queries are marked `[0 results]`; the rest returned only out-of-lane or already-known material.

**arXiv API (metadata search):**
1. `all:"avoided subspace" AND all:fine-tuning` [0 results]
2. `abs:"do not move" AND abs:Adam AND abs:weights` [0 results]
3. `abs:"second moment" AND abs:"fine-tuning" AND abs:"subspace"` — 2 hits, both LoRA-federated/LoFT, out of lane
4. `abs:"weight update" AND abs:"input covariance" AND abs:"principal"` [0 results]
5. `abs:"task vectors" AND abs:"activation" AND abs:"orthogonal" AND abs:"pretrained"` [0 results]
6. `abs:"gradient" AND abs:"sink" AND abs:"weight"` — 9 hits, all physics/astronomy/graph-theory (see the Sinkhorn/Tesla-valve collisions)
7. `abs:Adam AND abs:"weight update" AND abs:"directions" AND abs:"pretrained"` [0 results]
8. `abs:"adaptive optimizer" AND abs:"subspace" AND abs:"fine-tuning" AND abs:"pretrained"` [0 results]
9. `abs:"attention sink" AND abs:"weight update"` [0 results]
10. `abs:"input covariance" AND abs:"fine-tuning" AND abs:"weight"` [0 results]
11. `abs:"weight delta" AND abs:"activation" AND abs:"subspace"` — 1 hit: arXiv:2605.16600 only (already known)
12. `abs:"optimizer" AND abs:"determines" AND abs:"where" AND abs:"updates"` — 15 hits, 1 in-lane (arXiv:2608.05136), rest antenna design / coded multicast / ant colony
13. `abs:"second moment" AND abs:"outlier" AND abs:"transformer"` — 6 hits, all quantization / random-matrix theory
14. `abs:"effective learning rate" AND abs:"coordinate" AND abs:"fine-tuning" AND abs:"pretrained"` [0 results]
15. `abs:"weight change" AND abs:"optimizer" AND abs:"directions" AND abs:"fine-tuning"` — 1 hit, VLA seed-lottery, out of lane
16. `abs:"stiff" AND abs:"directions" AND abs:"weights" AND abs:"training"` — 3 hits, all PDE/physics-informed
17. `abs:"unchanged" AND abs:"directions" AND abs:"fine-tuning" AND abs:"weight"` — 3 hits, all out of lane
18. `abs:"conserved" AND abs:"subspace" AND abs:"fine-tuning"` — 3 hits (CoRA, quantum illumination, model tampering), out of lane
19. `abs:"optimization bias" AND abs:"fine-tuning" AND abs:"weight space"` — 1 hit: arXiv:2511.08567 only (already known)
20. `abs:"massive activations" AND abs:"fine-tuning"` — 4 hits, all already known or quantization/RoPE
21. `abs:"off-principal" AND abs:updates` — 4 hits, all already known (the Zhu et al. cluster)

**Semantic Scholar bulk (title/abstract boolean):**
22. `"fine-tuning" + "activation energy" + directions` — 1 hit: a **photochromic sodalite mineralogy paper**. Recorded as proof the phrase "activation energy" is owned by chemistry in this index.
23. `(Adam | AdamW) + "second moment" + "fine-tuning" + subspace` [0 results]
24. `"weight update" + "avoid*" + "high-variance" + directions` — 1 hit, feedback-alignment paper, out of lane
25. `"optimizer" + "which directions" + "weight" + "fine-tuning"` [0 results]
26. `"sink" + "weight space" + "gradient" + "fine-tuning"` [0 results]
27. `"weight updates" + "activation covariance" + "eigen*"` [0 results]
28. `"gradient" + "large" + "update" + "small" + "Adam" + "subspace" + "language model"` [0 results]
29. `"consensus" + "task vectors" + "subspace" + "avoid*"` [0 results]
30. `("frozen" | "unmoved" | "dormant" | "inert") + "directions" + "fine-tuning" + "weight"` — 15 hits, all LoRA-variant or biomedical, zero in-lane
31. `"optimizer" + ("second moment" | "preconditioner") + "fine-tuning" + ("subspace" | "directions") + "pretrained"` — 2 hits, quantization and Krylov preconditioning, out of lane
32. `"fine-tuning" + "avoid*" + ("principal directions" | "principal components") + weight` — 3 hits, 1 already known (arXiv:2606.07082)
33. `"massive activations" + "fine-tuning" + "weight"` — 1 hit (House of Cards), out of lane

**Semantic Scholar relevance search — all 5 returned HTTP 429, no results:**
34. `fine-tuning avoids high activation energy directions weight update`
35. `which directions do weight updates avoid during fine-tuning Adam`
36. `Adam second moment normalization suppresses weight movement dominant directions`
37. `optimizer determines subspace of fine-tuning weight update SGD Adam comparison`
38. `frozen subspace weights not updated fine-tuning language model`

**OpenReview (`notes/search`):**
39. `fine-tuning avoids directions Adam second moment` — returns Adam-variant optimizer papers only
40. `which weight directions fine-tuning does not update` — [0 results with `source=forum`]
41. `Adam preconditioner suppresses updates high gradient directions` — Shampoo/SOAP/preconditioner-diagonalization papers only
42. `shared subspace fine-tuning updates avoid activation directions` — memory-efficient PEFT papers only
43. `weight update orthogonal to dominant input activation directions` — [0 results]
44. `gradient sink weight space avoided subspace fine-tuning` — gradient-*subspace-tracking* papers (GaLore lineage), a keyword trap
45. `off-principal updates optimizer causes bias Adam` — Adam-variant optimizer papers only
46. `second moment normalization causes weights not to move` — [0 results]
47. `activation energy directions weight delta avoid` — quantization ("Delta Weight", "AWQ") and an antibody ΔΔG predictor

**WebSearch queries that produced no new in-lane paper** (the mandated 12 are marked ★; ★ queries that *did* produce in-lane papers are not listed here):
48. ★`fine-tuning updates avoid high-variance input directions pretrained transformer` — returned only EVA/LoRA methods that *seek* high-variance directions
49. ★`adaptive optimizer effective learning rate per coordinate large gradient small update subspace` — textbook/blog explanations only
50. ★`"sign descent" fine-tuning pretrained weights input covariance principal directions` — PEFT methods only
51. ★`deleting high-energy activation directions costs less than random energy-matched control` — refusal-direction ablation papers; the energy-matched-control *design* is common, the *finding* is not
52. `"low reader gain" OR "weakly read" activation directions high energy next layer transformer` — RF power transistors, SiPM arrays, piezoelectric transformers. Zero ML hits. The phrase does not exist in the literature.
53. `"dormant" OR "inert" OR "stiff" weight directions large language model fine-tuning adaptive optimizer`
54. `alignmentforum OR lesswrong fine-tuning weight changes avoid directions Adam optimizer second moment interpretability`
55. `transformer-circuits.pub OR anthropic weight diff fine-tuning directions not changed optimizer`
56. `github repo measuring weight delta alignment with activation covariance eigenvectors fine-tuned LLM` — the only real hit was arXiv:2605.16600 itself
57. `fine-tuning conserves the top principal components of layer inputs across model scales 7B 72B weight change`
58. `"conserved subspace" OR "shared null space" task vectors many fine-tunes same base model weight space`
59. `signSGD fine-tuning pretrained model which weight directions move ell-infinity geometry empirical`
60. `energy-matched random direction control ablation activation subspace deletion cost transformer layer`
61. `why weights barely move where gradients are largest adaptive optimizer language model empirical study`
62. `ICLR 2026 submission fine-tuning updates avoid high activation variance directions optimizer causes it` — explicitly returned "unable to find a specific submission that discusses avoiding high activation variance directions"
63. `Adam second moment explains why fine-tuning updates are sparse and localized pretrained model`
64. `continual learning optimizer swap shows Adam protects pretrained directions SGD destroys them weight geometry` — explicitly returned "unable to find a specific research paper that exactly matches"
65. `"what fine-tuning refuses to change" OR "directions fine-tuning never touches" pretrained model study`
66. `does the optimizer determine where fine-tuning updates land weight space Adam versus SGD subspace overlap experiment` — explicitly returned "the search results don't contain a specific study directly testing whether Adam and SGD place fine-tuning updates in different subspaces"
67. `"gradient sink" weight space neural network term` — surfaced only arXiv:2603.17771 (different meaning) and a Sloan bathroom-sink product page

**Queries planned for round 11 but NOT RUN (WebSearch budget exhausted) — a follow-up agent should run these:**
68. `Adam second moment large in coordinates reading high-variance activation channels transformer outlier dimensions`
69. `effective learning rate per coordinate correlates with input activation magnitude outlier channels LLM training`
70. `Adam preconditioner preserves pretrained features intervention swap optimizer weight change direction analysis 2026`
71. `weight update anisotropy explained by optimizer not gradient fine-tuning transformer control experiment`
