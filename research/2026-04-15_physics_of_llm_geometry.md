# Physics of LLM Geometry — Theoretical Foundations

**Status**: literature synthesis + predictions for experimental program
**Date**: 2026-04-15
**Author**: research session with Claude Opus 4.6
**Scope**: map the physics-ML theoretical landscape onto our core question — is LLM geometry a general-purpose computation substrate?

---

## Core Research Question

> Can the geometry learned by spending $100M+ on next-token prediction be repurposed as a **general computation substrate** for arbitrary tasks — not just language?

The NTM experiments were the first probe. A7 (frozen Gemma, no NTM, linear decoder) matching full NTM on both copy and assoc_recall confirms: **the geometry alone computes**. The NTM was vestigial scaffolding.

This document maps 8 theoretical frameworks onto our question, extracts testable predictions, and identifies the two failure modes we should probe hardest.

---

## Framework 1: Effective Field Theory of Neural Networks

**Source**: Roberts, Yaida & Hanin — *The Principles of Deep Learning Theory* (arXiv 2106.10165, Cambridge 2022)

**Core claim**: Finite-width networks follow near-Gaussian distributions with 1/width corrections. Depth-to-width ratio is the effective coupling constant. Networks fall into universality classes determined by activation function, not by task or data.

**Prediction for our question**: **Mildly optimistic**. If universality classes are architecture-determined (not data-determined), then a trained network's representational structure is partly an architectural property. Frozen slices should behave similarly regardless of downstream task — which is roughly what N=1 matching N=128 already shows.

**Limitation**: Theory is perturbative around the GP limit. A 60-layer, 31B-param model is deep in the non-Gaussian regime. The qualitative prediction (universality) may hold even where the quantitative expansion breaks down, but this is faith, not proof.

**Testable**: If architecture determines universality class, frozen Gemma slices should produce similar activation statistics across qualitatively different tasks (copy, assoc_recall, sorting, arithmetic). Measure per-layer activation distributions.

---

## Framework 2: Geometric Deep Learning — The Erlangen Programme

**Source**: Bronstein, Bruna, Cohen & Velickovic — *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges* (arXiv 2104.13478, 2021)

**Core claim**: All major architectures are unified by their symmetry group. CNNs implement translation equivariance (vision-specific). GNNs implement graph symmetry. Transformers implement **permutation equivariance** — the weakest possible symmetry constraint.

**Prediction for our question**: **Optimistic**. Permutation equivariance is domain-agnostic. The transformer's inductive bias imposes almost no domain-specific structure — it's as close to a "blank slate" as any architecture. Language specificity comes from data distribution and tokenizer, not from the architecture's symmetry group. The geometry is free to be general.

**Key insight for our work**: The Erlangen Programme says architecture = symmetry group. If the symmetry group is universal (permutation), then the LEARNED geometry sitting on top of that symmetry is where domain-specificity lives. Our frozen-Gemma experiments test whether that learned geometry is domain-specific (language-only) or domain-general (universal computation). A7 succeeding on algorithmic tasks is evidence for domain-general.

**Testable**: Tasks with explicit symmetry structure (e.g., equivariant graph problems) might reveal whether frozen Gemma geometry respects symmetries it was never trained on, or whether it imposes language-like asymmetries.

---

## Framework 3: Scaling Laws from Data Manifold Dimension

**Source**: Sharma & Kaplan — *A Neural Scaling Law from the Dimension of the Data Manifold* (arXiv 2004.10802, JMLR 2022). Extended by Bahri, Dyer, Kaplan, Lee & Sharma — *Explaining Neural Scaling Laws* (PNAS 2024).

**Core claim**: Loss scales as power law with exponent alpha ~ 4/d, where d is the intrinsic dimension of the data manifold. Networks effectively perform regression on the data manifold, not the ambient space.

**Prediction for our question**: **Pessimistic for direct transfer**. If frozen geometry is optimized for language's intrinsic dimension d_text, it may be geometrically mismatched for data with very different d. A task with d >> d_text would require the network to resolve structure in dimensions the geometry has collapsed.

**However**: Our tasks (copy, assoc_recall) are extremely low-dimensional — binary sequences, small alphabets. They live on a lower-d manifold than language. The geometry is over-provisioned, not under-provisioned. This may explain why transfer works: the LLM geometry has MORE structure than these tasks need, so the task can find a suitable low-d subspace within the frozen representation.

**The real test**: Tasks with high intrinsic dimensionality — continuous control, dense spatial reasoning, high-d scientific data. These should be harder to solve with frozen text geometry. If they still work, Sharma-Kaplan's manifold-dimension prediction is wrong (or language's d is higher than measured).

**Testable**: Measure intrinsic dimensionality of L24-29 activations for language vs. our algorithmic tasks. If d_task << d_language, transfer is geometrically over-provisioned. If d_task ~ d_language, transfer is geometrically matched. If d_task >> d_language, transfer should fail.

---

## Framework 4: Neural Networks and Quantum Field Theory

**Source**: Halverson, Maiti & Stoner — *Neural Networks and Quantum Field Theory* (arXiv 2008.08601, 2021)

**Core claim**: Infinite-width NNs correspond to free (Gaussian) field theories. Finite-width corrections map to interacting QFTs computable via Feynman diagrams. The "interaction terms" are controlled by width — wider networks are more Gaussian, narrower networks have richer interaction structure.

**Prediction for our question**: **Cautiously optimistic**. QFT universality classes depend on symmetry and dimensionality, not on specific coupling constants (data). The "interaction structure" learned by a large network — the non-Gaussian corrections — may be more universal than the specific data distribution that shaped them.

**Connection to our findings**: The NTM capacity result (N=1 = N=128) is consistent with the QFT picture: the network found the simplest effective theory that explains the data. Adding more "fields" (memory slots) doesn't help because the effective theory is already minimal. The optimizer performs its own RG flow — finding the relevant variables and discarding the irrelevant ones.

**Limitation**: Theory currently handles near-GP architectures, not transformers at practical scale. Qualitative insights may transfer; quantitative predictions don't.

---

## Framework 5: Singular Learning Theory

**Source**: Watanabe — *Algebraic Geometry and Statistical Learning Theory* (2009). Pushed forward by Murfet, Wei, and the Timaeus group (developmental interpretability).

**Core claim**: Generalization is governed by the Real Log Canonical Threshold (RLCT, lambda), which measures the degeneracy of singularities in the loss landscape. Lower lambda = better generalization. Neural networks are deeply singular — their loss landscapes have complex algebraic singularity structure. Learning proceeds through phase transitions between singular regions.

**Prediction for our question**: **Pessimistic**. Murfet's position is that singularities "reflect the structure of the data." The singular geometry found during pretraining is shaped by language statistics specifically. The RLCT at a pretrained minimum is a property of (model, data distribution) jointly, not of the model alone. Cross-task transfer is not addressed by the theory.

**The counter-argument from our data**: A7 succeeding on algorithmic tasks suggests the singular structure found during language pretraining IS useful for non-language tasks. Two possibilities:
1. Language and algorithmic tasks share enough structure that the same singularities are relevant (optimistic reading).
2. The algorithmic tasks are simple enough that almost any well-structured geometry works — the singularity structure is incidental (deflationary reading).

**Testable**: Compute local learning coefficients at the frozen Gemma slice for language vs. algorithmic tasks vs. tasks with fundamentally different structure. If they differ sharply, the singular geometry is distribution-specific. If they're similar, the singularities may be universal.

**Also testable via our experiments**: If transfer works for simple tasks but fails sharply (not gradually) for complex non-language tasks, that's the phase-transition signature SLT predicts for hitting the wrong singularity.

---

## Framework 6: Superposition and Polytope Packing

**Source**: Elhage, Hume, Olsson et al. — *Toy Models of Superposition* (arXiv 2209.10652, Anthropic 2022). Extended by Cunningham et al. 2023, Bricken et al. 2023 (sparse autoencoders).

**Core claim**: Networks represent more features than they have dimensions by packing sparse features in superposition, following the geometry of uniform polytopes. A d-dimensional space can encode O(exp(d)) features if each feature is sparse enough. Polysemanticity is a geometric consequence of this packing.

**Prediction for our question**: **Optimistic**. If the 5376-dim L24-29 representation space encodes >> 5376 features via polytope packing, then the frozen Gemma slice contains far more computational primitives than nominal dimensionality suggests. Different tasks may address different subsets of these superposed features without interference.

**Key insight**: This framework resolves the apparent tension between "the geometry was trained on language" and "the geometry works for non-language tasks." If features are in superposition, the SAME geometric directions simultaneously encode language features AND more general computational features. The task-specific decoder learns to read the relevant subset.

**Connection to our row-shuffle finding**: Row-shuffling destroys the specific directions (the polytope vertices). Layer-shuffling only disrupts composition order. Directions carry more information than depth order because each direction is a superposition of features — scrambling directions scrambles ALL the superposed features simultaneously.

**Testable**: Run sparse autoencoders on L24-29 activations during copy vs. assoc_recall. Check whether different feature subsets activate for different tasks. If the same features activate for both, the tasks share computational primitives. If different features activate, the geometry is a general-purpose library from which tasks draw different entries.

---

## Framework 7: Renormalization Group and Depth

**Source**: Mehta & Schwab — *An exact mapping between the Variational Renormalization Group and Deep Learning* (arXiv 1410.3831, 2014). Koch-Janusz & Ringel — *Mutual information, neural networks and the renormalization group* (arXiv 1704.06279, 2018).

**Core claim**: Network depth maps to RG scale. Early layers encode UV (fine-grained, microscopic) features. Deep layers encode IR (coarse-grained, macroscopic) features. The RG analogy: each layer integrates out short-range degrees of freedom, progressively coarsening the representation. Koch-Janusz & Ringel formalize this via mutual-information-optimal coarse-graining.

**Prediction for our question**: **Optimistic for mid-depth, specifically**. Layers 24-29 in a 60-layer model sit at ~45% depth — a mesoscale. RG predicts:
- **Early layers (UV)**: token-specific, fine-grained features. Too microscopic for transfer — they encode tokenizer artifacts and surface statistics.
- **Late layers (IR)**: task-output-specific features. Too specialized for next-token prediction to transfer — they encode vocabulary distribution.
- **Mid-depth (mesoscale)**: features that are abstract enough to be domain-general but structured enough to be computationally useful. This is where **transferable computational primitives** should live.

**Direct match to our data**: A5 (mid, L24-29) > A3 (early, L0-5) >> A4 (late, L54-59). The RG hierarchy predicts this ordering exactly. Mid-depth contains the mesoscale structure; early is too fine-grained; late is too task-specific.

**The physics parallel**: In condensed matter, mesoscale physics (effective field theories, emergent symmetries, quasi-particles) is where universality lives. The microscopic (UV) details are material-specific. The macroscopic (IR) observables are measurement-specific. The mesoscale is where the SAME effective theory describes MANY different materials. LLM mid-depth layers may be the computational equivalent.

**Testable**: The learnable layer-mixing experiment (alpha over all 60 layers) should converge to peak weight around 40-50% depth if the RG analogy holds. If the optimizer finds a different depth preference, the RG analogy is wrong for transformers.

---

## Framework 8: Language Modeling is Compression

**Source**: Deletang, Ruoss et al. — *Language Modeling is Compression* (arXiv 2309.10668, DeepMind 2023)

**Core claim**: LLMs are general-purpose compressors. Chinchilla 70B compresses ImageNet to 43.4% (vs PNG at 58.5%) and LibriSpeech to 16.4% (vs FLAC at 30.3%) — despite being trained ONLY on text. Via the equivalence between prediction and compression (Shannon), any good predictor is a good compressor and vice versa.

**Prediction for our question**: **Strongly optimistic**. This is the most direct empirical evidence for our hypothesis. A text-trained model already captures cross-domain statistical regularities — the geometry learned from language is not language-specific.

**The deeper connection — Solomonoff induction**: Good compression implies the model has learned short programs (in the Kolmogorov complexity sense) that describe the data. If those programs are general enough to compress images and audio, they encode computational primitives that transcend language. The frozen Gemma geometry may contain a library of such programs.

**Connection to our A7 result**: A7 (frozen Gemma, linear decoder) solving both copy and assoc_recall is a micro-scale version of the Deletang finding. The geometry trained on language compresses algorithmic tasks — content-addressing, payload storage — without any task-specific training of the backbone.

**The key question this framework raises**: Is there a boundary? Chinchilla compresses images and audio, but how far does this extend? Can a text-trained geometry compress (and therefore compute on) protein structures, fluid dynamics, quantum chemistry? The boundary, if it exists, tells us where "universal computation" ends.

**Testable**: Our experimental program IS the test. Each new task domain we try with frozen Gemma probes whether the compression-implies-computation link extends to that domain.

---

## Synthesis: What Physics Tells Us

### The consensus (6/8 optimistic)

Six frameworks predict that LLM geometry should transfer beyond language:
- **Roberts et al.**: universality classes are architecture-determined
- **Bronstein et al.**: transformers have the weakest (most general) symmetry prior
- **Halverson et al.**: learned interaction structure may be more universal than training data
- **Elhage et al.**: superposition means more primitives than dimensions
- **Mehta & Schwab**: mid-depth = mesoscale = universality
- **Deletang et al.**: text models already compress non-text data

### The two failure modes to probe (2/8 pessimistic)

1. **Manifold dimension mismatch** (Sharma-Kaplan): frozen geometry tuned to d_text fails on tasks with d >> d_text. **Signature**: gradual degradation as task dimensionality increases.

2. **Distribution-specific singularities** (SLT/Watanabe): the singular structure found during pretraining is (model, data)-joint, not universal. **Signature**: sharp phase transitions in performance as tasks diverge structurally from language.

### The meta-pattern

These frameworks converge on a physics analogy that directly mirrors our experimental findings:

> **Next-token prediction on internet text is a form of renormalization group flow.** The network learns to coarse-grain reality across scales. Early layers encode surface features (UV). Late layers encode prediction-specific features (IR). Mid-depth layers encode **mesoscale computational primitives** — abstract enough to transfer, structured enough to compute. These primitives live in superposition within the representation space, forming a general-purpose library of computations that any downstream task can selectively read.

The NTM was an unnecessary intermediary. The geometry IS the computation. The research question is now: how far does the library extend?

---

## Implications for Experimental Program

### 1. Task selection should probe the two failure modes

Design tasks that vary along:
- **Intrinsic dimensionality**: low-d (binary sequences, current tasks) → mid-d (symbolic reasoning, graphs) → high-d (continuous control, spatial)
- **Structural distance from language**: close (algorithmic, sequential) → medium (visual patterns, music) → far (physics simulations, molecular dynamics)

The boundary where frozen Gemma stops working is the most informative result.

### 2. Learnable geometry selection is the core methodology

Don't manually pick layers. Let gradient descent search the 31B-parameter space. This respects the superposition insight — human analysis (Direction A) can't read polytope-packed features, but gradient descent can navigate them.

### 3. The RG analogy gives a strong prior for where to look

The learnable alpha weights should peak near 40-50% depth. If they don't, the RG analogy is wrong and that's also a finding.

### 4. The SLT failure mode predicts sharp transitions, not gradual decay

If transfer fails, it should fail SUDDENLY as task structure diverges from language — like a phase transition, not like gentle degradation. Watch for this in the task sweep.

---

## Connection to Broader Research Programs

This project sits at the intersection of:

| Program | Our contribution |
|---|---|
| Geometric Deep Learning (Bronstein) | Empirical test of whether transformer geometry transfers beyond its training domain |
| Scaling Laws (Sharma-Kaplan) | Test whether manifold-dimension theory predicts transfer boundaries |
| Superposition (Elhage) | Task-conditional feature selection from frozen superposed representations |
| RG-Depth (Mehta-Schwab) | Empirical validation of mid-depth = mesoscale = transferable |
| Compression = Computation (Deletang) | Micro-scale test of whether compression ability implies computation ability |
| SLT (Watanabe-Murfet) | Empirical test of whether pretrained singularities are distribution-specific |

No existing paper directly tests "frozen LLM mid-depth geometry as general computation substrate" with controlled ablations. The closest are:
- Lu et al. (2021) — Frozen Pretrained Transformers, but tested on NLP tasks only
- Mirchandani et al. (2023) — General Pattern Machines, but prompted, not frozen-internal
- Our work: frozen INTERNAL geometry, non-language tasks, controlled ablations

---

## Papers Cited

| # | Paper | ID | Prediction |
|---|---|---|---|
| 1 | Roberts, Yaida & Hanin — Principles of Deep Learning Theory | arXiv 2106.10165 | Mildly optimistic |
| 2 | Bronstein et al. — Geometric Deep Learning | arXiv 2104.13478 | Optimistic |
| 3 | Sharma & Kaplan — Scaling Laws from Data Manifold | arXiv 2004.10802 | Pessimistic |
| 4 | Halverson, Maiti & Stoner — NN-QFT Correspondence | arXiv 2008.08601 | Cautiously optimistic |
| 5 | Watanabe / Murfet — Singular Learning Theory | — | Pessimistic |
| 6 | Elhage et al. — Toy Models of Superposition | arXiv 2209.10652 | Optimistic |
| 7 | Mehta & Schwab — RG-Deep Learning Mapping | arXiv 1410.3831 | Optimistic (mid-depth) |
| 8 | Deletang et al. — Language Modeling is Compression | arXiv 2309.10668 | Strongly optimistic |

Supporting papers referenced:
- Bahri et al. — Explaining Neural Scaling Laws (PNAS 2024)
- Koch-Janusz & Ringel — Mutual Information RG (arXiv 1704.06279)
- Cunningham et al. 2023, Bricken et al. 2023 — Sparse autoencoders
- Erdmenger, Grosvenor & Jefferson — RG/c-theorem in NNs
- Udrescu & Tegmark — AI Feynman (2020)
- Cranmer — PySR
- Valeriani 2023, Skean 2025 — Intrinsic dimensionality / compression valley
- Csordas, Manning, Potts — Do Language Models Use Their Depth Efficiently (arXiv 2505.13898)
- Queipo-de-Llano et al. — Attention Sinks and Compression Valleys (arXiv 2510.06477)

---

## Appendix: The Physics Parallel

The deepest version of the hypothesis:

> The universe is compositional. Physics at different scales is described by different effective theories (QED → chemistry → biology → ecology). Each scale has its own "computational primitives" — relevant variables and symmetries that emerge from coarse-graining the scale below.
>
> Large language models, trained on text that DESCRIBES the universe at all scales, may internalize this compositional structure. Not as explicit physical laws, but as geometric relationships between representations — the same way a physicist's equations encode relationships between observables.
>
> If true, the mid-depth layers of an LLM contain a "mesoscale effective field theory of computation" — abstract enough to apply across domains, structured enough to compute. The $100M of pretraining is the cost of discovering this effective theory from data, the same way centuries of physics discovered effective theories from experiments.
>
> The experimental test: freeze the effective theory (freeze the mid-depth layers) and see how many different "phenomena" (tasks) it can explain (solve). If the theory is truly general, it should explain phenomena it was never trained on — just as Maxwell's equations, derived from bench-top experiments, explained radio waves before anyone built a radio.

This is the strong claim. Our experiments test it empirically, one task at a time.
