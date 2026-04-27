# FPT (Lu et al., 2022) — Prior Art Analysis and Methodological Critique

**Date**: 2026-04-16
**Status**: literature review + positioning for paper
**Relevance**: FPT is the closest prior art to our frozen-geometry work. Must cite and differentiate.

---

## The Paper

**Title**: Frozen Pretrained Transformers as Universal Computation Engines
**Authors**: Kevin Lu, Aditya Grover, Pieter Abbeel, Igor Mordatch
**Venue**: AAAI 2022
**arxiv**: 2103.05247
**Code**: github.com/kzl/universal-computation

---

## What FPT Did

Froze all self-attention and feedforward layers of GPT-2 (117M params). Kept LayerNorm parameters trainable. Added trainable linear input projection and linear output head. Tested on 7 sequence **classification** benchmarks:

- Bit memory (length 256)
- Bit XOR
- ListOps (hierarchical computation, from Long Range Arena)
- CIFAR-10 (image patches as tokens)
- CIFAR-10 LRA variant (longer sequences)
- Remote homology detection (protein fold classification)

**Key claim**: Frozen GPT-2 matches fully-trained transformers on most tasks. Language pretraining gives 1-4x convergence speedup over random initialization.

---

## Why FPT Is Wrong

### The learning rate artifact (Naik & Gupta, 2021)

**Paper**: "Don't Sweep your Learning Rate under the Rug"
**arxiv**: 2107.12460

Lu et al. used a **single learning rate** (lr=1e-3) for ALL experimental conditions — frozen, unfrozen, random-init, pretrained. This LR sits right before a cliff where unfrozen models become unstable. The result:

- At lr=1e-3: frozen ≈ unfrozen (because unfrozen is artificially handicapped)
- With proper LR sweep: **full fine-tuning substantially beats frozen** on every task

The core claim — "freezing is free, you lose nothing" — is an experimental artifact of inadequate hyperparameter search. Pretraining genuinely helps (this survives), but freezing is NOT free (this does not survive).

### Classification-only evaluation

FPT tested ONLY sequence classification. No sequence-to-sequence generation. No autoregressive output. No structured prediction. Classification is the easiest possible test of frozen representations — you only need the frozen layers to produce linearly separable features, not to generate structured output token by token.

### No length generalization

FPT evaluated at the same lengths as training. No OOD length evaluation. The question "does frozen geometry generalize beyond training distribution?" was never asked.

### Single scale (GPT-2 117M)

No exploration of whether the finding scales with model size. GPT-2 is small by 2022 standards, tiny by 2026 standards. The question "does frozen transfer improve with scale?" was left open.

---

## How Our Work Differs (Every Axis)

| Dimension | FPT (Lu 2022) | Our work |
|---|---|---|
| **Model** | GPT-2 117M | Gemma 4 31B (265x larger) |
| **What's frozen** | Attention + FFN (LayerNorm trainable) | Attention + FFN + LayerNorm (everything) |
| **What's trained** | LayerNorm + linear I/O (unknown param count) | Linear I/O only (113K params) |
| **Task type** | Classification only | Sequence-to-sequence generation |
| **Task domains** | Bits, images, proteins | Algorithmic (copy, assoc_recall), spatial (CA R90/R110) |
| **Cross-domain** | Yes (images, proteins) | Yes (cellular automata — non-linguistic spatial dynamics) |
| **Length generalization** | Not tested | Core contribution — train L≤20, eval L=30-120 |
| **OOD evaluation** | None | Systematic OOD at 1.5x-6x training length |
| **LR controls** | Single LR (artifact) | Fixed LR but extensive ablation controls |
| **Ablation depth** | Frozen vs unfrozen only | Row-shuffle, layer-shuffle, depth sweep (A3/A4/A5/A6), zero-r, N-sweep, structure ablation, NTM removal |
| **Memory augmentation** | None | Full NTM pipeline → proved unnecessary → removed |
| **Mechanistic findings** | None | Weight-row-order carries signal, attention scaling degeneracy, task-specific layer preferences |
| **Minimal model** | Not characterized | 3 layers + linear decoder, 113K params |
| **Turing-complete task** | No | Yes (CA Rule 110) |

---

## What FPT Got Right (Credit Where Due)

1. **The core intuition is correct**: pretrained transformer attention does transfer cross-modally. Their classification results, while inflated by the LR artifact, point in the right direction.

2. **The framing was prescient**: "universal computation engines" is exactly the right way to think about frozen pretrained transformers. They named the phenomenon before anyone had the evidence to support it.

3. **The experimental design (minus LR)** was reasonable for 2022: multiple domains, comparison to random init, comparison to from-scratch training.

4. **They identified the key variable**: it's the ATTENTION that transfers, not the FFN. Their ablation showing frozen attention + trainable FFN works better than frozen FFN + trainable attention points to attention as the computational core. This aligns with our finding that frozen attention heads ARE the algorithm.

---

## What We Prove That FPT Could Not

1. **Frozen geometry is sufficient for GENERATION, not just classification.** Our tasks require producing structured output sequences, not just class labels. This is a qualitatively harder test of frozen representations.

2. **Frozen geometry enables LENGTH GENERALIZATION.** Training on L≤20 and evaluating at L=30-120 tests whether the frozen computation generalizes beyond its training distribution. FPT never asked this question.

3. **The computation is domain-agnostic.** CA Rule 110 (Turing-complete, purely spatial, zero linguistic content) solved by frozen language geometry with >1000x improvement over LSTM. This is stronger than FPT's CIFAR-10 result because CA has NO structural similarity to language — it's local spatial dynamics.

4. **The minimal architecture is extremely thin.** 3 frozen layers + linear decoder. 113K trainable params. 0.0004% of the model. FPT never characterized the minimal architecture.

5. **NTM/memory is unnecessary.** We started with a full Graves NTM, systematically ablated every component, and proved the geometry alone is sufficient. This ablation narrative is novel — no prior work has demonstrated that external memory is redundant when frozen geometry is present.

6. **Layer selection is task-specific.** Different tasks prefer different frozen layers (L59 for copy, L35 for assoc_recall, L24-29 for CA). FPT used all layers of GPT-2 without investigating which layers carry the computation.

7. **Depth ordering reverses across tasks.** Copy prefers deeper features; CA prefers mid-depth. This reveals structure in the frozen geometry that FPT's architecture (use all layers) could not detect.

---

## How to Cite FPT in Our Paper

### Recommended framing

> Lu et al. (2022) demonstrated that frozen GPT-2 attention transfers to non-language classification tasks, motivating the hypothesis that pretrained transformers encode domain-general computation. However, Naik & Gupta (2021) showed their core result — that freezing incurs no performance loss — was an artifact of inadequate learning rate tuning; with proper hyperparameter search, full fine-tuning substantially outperforms frozen models on their benchmarks.
>
> Our work extends the frozen-backbone paradigm in several directions that FPT did not explore: (1) sequence-to-sequence generation rather than classification, (2) systematic out-of-distribution length generalization, (3) a 265x larger model (Gemma 4 31B), (4) cross-domain transfer to spatial dynamics (cellular automata), and (5) extensive ablation revealing that 3 frozen layers with a linear decoder (113K trainable parameters) suffice. We show that frozen language geometry is not merely a passable substitute for trained representations (FPT's weakened claim), but a powerful computation substrate that enables length generalization and cross-domain transfer that from-scratch models cannot achieve.

### Do NOT claim

- "FPT proved frozen transformers work" — they didn't, their evidence is confounded
- "We replicate FPT at scale" — our tasks and evaluation are fundamentally different
- "FPT's finding generalizes" — their finding was largely an artifact

### DO claim

- FPT was the first to pose the right question ("are pretrained transformers universal computation engines?")
- Their answer was wrong (freezing is NOT free — it's actually BETTER than from-scratch on OOD, which is a stronger and different claim than FPT made)
- Our contribution is the correct answer at scale with rigorous ablation

---

## Other Related Work to Cite Alongside FPT

| Paper | Year | Relation |
|---|---|---|
| Naik & Gupta — "Don't Sweep your Learning Rate under the Rug" | 2021 | Methodological critique of FPT |
| Pang et al. — "Frozen Transformers in Language Models Are Effective Visual Encoder Layers" | ICLR 2024 | Strongest FPT descendant; frozen LLM blocks improve visual encoders |
| Mirchandani et al. — "Large Language Models as General Pattern Machines" | 2023 | LLMs as few-shot pattern completers (prompted, not frozen-internal) |
| Decision Transformer (Chen, Lu et al.) | 2021 | RL as sequence modeling, but NOT frozen |
| R3M, LIV | 2022-2023 | Frozen visual representations for robotics (perception only, not computation) |

---

## Open Question FPT Raises for Us

FPT's LR artifact warns us: **are our results confounded by hyperparameter choice?**

Our defense:
1. We use the same LR (3e-4) and architecture for ALL ablations (A0-A7). The comparison is fair within our experimental design.
2. Our key claim is NOT "frozen = unfrozen" (FPT's flawed claim). Our claim is "frozen geometry enables OOD generalization that from-scratch cannot achieve." This is a qualitatively different claim — we're not saying freezing is free, we're saying freezing is NECESSARY for the OOD benefit.
3. Our ablation depth (row-shuffle, layer-shuffle, depth sweep, NTM removal, N-sweep, zero-r) provides multiple independent lines of evidence. FPT had one comparison (frozen vs unfrozen).

**However**: An LR sweep on our minimal model (3 layers + linear) would strengthen the paper. Verify that the A7 > A0 advantage holds across LR ∈ {1e-4, 3e-4, 1e-3, 3e-3}. Low cost, high defensive value.
