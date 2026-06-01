# Borrowed Geometry

*Pretraining samples the universe's compositional structure. The samples are reusable — even on tasks the model was never trained for, including beating published SOTA on robotic manipulation.*

Look at how the universe is put together. Atoms compose molecules. Molecules compose proteins. Proteins compose cells. The structure of reality is a stack of stacks — hierarchical, low-order, symmetric.

Lin, Tegmark, and Rolnick ([2017](https://arxiv.org/abs/1608.08225)) argued that deep learning works *cheaply* because the universe is shaped this way. Deep nets stack-approximate exactly the structures the universe is already built from. Pretraining at scale, in this view, is not memorizing text. It is sampling — at high fidelity — how reality organizes information.

The most recent version of this idea is Huh, Cheung, Wang, and Isola's ([2024](https://arxiv.org/abs/2405.07987)) *Platonic Representation Hypothesis*: under multitask scaling, capacity, and simplicity bias, neural network representations converge toward a shared statistical model of reality. They show this empirically via kernel-alignment across architectures and modalities — vision models and language models, trained independently on different data, end up with measurably similar geometries.

If those two claims are right — the universe is compositional, and models converge toward a shared model of it — then the samples should be reusable wherever compositional structure is shared. Even on tasks the model has never seen.

## The puzzle

Take Gemma 4 31B's mid-band — six of the model's sixty layers, every weight frozen. There are 192 attention heads in there. I asked two questions about them, with nothing in common.

**Question 1.** For 95 random English sentences, score each head on copying signature — how often it attends to tokens matching the current token's type. Pure text measurement on a frozen text model. Rank the heads.

**Question 2.** Take the *same* frozen heads. Wrap them in a small trainable interface and train it on **binary copy** — a non-language task. Then zero each head one at a time and measure which deletions break the task most. Rank the heads.

Different input distribution. Different objective. Different signal.

**The same heads win both.**

![Exaptation scatter — named heads cluster in the upper-right](../paper/figures/fig1_exaptation.png)

Across four supervised tasks — binary copy, associative recall, cellular automaton patterns, binary addition — the head that breaks the task hardest when zeroed is the same head the English probe ranks at the top. Four for four.

The head doing copying in language modeling is the same head doing copy-like work in tasks the model was never trained for.

Call this **computational exaptation**, after the biology word for structures selected for one function and repurposed for another without redesign.

Bird feathers were thermoregulation before flight.

## What pretraining actually does

The pattern shows up everywhere we've looked.

Renormalization-group flow runs through physics — turbulence, ferromagnets, and quantum field theory all share the same machinery. Convergent evolution rediscovers the same forms across unrelated lineages — eyes evolved forty independent times. Linguistics has compositional grammar.

Same architecture, different surface.

There is still a question, though, about what pretraining specifically *does* with that structure. Two views compete. Rumelhart, McClelland, and Hinton (1986) argued knowledge in neural networks is *distributed* — spread across many units, individual ablations cause graceful degradation, no one neuron carries any one concept. The modern circuits / superposition view (Elhage et al. [2021](https://transformer-circuits.pub/2021/framework/index.html), [2022](https://transformer-circuits.pub/2022/toy_model/index.html); Olsson et al. [2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)) tells a more nuanced story: a high-dimensional distributed substrate with specific computations *crystallized* into specific identifiable heads.

The empirical shape is the second view. The substrate is high-rank — about half of all singular values are needed to capture 90% of the spectral energy. That's distributed. But specific functions land on specific heads with sharp criticality: zeroing the right head can raise per-bit copy error by +0.244. That's specialized.

The reason borrowed geometry is *possible* is that the substrate has crystallized specialization on top of a distributed base. If pretrained networks were truly fully distributed, you couldn't name a head and reuse it. There would be nothing to point at.

## The wins

Three transfer modalities. Same frozen Gemma substrate. None of them is text.

**OGBench scene-play-task1.** A goal-conditioned robotic-manipulation benchmark with continuous state-action vectors. I wrap a single frozen Gemma layer (L24, 488M frozen parameters) in V/Q/π heads for offline IQL and run on Park et al.'s 2025 scene-play-singletask-task1-v0. **97.33% ± 0.74 across three independent seeds, beating published GCIQL (93%) by +4.33 percentage points.** All three seeds independently above 96%. The same architecture with random-init Gemma at the same depth reaches 87% — the +10.44-point gap above the random-architecture baseline is the contribution from pretrained weights alone.

**OGBench cube-double-play-task1.** Same setup, harder task. **Random-init Gemma fails entirely — about 1% across three seeds and thirty evaluations.** Pretrained Gemma at the same depth and shape reaches 60% mean (across three seeds: 96, 88, 0 — bimodal). The 59-point gap is the cleanest substrate-specific transfer measurement in the paper: architecture without pretraining cannot find this task; pretraining contributes the entire signal between zero and sixty.

![Cube-double-play-task1 substrate isolation — pretrained vs random-init Gemma](../paper/figures/fig13b_ogbench_substrate_cube.png)

**D4RL Walker2d.** Replace Decision Transformer's GPT-2 body with the same frozen Gemma slice. Train only the trainable interface (521K parameters). **76.2 ± 0.8 across three independent seeds, beating Chen et al.'s 2021 Decision Transformer (74.0) at 0.43× the trainable parameters.** A layer-drop sweep shows the 5-layer slice (L25–L29, 2.45B frozen, 1.2× compression) beats the 6-layer baseline by +1.66 across all three seeds with tighter variance. Single-layer compression — 488M frozen, six-fold reduction — is achievable bimodally at favorable seeds.

![Walker2d-medium-v2, n=3](../paper/figures/fig6_walker2d.png)

Three different transfer modalities. Same recipe. The substrate has only ever processed text.

## What's actually inside

Most mechanistic interpretability work targets human understanding — for transparency, alignment, safety. This work uses the same tools — head probing, attention-pattern classification, zero-ablation — for a different end: borrowing the identified primitives, frozen, for tasks the model was never trained on. Interpretability here is instrumental, not terminal.

I used Gemma 4 31B because it is the largest Pareto-frontier-class open-weight model — quality matching 600B–1T frontier models at roughly 10–30× fewer parameters. **This is the floor.**

Production frontier LLMs — Claude Opus 4.7, GPT-5.5, the rest behind closed weights — sit at 30–100× Gemma 4 31B's pretraining compute. Nobody outside those labs gets to probe their substrates. If compositional structure is universal and pretraining crystallizes specialization on top of it, the geometries inside aren't just bigger. They are denser crystallizations of the same compositional reality, sampled with more compute — and if the Platonic Representation Hypothesis is right, crystallizing toward each other. We have no idea what's in there.

Whatever's in there has the same shape.

Borrowed geometry at production scale is the open question.

---

*The full coverage map — which transfers fail, where matched-capacity from-scratch baselines close the gap, which boundaries are real — is in the [paper](paper/out/draft.pdf). Code, raw runs, and all 141 critical (task, head) pairs at the [project repository](https://github.com/...).*
