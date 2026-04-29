---
title: "Exapted Attention Heads: Computational Reuse in Frozen Pretrained Transformers"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: April 2026
abstract: |
  All transfer experiments in this paper use frozen Gemma 4 31B weights pretrained \emph{exclusively on text tokens} --- no robotics, manipulation, cellular-automaton, or continuous-control data appears in pretraining. With a thin trainable interface mapping non-text features into the substrate's input space, the same frozen text-pretrained slice transfers across radical modality boundaries. Headline results: (1) +4.33 over published GCIQL on OGBench scene-play-singletask-task1 (97.33\% $\pm$ 0.74, $n{=}3$) \citep{park2025ogbench}; (2) on OGBench cube-double-play-singletask-task1, a random-init Gemma slice fails entirely (0.89\%) while pretrained achieves 42--60\% --- a $+41$--$59$pt isolation of the borrowed-geometry contribution despite an absolute loss to GCIQL; (3) D4RL Walker2d-medium-v2 parity with Decision Transformer ($76.2 \pm 0.8$, $n{=}3$) at $0.43\times$ DT's trainable count, compressing to a single 488M-frozen-parameter layer (6$\times$ substrate reduction) and to a 28M-trainable standalone student that beats the in-Gemma teacher at zero Gemma at inference. \textbf{Mechanism core}: in supervised-task ablation, attention head L26.28 scores $3.7\times$ the slice mean on English copying (4th of 192 heads) and is independently the \#2 most-critical head for binary copy ($\Delta$ L30 $= +0.221$). Same individual head, two independent measurement protocols, two different modalities, same function --- we call this \textbf{computational exaptation}. Head L27.28 exhibits the same pattern ($2.6\times$ text-copying, \#1 critical for binary copy and binary addition). Controls: a frozen random transformer with correct $1/\sqrt{d_k}$ scaling stays at random-chance loss on CA R90 for 50k steps; a 113K-parameter linear interface around three Gemma layers reproduces the 6.1M NTM-pipeline result; against a matched-capacity from-scratch trained transformer the frozen-Gemma advantage holds on AR ($8.7\times$) and CA R90 L20 ($217\times$) but not on copy, Dyck-2, or CA R90 mid-band. \textbf{Layer-task interaction}: cube-task1 recruits L26 (in the named-head triple); scene-task1 + Walker2d recruit L24 (outside the triple) --- supervised-task ablation does not predict cross-modality layer recruitment. Other negative results: 2D Game of Life, reservoir time series, addition carries, cross-environment navigation. Surviving thesis: text-only-pretrained transformer weights, frozen, contain identifiable computational primitives \emph{and} a more diffuse converged substrate \citep{huh2024platonic}, both reusable across modality boundaries via a thin trainable interface.
---

## 1. Introduction

Frontier language models absorb hundreds of millions of dollars of compute during pretraining. The artifacts of that compute — weight matrices encoding attention patterns, feature decompositions, representational geometry over tokens — are currently used for one downstream purpose: generating text, or fine-tuning the model for text-adjacent tasks. We ask whether specific *computational structure* inside a pretrained text transformer can be read off, without modification, for problems whose **input modality the pretrained weights have never encountered**: robotic manipulation actions, continuous-control state vectors, 2D cellular-automaton bit patterns, RL token sequences, sparse goal-reaching rewards. The borrowed-geometry program tests whether text-only pretraining produces representations general enough to transfer across modality boundaries, not just task boundaries.

**All transfer experiments in this paper use frozen Gemma 4 31B weights pretrained exclusively on text tokens.** Pretraining input distribution: web text, code, math, multilingual, chat. *Not* in pretraining: robotic state-action sequences, joint kinematics, manipulation rewards, 2D bit-grid patterns, continuous-control feedback. Yet the same frozen substrate, with a thin trainable interface mapping non-text features into the substrate's input space, beats published GCIQL by +4.33 on OGBench scene-play-singletask-task1 ($n=3$, std 0.74) \citep{park2025ogbench}; isolates a $+41$--$59$pt pretrained-vs-random-Gemma contribution on cube-double-play-task1 (random-init Gemma fails entirely at 0.89\%); and reaches Decision Transformer parity on D4RL Walker2d-medium-v2 ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ DT's trainable count, compressing to a 488M-frozen-parameter layer + 28M-trainable standalone student that operates with zero Gemma at inference.

This paper is a first step in that direction, not a finished answer. The central claim is narrower than the cross-modality results it now reports: individual attention heads in a pretrained text transformer are computationally exapted — they perform identifiable functions that can be independently verified in both natural-language probing and non-language task-ablation. The mechanism finding is independent of the question of \emph{transfer-helps}: head identification is a fact about the frozen network regardless of which baselines a frozen-Gemma pipeline does or does not beat. After running matched-capacity from-scratch trained-transformer controls (§4.6), the transfer-helps generalization on supervised tasks narrows: it holds on associative recall and on CA Rule 90 narrow-band length-OOD; it does not hold on copy, Dyck-2, or CA mid-band L30. The exapted-circuits explanation continues to fit the surviving supervised cases. **Across modalities**, the cross-modality transfer is the empirical extension: the substrate carries computational structure beyond what supervised-task ablation detects (§9, §11).

The claim rests on a single sharp fact. Take Gemma 4 31B's L24–L29 layer band, freeze it, and measure each of the 192 attention heads in two unrelated ways. First, probe each head's attention pattern on 95 diverse English sentences along eight stylized dimensions (copying, induction, previous-token, content-similarity, BOS-sink, positional-stride, entropy, mean-distance). Second, wrap the frozen slice in a minimal linear encoder/decoder, train on a non-language task (binary copy), and measure the drop in task performance when each head's output projection is zeroed. These two measurements have nothing in common — different input distribution, different objective, different signal.

Head L26.28 wins both. It has TxtCopy = 0.524 (3.7× slice baseline) on English text and ablation $\Delta$ L30 = +0.221 on binary copy — the #2 most-critical head for the task. Head L27.28 has TxtCopy = 0.365 (2.6× baseline) and is the #1 critical head for both binary copy ($\Delta$ = +0.244) and binary addition ($\Delta$ = +0.215). The #1 ablation-critical head for each of four working tasks (copy, associative recall, CA Rule 90, binary addition) classifies as TxtCopy by independent text probing in all four cases.

This is, to our knowledge, the first empirical demonstration in a deep network that (i) identifies the source function by independent measurement on text, (ii) identifies the target function by independent measurement on a non-language task, and (iii) names the same individual head in both. We call it computational exaptation because nothing in the substrate was built for binary copy — the head was shaped by text copying in language modeling — yet it is recruited, frozen, for analogous computation in a non-language domain.

**Antecedents and prior work (full detail §11).** The hypothesis that pretrained computational structure is reusable is rooted in \citet{lin2017why} (deep learning approximates natural-world functions cheaply because physical laws are low-order, symmetric, and hierarchical). We borrow \emph{exaptation} from evolutionary biology \citep{gouldvrba1982}; our setup (frozen substrate + thin trainable interface) generalizes \emph{reservoir computing} \citep{jaeger2001echo, maass2002liquid}; the mid-depth-probe choice is consistent with the renormalization-group / deep-learning correspondence \citep{mehtaschwab2014}. Frozen Pretrained Transformers \citep{lu2022frozen} proposed frozen GPT-2 matches fine-tuning on classification; \citet{naikgupta2021} refuted via LR sweeps. Our FrozenRandom-GPT2 control (§4.1) closes the architecture-alone confound; §4.6 closes the trained-transformer confound on four sub-cases. Our mechanism claim goes further than either prior work: not "frozen transformers help in aggregate," but "specific named attention heads are exapted from language to non-language computation." Appendix M surveys further cross-disciplinary framings (singular learning theory, cognitive analogy transfer).

---

## 2. Setup

**Model.** Gemma 4 31B \citep{gemmateam2026gemma4}, publicly released under Apache 2.0. 60 transformer layers, hidden 5376, 32 attention heads, head_dim 168 (sliding) / 256 (global). Global attention on L{5, 11, 17, 23, 29, 35, 41, 47, 53, 59}, sliding-window (window 1024) elsewhere. We freeze L24–L29 (sliding band ending at one global-attention layer) for canonical experiments; L25–L27 for the 113K-trainable minimal model. Frozen parameters bf16, zero gradient.

**Why Gemma 4 31B.** Three reasons.

*Pareto-frontier at small scale.* As of April 2026, Gemma 4 31B-thinking reaches Elo within ~10 points of 600B--1000B+ open-weight frontier models (qwen3.5-397b-a17b, glm-5, kimi-k2.5-thinking) at roughly $10\times$ fewer parameters --- the smallest model on the current performance-vs-size Pareto frontier (Figure 12). Other ~30B-class open models (e.g. qwen3.5-27b, ~50 Elo lower) sit substantially below. The choice of substrate is therefore not an arbitrary "convenient size" pick but a frontier-of-its-own.

![Model-performance vs total-parameter-count, LMArena Text Elo](figures/fig12_pareto.pdf){width=70%}

**Figure 12. Gemma 4 31B occupies a Pareto frontier in performance vs scale.** *LMArena Text Elo (April 2026) vs total parameter count (log scale) for ten open-weight LLMs spanning ~30B to ~1T parameters. Gemma 4 31B-thinking and Gemma 4 26B-A4B-thinking (red) reach within ~10 Elo of the strongest 600B--1000B+ models (glm-5 745B, kimi-k2.5-thinking ~1T, qwen3.5-397b-a17b) at roughly an order of magnitude fewer parameters. Pareto-frontier region shaded blue. Source: LMArena Text leaderboard (\url{https://arena.ai/leaderboard/text}), accessed 2026-04-26; parameter counts from official model cards. Active-parameter counts for MoE models are smaller than the totals shown (e.g. glm-5 ~44B active, kimi-k2.5 ~32B active, qwen3.5-397b ~17B active).*

*Independent-research compute.* The 192-head $\times$ 4-task ablation sweep (§3, §5.1), the per-head zero-out protocol, and the 141-pair text-probe regression are tractable at 31B; the same protocols at 400--1000B+ scale are roughly an order of magnitude more expensive per forward pass and infeasible at this paper's compute budget. Gemma 4 31B is the smallest substrate at which the dual-measurement protocol reaches signal at independent-research compute.

*Geometry density predicts substrate quality.* The exaptation hypothesis (§3) predicts pretrained mid-band weights encode reusable computational primitives. A model achieving frontier-Elo at 30B vs ~1T parameters must, by capacity-vs-competence arithmetic, store its language-modeling competence in a more compressed representational geometry --- fewer parameters per unit of encoded function, hence less margin for memorization-style high-dimensional fillers in the weights. Compressed pretraining geometry should therefore give *cleaner* recovery of the exapted circuits the paper identifies. The **simplicity-bias prediction of the Platonic Representation Hypothesis** \citep{huh2024platonic} provides a theoretical anchor for this argument: PRH proposes that as models scale, they converge to *more parsimonious* representations of the underlying data-generating distribution. A small-and-strong frontier model is direct evidence of stronger simplicity bias, hence closer convergence to the platonic substrate (PRH §3). This aligns with the deep-and-cheap-learning argument of \citet{lin2017why} adopted in §1 (compositionality lets good models compress structure efficiently) and is consistent with §5.4 (50\% of singular values needed for 90\% spectral energy in our slice; high-rank but structurally sparse). We treat "compressed substrate $\rightarrow$ cleaner exapted-circuit recovery" as a working prediction of the framework, not an established empirical result; testing it requires the cross-model replication pre-registered in §12 limit 2.

The mechanism claim remains single-model. The exaptation prediction (§5) is that analogous heads should be identifiable in any frontier-scale text-pretrained transformer at architecture-dependent head-numbering; if confirmed on Llama 3 405B, DeepSeek-V3, or Qwen 3, the framing here generalizes.

**Trainable interface.** (i) Linear encoder $\rightarrow$ 5376-d. (ii) Per-channel input-statistics matcher aligned to Gemma's English-prose activation statistics (calibrated once, frozen). (iii) Linear output decoder. Ablation variants: FiLM adapter (~5M), NTM memory (~500K), 60M-param transformer adapter (interface-scaling test). None necessary for working tasks.

**Tasks.** *Supervised:* copy, associative recall, 1D CA Rule 90/110, binary addition, multi-task, Dyck-2, 2D GoL (raster + Hilbert). *Continuous-valued:* NARMA-10, NARMA-30, Mackey-Glass $\tau{=}17$, Lorenz-z. *Behavior cloning:* Atari Pong (RAM), Sokoban (Boxoban), MiniGrid MultiRoom-N4-S5. *Offline RL — D4RL:* halfcheetah-medium-v2, hopper-medium-v2, walker2d-medium-v2. *Offline goal-conditioned RL — OGBench \citep{park2025ogbench}:* cube-double-play-singletask-task1-v0, scene-play-singletask-task1-v0. **Every input modality across these task suites is non-text** — bit strings, state-action vectors, joint kinematics, image grids; the pretrained substrate has only ever processed text tokens. The trainable interface is responsible for mapping each modality into the substrate's 5376-d input space. All supervised + BC: AdamW, lr=3e-4, 50k steps, batch 32, grad-clip 10. OGBench/D4RL hyperparameters task-specific (§9). No per-task hyperparameter tuning on headline numbers within a task class.

**Baselines.** LSTM-NTM-small (LSTM 256 + NTM, ~558K historical); LSTM-matched (LSTM 864 param-matched, ~6.1M); LSTM-big (LSTM ~6.07M, GoL); Identity (identity backbone, ~6.1M); FrozenGemma-L24-29-random (random Gemma slice, ~6.1M — `attention_scaling=1.0` confound); **FrozenRandom-GPT2** (6-layer transformer, 5376 hidden, 32 heads, correct $1/\sqrt{d_k}$, GPT-2 init, random frozen, n=2 seeds); ESN (5376-dim reservoir, $\rho{=}0.95$); Trained-Transformer (from-scratch trained transformer; configurations: 4L×768 ~30M for Pong BC; 2L×512, ~6.36M for CA R90 control in §4.6).

**Frozen substrate per experiment.** Not every experiment uses Gemma 4 31B. The frozen-parameter footprint varies across ablation families and within the Gemma family by layer count.

| Backbone class | Experiments | Frozen substrate | Frozen params |
|:---|:---|:---|---:|
| Zero frozen | LSTM-NTM-small (LSTM+NTM 558K), LSTM-matched (LSTM 864), LSTM-big (LSTM-GoL), Identity (identity pass-through + LN), GRU | none | 0 |
| Zero frozen, from-scratch trained transformer | Trained-Transformer (CA R90 §4.6, 6.36M); Trained-Transformer (Pong BC, 30M) | none (fully trainable) | 0 |
| Zero frozen, classical reservoir | ESN (5376-dim) | random recurrent reservoir | 0 (not counted as frozen) |
| Zero frozen, distillation student | §8 5.27M student (DS-PROC, DS-CKA, DS-MSE variants) | none (teacher Gemma frozen during distill, student is from-scratch) | 0 (student); 2.93B (teacher, see §8) |
| Random frozen transformer (architecture-alone control) | FrozenRandom-GPT2 (6L $\times$ 5376 hidden, GPT-2 init, std 0.02) | random transformer, 6 layers | ~2.08B |
| Random frozen Gemma slice (scaling-pathology control) | FrozenGemma-L24-29-random (L24--L29 random init) | Gemma 4 31B architecture, 6 layers | ~2.93B (random) |
| Frozen Gemma slice — full canonical | FrozenGemma-L24-29 (L24--L29), FrozenGemma-L24-29-thin default (L24--L29, no NTM), FrozenGemma-L36-41 (L36--L41), FrozenGemma-L0-5 (L0--L5), FrozenGemma-L54-59 (L54--L59), FrozenGemma-L0-5-thin (L0--L5), Gemma-DT (§9), AGCN/LIMe/KV-cache-memory/HR (§10), multi-task (Appendix L) | Gemma 4 31B, 6 layers | ~2.93B |
| Frozen Gemma slice — reduced (§4.5 minimal model) | FrozenGemma-L25-27-thin (L25--L27) | Gemma 4 31B, 3 layers | ~1.46B |
| Frozen Gemma slice — single layer | FrozenGemma-L27-thin (L27 only) | Gemma 4 31B, 1 layer | ~488M |

The 2.93B figure is the canonical L24--L29 slice cited throughout. Reduced-slice experiments (FrozenGemma-L25-27-thin, FrozenGemma-L27-thin) test §4.5's minimum-viable interface claim. The original NTM baseline (LSTM-NTM-small) and the parameter-matched LSTM baseline (LSTM-matched) use no Gemma at all — these are the "zero frozen" comparisons against which the borrowed-geometry effect is measured.

**Baseline discipline.** All within-project citations use `docs/BASELINES.md @ f257032`, computed by `scripts/compute_baselines.py`. Numbers are best-checkpoint. Legacy pre-2026-04-18 reports used final-step means and were recomputed.

---

## 3. The exaptation finding

### 3.1 Independent protocol 1 — text-activation probing

For 95 diverse English sentences, we compute each head's attention pattern and score it on eight dimensions; the three load-bearing for §5.2 (account for 90% of single-function classifications) are:

- **TxtCopy**: attention to tokens that match current token's lemma/type.
- **Induction**: attention to tokens following a previous occurrence of current token.
- **PrevToken**: attention to the immediately preceding token.

The remaining five (ContentSim, BOS-sink, PositionalStride, Entropy, MeanDistance) play a minor role; full feature definitions in App D. Each per-head score is divided by the slice-wide mean. Ratios above 1.5× indicate a single-function head.

Top copying heads in the L24–L29 slice:

| Head | TxtCopy | Ratio to slice baseline |
|---|---:|---:|
| L24.17 | 0.557 | 3.9× (slice max) |
| L26.8 | 0.545 | 3.8× |
| L25.29 | 0.528 | 3.7× |
| **L26.28** | 0.524 | **3.7×** (4th of 192) |
| L27.28 | 0.365 | 2.6× |
| L27.3 | 0.244 | 1.7× |
| L27.2 | 0.239 | 1.7× |

L26.28 is 4th-highest TxtCopy in the slice; the three heads above it (L24.17, L26.8, L25.29) are not among the four named in §3.3 because they are not also #1 or #2 ablation-critical on any task. The dual-measurement (text probe + ablation) is the load-bearing test, not the text-probe ranking alone.

### 3.2 Independent protocol 2 — task ablation

For each working supervised task, we wrap the frozen slice in a minimal interface (113K–6.1M trainable) and train to 50k steps. For each of the 192 attention heads $h$ in the slice, we measure the ablation impact
$$
\Delta_h(\ell) \;=\; \mathrm{err}\!\big(f_{[h\leftarrow 0]};\,\ell\big) \;-\; \mathrm{err}\!\big(f;\,\ell\big),
$$
where $f$ is the trained model, $f_{[h\leftarrow 0]}$ zeroes head $h$'s output-projection column, and $\mathrm{err}(\cdot;\ell)$ is best-checkpoint per-bit error at evaluation length $\ell$. A head is *critical* for task $t$ at length $\ell$ if $\Delta_h(\ell) > 0.03$.

Per-task #1 and #2 critical heads (per-bit error $\Delta$ at key length):

| Task | #1 head | #1 $\Delta$ | #2 head | #2 $\Delta$ |
|---|---|---:|---|---:|
| Copy (L30) | L27.28 | +0.244 | **L26.28** | **+0.221** |
| Associative recall (L30) | L27.2 | +0.097 | — | — |
| Binary addition (L30) | L27.28 | +0.215 | L27.3 | +0.172 |
| 1D CA Rule 90 (L20) | L27.3 | +0.221 | L28.2 | +0.122 |

### 3.3 The cross-measurement table — the central result

| Head | Text probe (on English) | Task ablation (on non-language) | Function |
|---|---|---|---|
| **L26.28** | TxtCopy = 0.524 (3.7×) | #2 critical for binary copy, $\Delta$=+0.221 | Token copying |
| **L27.28** | TxtCopy = 0.365 (2.6×) | #1 copy (+0.244), #1 addition (+0.215) | Token copying |
| L27.2 | TxtCopy = 0.239 (1.7×) | #1 AR (+0.097) | Token matching |
| L27.3 | TxtCopy = 0.244 (1.7×) | #1 CA R90 (+0.221) | Token matching |

The same individual heads, named by two independent measurement protocols on two different input distributions, doing the same kind of computation in two different domains.

![Exaptation scatter — named heads appear in the upper-right quadrant](figures/fig1_exaptation.pdf){width=100%}

**Figure 1. Computational exaptation.** *Each point is one (layer, head) × (task) critical ablation. X-axis: head's TxtCopy probe score on 95 English sentences, as a ratio to the L24–L29 slice mean. Y-axis: head's task-ablation impact $\Delta$ (per-bit error increase when the head is zeroed) on one of four non-language tasks. Stars mark the four named heads. L26.28 scores 3.7× slice baseline on English text (4th of 192 heads) and ranks #2 critical for binary copy at $\Delta$ = +0.221. L27.28 scores 2.6× on text and ranks #1 critical on both copy and addition. Two independent measurements, two different input distributions, same heads.*

### 3.4 Base-rate honesty

The four #1 ablation-critical heads involve only **three distinct heads** (L27.28 is #1 for both copy and addition). Under naive independence with TxtCopy modal at 41% of critical pairs, three-of-three classifying as TxtCopy is base-rate $\approx 6.9\%$ — distinguishable from random, not overwhelming. The sharp single-head cases (L27.28 at 2.6×, L26.28 at 3.7×) carry the load-bearing claim. The 47/52 split between single-function and superposed critical pairs (§5.2) is consistent with the prediction of superposition theory \citep{elhage2022toy}: features whose pretraining importance and dimension-budget overlap permit it crystallize into clean directions; features that don't remain in superposition. TxtCopy, Induction, and PrevToken accounting for 90% of single-function classifications (§5.2) is itself a finding — these are the primitives pretraining most strongly localizes. App D details the 141-pair distribution.

### 3.5 Scope: dual-measurement protocol applies to supervised tasks; layer-task interaction across modalities

The dual-measurement (text-probe + task-ablation) identifies named heads on the four supervised tasks (copy, AR, CA R90, addition) where the per-bit error metric is well-defined and individual head ablations have clean single-token effects. Across the cross-modality transfer experiments (§9), layer-task interaction is observed:

- **OGBench cube-double-play-task1** (§9.2): recruits **L26** (in the §3 named-head triple, where L26.28 is the #1 named head). L26 single-layer pretrained Gemma reaches mean 60.22\% at $n=3$; L24 reaches 42.44\%. Cube-task1 partially aligns with the §3 mechanism.
- **OGBench scene-play-task1** (§9.1) and **D4RL Walker2d** (§9.4): recruit **L24** (outside the §3 named-head triple, originally chosen as edge-of-slice control). Single-layer L24 carries each task's transfer signal where the §3 named-head layers do not at the single-layer floor.

The §3 mechanism finding survives on the supervised tasks; it partially extends to cube-task1 (L26 partial); it does not extend to scene-task1 + Walker2d (L24 dominates). **Layer choice for cross-modality transfer is task-dependent and is not predicted by supervised-task ablation alone.** What L24 carries that the §3 protocol does not detect on supervised tasks is open (§14 mechanism-vs-substrate dissociation).

---

## 4. Controls — text-pretraining is what transfers

### 4.1 FrozenRandom-GPT2 — architecture alone is not enough

A frozen 6-layer transformer matching Gemma's slice width (5376), head partition, and — critically — **standard $1/\sqrt{d_k}$ attention scaling**, with random GPT-2 initialization. Two independent seeds.

| Task | FrozenRandom-GPT2 s42 L30 | FrozenRandom-GPT2 s1337 L30 | FrozenGemma-L24-29 mean L30 |
|---|---:|---:|---:|
| Copy | 0.283 | 0.308 | **0.181** (n=6) |
| Addition | 0.380 | 0.379 | **0.209** (n=3) |
| CA Rule 90 | 0.474 (BCE stuck at 0.693) | 0.493 | 0.252 (n=2) |

On CA R90, training loss never leaves BCE-random for the full 50k steps — a clean no-learning signature. On copy and addition, FrozenRandom-GPT2 produces nonzero performance but plateaus substantially above both Gemma and the parameter-matched LSTM. Six data points across three tasks and two seeds. The transformer architecture alone, with random frozen weights, does not support the exaptation finding — pretraining is required.

![FrozenRandom-GPT2 training loss stays at random chance on all three tasks; FrozenGemma-L24-29 and LSTM-NTM-small learn](figures/fig3_frt.pdf){width=100%}

**Figure 3. FrozenRandom-GPT2 architecture-alone control.** *Training-loss trajectories (EMA-smoothed) on CA Rule 90, copy, and addition. FrozenRandom-GPT2 (gray) — a frozen random transformer with standard $1/\sqrt{d_k}$ attention scaling — never escapes the random-chance BCE band on CA R90 (0.693). On copy and addition, FrozenRandom-GPT2 produces some learning but plateaus well above Gemma (red), the parameter-matched LSTM (blue), and the trained matched-capacity transformer (Trained-Transformer, green; CA R90 + copy only — no Trained-Transformer addition run). Six FrozenGemma-L24-29/LSTM-NTM-small/FrozenRandom-GPT2 data points across three tasks × two seeds.*

This closes the confound \citet{naikgupta2021} identified in the FPT lineage.

### 4.2 Capacity — LSTM-matched

A parameter-matched LSTM at 6.1M (hidden 864) closes in-distribution gaps on copy, AR, CA R90 — but loses 492× to FrozenGemma-L24-29 at the training-edge length L20 on CA R90 (n=2 mean ratio), 1.38× on copy (n=6), and is beaten by the distillation result on AR at L30. The exaptation finding is not a capacity artifact.

### 4.3 Full CA R90 control table

| Control   | Backbone                                   | Trainable | L10        | L20         | L30        |
|:----------|:-------------------------------------------|----------:|-----------:|------------:|-----------:|
| **FrozenGemma-L24-29**    | Pretrained Gemma L24–L29                   | 6.1M      | **0.000**  | **0.0002**  | **0.257**  |
| LSTM-matched       | LSTM 864 (param-matched)                   | 6.1M      | 0.0003     | 0.066       | 0.287      |
| LSTM-NTM-small        | LSTM 256 (Graves)                          | 0.56M     | 0.241      | 0.335       | 0.403      |
| FrozenGemma-L24-29-random        | Random Gemma (scaling confound, see below) | 6.1M      | 0.278      | 0.362       | 0.481      |
| FrozenRandom-GPT2 s42   | Frozen random transformer, $1/\sqrt{d}$            | 6.1M      | 0.422      | 0.459       | 0.474      |
| FrozenRandom-GPT2 s1337 | (replication)                              | 6.1M      | 0.462      | 0.486       | 0.493      |
| Identity        | Identity pass-through + LN                 | 6.1M      | 0.484      | 0.496       | 0.496      |

Random-chance per-bit error = 0.500. *FrozenGemma-L24-29-random caveat:* Gemma's attention uses `attention_scaling = 1.0` instead of standard $1/\sqrt{d_k}$; at random init this produces near-one-hot attention distributions — a pathology of Gemma's specific choice, not a general transformer property. FrozenGemma-L24-29-random is therefore structurally unfalsifiable as an architecture-alone control; FrozenRandom-GPT2 (standard scaling) is the clean control.

![CA Rule 90 length generalization — narrow-band advantage](figures/fig2_ca_narrow_band.pdf){width=100%}

**Figure 2. Length-OOD profile on CA Rule 90.** *Left: best-checkpoint per-bit error vs. sequence length for seven controls, trained on lengths 3–20 inclusive. Green band marks the training-edge length L20 (top of in-distribution range; first strictly-OOD length is L21+). **Trained-Transformer** is a matched-capacity from-scratch trained transformer (6.36M, $1/\sqrt{d_k}$ scaling, n=2 seeds, run at its best lr=1e-4); other controls at canonical lr=3e-4. Right: per-bit error ratio of each alternative to FrozenGemma-L24-29. Training-edge (L20) advantage survives both controls — FrozenGemma-L24-29 beats LSTM-matched by 492× (n=2 mean) and matched-capacity Trained-Transformer by 148× at L20. At L30 (1.5× training width, OOD) the picture flips: Trained-Transformer beats FrozenGemma-L24-29 by 1.54× — the L30 advantage is a capacity artifact, the L20 training-edge advantage is not. Closes §12 limit 3 for CA R90.*

### 4.4 LR robustness (addresses Naik--Gupta directly)

Advantage widens at lower LR (1.88× at lr=1e-4 vs 1.56× at canonical lr=3e-4). At LSTM-NTM-small's best LR (lr=1e-3, L30=0.348), FrozenGemma-L24-29 at lr=3e-4 (0.252) still wins 1.38×. Not a hyperparameter artifact within the tested range. Caveat: matched-capacity LR sweep vs LSTM-matched (6.1M) and FrozenGemma-L24-29 at lr=1e-3 not run before compute shutdown. Full table + Figure 9 in App C.

### 4.5 Adapter capacity is not load-bearing

The remaining alternative on the trainable side: what if the NTM adapter --- not the frozen substrate --- is doing the computation? Three results rule this out.

*Memory-slot sweep.* Under random mem-bias initialization, N=1, N=4, and N=128 reach indistinguishable best-checkpoint L30 on associative recall (0.050, 0.050, 0.052) and on copy. Nominal NTM memory capacity has no measurable effect.

*Addressing collapse.* Per-timestep inspection of trained NTM attention shows convergence to 1--2 active slots regardless of N. At N=4 the read/write distributions become uniform [0.25, 0.25, 0.25, 0.25] every timestep with no performance loss; at N=128 attention concentrates on one or two fixed slots.

*Removal.* The FrozenGemma-L24-29-thin configuration replaces the NTM with a linear decoder. FrozenGemma-L25-27-thin further reduces the frozen slice from 6 layers to 3 and total trainable count to ~113K. L30 matches the full NTM configuration on copy and associative recall. A 113K-parameter linear interface around three Gemma layers reproduces the 6.1M NTM-pipeline behavior.

| Configuration | Trainable | Copy L30 | AR L30 |
|---|---:|---:|---:|
| FrozenGemma-L24-29 (Gemma + FiLM + NTM N=128, canonical) | 6.1M | 0.156 | 0.052 |
| FrozenGemma-L24-29 NTM N=4 (capacity-ablated) | 6.1M | 0.147 | 0.050 |
| FrozenGemma-L24-29 NTM N=1 (capacity-ablated) | 6.1M | --- | 0.050 |
| FrozenGemma-L24-29-thin (Gemma + linear decoder, no NTM) | ~500K | 0.193 | 0.048 |
| FrozenGemma-L25-27-thin (3 Gemma layers + linear, no NTM) | ~113K | 0.225 | 0.057 |

Scaling the adapter up (NTM N=128, 60M transformer adapter §5.5) does not help; scaling it down (linear decoder, 3-layer slice) does not hurt. The trainable interface is a conduit, not the computation. This rules out the adapter-does-the-work alternative for the head-identification finding (§3): if the adapter were the computer, the head-ablation criticality would not localize to specific Gemma heads.

**The NTM result is what converts the borrowed-geometry hypothesis from a claim about features into a claim about computation.** Without §4.5, one could read §3 as "pretrained features plus a capable trainable head solves non-language tasks" — Naik--Gupta's reading of FPT. With §4.5, the trainable interface is thin and the frozen substrate is where the work happens. Whether that work \emph{transfers} on a given task — i.e. whether the resulting pipeline beats matched-capacity from-scratch alternatives — is a separate question, addressed in §4.6.

### 4.6 Matched-capacity trained transformer (CA R90 + copy + AR + Dyck-2)

The reviewer-anticipated objection in §12 limit 3 — *"a matched-capacity from-scratch trained transformer might close the gap"* — is directly testable. We trained Trained-Transformer, a 6.36M-parameter from-scratch pre-LN transformer (2 layers, $d{=}512$, 8 heads, FFN 2048, GELU, standard $1/\sqrt{d_k}$ attention, causal mask), wrapped in the same NTM(N=128, M=20) + linear decoder used for LSTM-NTM-small/LSTM-matched/FrozenGemma-L24-29/FrozenGemma-L24-29-thin. Identical training protocol (AdamW, weight\_decay 0.01, warmup 500, grad-clip 10, batch 32, 50k steps) per task. Two seeds (42, 1337). LR sweep $\{1\mathrm{e}{-4}, 3\mathrm{e}{-4}\}$ following §4.4 convention. All numbers best-checkpoint per `scripts/compute_baselines.py`.

**Headline.** Frozen-Gemma transfer survives Trained-Transformer on AR and CA R90 narrow-band. It does not survive Trained-Transformer on copy, Dyck-2, or CA R90 mid-band.

| Task | Best frozen-Gemma | Trained-Transformer best (lr=1e-4, $n=2$) | Verdict |
|---|---:|---:|---|
| **CA R90 L20** | FrozenGemma-L24-29 0.0001 | 0.0217 | **FrozenGemma-L24-29 wins 217×** |
| **CA R90 L30** | FrozenGemma-L24-29 0.257 | 0.164 | Trained-Transformer wins 1.57× |
| **Copy L30** | FrozenGemma-L24-29-thin 0.193 | 0.068 | Trained-Transformer wins 2.85× |
| **AR L30** | **FrozenGemma-L24-29 0.051** | 0.432 | **FrozenGemma-L24-29 wins 8.7×** |
| **Dyck-2 L30** | FrozenGemma-L24-29-thin 0.027 | 0.0011 | Trained-Transformer wins 25× |
| CA R110 L30 | FrozenGemma-L24-29 0.169 | 0.071 | Trained-Transformer wins 2.4× |

#### 4.6.1 Associative recall — pretraining is load-bearing

FrozenGemma-L24-29 mean L30 = 0.0505 ($n=2$). Trained-Transformer lr=1e-4 best L30 = 0.4316 ($n=2$ mean 0.4395) — barely better than the FrozenRandom-GPT2 random-frozen baseline (FrozenRandom-GPT2 L30 = 0.4570). Across all six eval lengths {L4, L8, L12, L16, L20, L30}, Trained-Transformer remains near random (best L4 = 0.052, random everywhere else). At L30: FrozenGemma-L24-29 beats Trained-Transformer by $8.7\times$ and beats LSTM-NTM-small LSTM by $7.7\times$. A 6.36M from-scratch trained transformer cannot solve associative recall under our protocol; a frozen Gemma slice with a thin interface can. AR is the cleanest case for the load-bearing role of text-pretraining.

#### 4.6.2 Copy — frozen-Gemma advantage collapses

Trained-Transformer lr=1e-4 mean L30 = 0.0677 vs FrozenGemma-L24-29-thin 0.193: **Trained-Transformer wins $2.85\times$**. Best seed s42 L30 = 0.056 ($3.4\times$ over FrozenGemma-L24-29-thin). At length-OOD {L60, L80, L100, L120}, Trained-Transformer also matches or slightly beats FrozenGemma-L24-29-thin. A 2-layer trained transformer at matched capacity solves copy more cleanly than the frozen pipeline; the frozen-Gemma copy advantage over LSTM-matched was a finite-LR / finite-capacity LSTM artifact. The §3 head-identification finding (L26.28 TxtCopy = 3.7$\times$ slice baseline, ablation $\Delta$ L30 = +0.221 on binary copy) is independent --- those are facts about the frozen network --- but the transfer-helps consequence does not generalize past matched-capacity LSTMs to matched-capacity trained transformers.

#### 4.6.3 Dyck-2 — frozen-Gemma plateau is not architectural

Trained-Transformer lr=1e-4 mean L30 = 0.0011 ($n=2$). This beats:
- LSTM-NTM-small LSTM mean (0.0036) by $3.3\times$
- FrozenGemma-L24-29 frozen Gemma s42 (0.0241) by $22\times$
- FrozenGemma-L24-29-thin mean (0.0271) by $25\times$
- FrozenGemma-L20-37-thin mean (0.0364) --- the deepest paper-tested frozen-Gemma stack --- by $33\times$

A 2-layer trained Trained-Transformer at one-third the compute of the 18-layer frozen control reaches $33\times$ lower L30. The Dyck-2 plateau is therefore specific to *frozen-language-pretrained-mid-band weights*, not a property of the transformer-stack-on-causal-mask architecture. §6.1 develops the framing.

#### 4.6.4 CA R90 narrow-band L20 holds; mid-band L30 flips

| Length | FrozenGemma-L24-29 ($n=2$) | LSTM-matched ($n=1$) | Trained-Transformer @ lr=3e-4 ($n=2$) | Trained-Transformer @ lr=1e-4 ($n=2$) | FrozenGemma-L24-29 vs Trained-Transformer-best |
|---:|---:|---:|---:|---:|---:|
| L10 | 0.0000 | 0.0003 | 0.4141 | 0.0030 | FrozenGemma-L24-29 wins |
| **L20** | **0.0001** | 0.0661 | 0.4580 | **0.0217** | **FrozenGemma-L24-29 wins 217×** |
| L30 | 0.2566 | 0.2869 | 0.4719 | **0.1638** | Trained-Transformer wins 1.57× |
| L40 | 0.3470 | 0.3519 | 0.4779 | 0.2826 | Trained-Transformer wins 1.23× |
| L60 | 0.4194 | 0.4098 | 0.4858 | 0.4329 | tied |

At canonical lr=3e-4, Trained-Transformer s1337 diverges (gradient norm 49--87, clipped at 10) and Trained-Transformer s42 stays at FrozenRandom-GPT2 plateau --- at the paper-default LR, even a fully-trainable matched-capacity transformer fails CA R90. This strengthens §4.1: at the LR where FrozenGemma-L24-29 is stable, both architecture *and* pretraining are required. At Trained-Transformer's best LR (lr=1e-4), Trained-Transformer learns and exceeds both FrozenGemma-L24-29 and LSTM-matched at L30 onward; FrozenGemma-L24-29 still wins at L20 by $217\times$. The narrow-band length-OOD advantage is therefore *not* an LSTM-specific artifact --- it survives the strongest matched-capacity trained-transformer control on this task.

R110 outlier: at lr=3e-4 the same Trained-Transformer beats FrozenGemma-L24-29 on R110 at L30 (0.071 vs 0.169), counter to R90 ordering. We note this without extending the paper-level claim to R110.

**Honest caveats.** Trained-Transformer training is oscillatory --- best-ckpt L30 = 0.130 (s42) vs final-step L30 = 0.404 (s42, copy). We use best-checkpoint per the protocol applied to FrozenGemma-L24-29/LSTM-matched; without it, Trained-Transformer looks substantially worse. Seed variance is also large. No LR scheduling was tested. Source: `docs/BASELINES.md @ f257032` (CA R90) and the Trained-Transformer-tasks regeneration; raw runs at `results/CA_MT_r90/`, `results/CA_MT_r90_lr1e4/`, `results/MT_copy/`, `results/MT_assoc_recall/`, `results/Dyck_MT/`.

---

## 5. Generalization of the exaptation finding

### 5.1 141-pair sweep — sparse task-specific criticality

| Task | Heads with $\Delta$ > 0.05 | Fraction of 192 slice heads |
|---|---:|---:|
| AR (L30) | 1 | 0.5% |
| CA R90 (L20) | 28 | 14.6% |
| Copy (L30) | 42 | 21.9% |
| Addition (L30) | 70 | 36.5% |

AR is extreme — one head carries the task. Across four tasks, 141 (task, head) critical pairs total.

![Head-ablation criticality across 192 heads × 4 tasks](figures/fig7_head_heatmap.pdf){width=100%}

**Figure 7. Sparse, task-specific criticality.** *Head-ablation impact $\Delta$ per task, normalized by task-maximum (reveals pattern, not magnitude). Each panel is 6 layers × 32 heads = 192 heads. The #1 critical head per task is labeled; top-3 circled. Different tasks select different dominant heads on the same physical layer L27 — L27.28 for copy and addition, L27.2 for AR, L27.3 for CA R90.*

### 5.2 47% of critical pairs have a single dominant language function

Of 141 critical (task, head) pairs at threshold, 67 (47.5%) have a single dominant language function above 1.5× slice baseline. Three primitives (TxtCopy, Induction, PrevToken) account for 90% of single-function classifications.

**The other 52%** are above slice baseline on multiple primitives but lack a single clean classification. The exaptation pattern is real but partial — it does not account for every critical head, only for a characterizable subset. The sharp single-head cases (§3) are where the pattern is clearest.

### 5.3 L27 as task-routing layer

L27 hosts different dominant heads for different tasks: L27.28 for copy/addition, L27.2 for AR, L27.3 for CA. Same physical layer, different heads for different computational primitives. The layer acts as a task-specific routing substrate — one physical position in the slice hosts multiple exapted functions.

### 5.4 Full-rank geometry

Per-head SVD on Q, K, V, O, MLP shows high effective rank: ~50% of singular values needed for 90% spectral energy; truncating output projections to top 256 (~5% of full rank) collapses task performance to random chance. Critical heads use high-dimensional geometry even though only a sparse subset is recruited. Separately, a 60M adapter memorizes GoL training distribution near-zero while failing OOD (Sokoban BC reproduces, 60%→0% held-out) — high-rank capacity supports memorization-without-generalization, distinct from exaptation. App J details.

### 5.5 What doesn't matter

- **Layer ordering < row ordering.** Row-shuffle within weight matrices destroys task performance more than layer-shuffle. Exapted computation is encoded in weight-row geometry.
- **Depth beyond 6 layers doesn't help.** 6L $\rightarrow$ 12L $\rightarrow$ 18L does not break boundaries.
- **Interface scaling beyond 60M doesn't help** on Dyck-2 / GoL.
- **Recurrent depth actively hurts** working tasks (copy K=8 L30 = 0.434 vs K=1 L30 $\approx$ 0.18).

The substrate is a **one-pass feature-extraction library of exapted circuits**, not an iterative universal computer.

---

## 6. Coverage boundaries of the exapted primitives

### 6.1 The Dyck-2 plateau — frozen-LM-mid-band-specific, not architectural

Pre-registered. Prediction B (frozen-Gemma does not help) confirmed before any Dyck-2 run.

| Method | Trainable | Best-ckpt L30 | n |
|---|---:|---:|---:|
| LSTM-NTM-small (LSTM+NTM) | 558K | 0.0037 | 2 |
| FrozenGemma-L24-29-thin (Gemma+linear residual) | 113K | 0.0271 | 2 |
| FrozenGemma-L24-29 (Gemma+FiLM+NTM) | 6.1M | 0.0241 | 1 |
| FrozenGemma-thin (L24-29 / L24-35 / L20-37) | 113K | 0.032 / 0.032 / 0.036 | 2 each |
| Scale-interface (60M adapter) | 60M | 0.0265 | 1 |
| HR (per-head routing) | 113K + gates | 0.029 | 1 |
| LIMe (K/V cross-attention) | 2.9M | 0.032 | 2 |
| Recurrent depth K=2 / 4 / 8 | 113K | 0.027 / 0.033 / 0.032 | 1 each |
| **Trained-Transformer (matched-capacity from-scratch transformer; §4.6)** | **6.36M** | **0.0011** | **2** |

Five independent extraction surfaces on the frozen substrate, plus three frozen-stack depths (6L / 12L / 18L), all plateau at L30 $\in [0.024, 0.036]$. A 0.56M LSTM reaches 0.0036 ($\sim 7\times$ lower); a 6.36M from-scratch trained transformer reaches 0.0011 ($\sim 25\times$ lower than the best frozen run, $33\times$ lower than the deepest 18L frozen stack). The plateau is therefore real *for frozen-language-pretrained mid-band weights*, but it is not architectural: a matched-capacity trained transformer at one-third the compute of the deepest frozen control cracks the same task by an order of magnitude.

The cross-surface and cross-depth plateau on frozen Gemma is informative about *what the pretrained weights encode*, not about *what transformer architectures can compute*. Two candidate accounts that the data does not yet distinguish:

1. *Coincidence.* Dyck-2 is intrinsically easy for matched-capacity sequence models, and the LSTM and trained-transformer numbers are independent successes; frozen Gemma is the outlier because pretrained mid-band weights happen to lie elsewhere.
2. *Anti-prior.* Natural-language pretraining shapes mid-band weights toward implicit-hierarchy (constituents, agreement) but away from balanced-bracket / explicit-stack structure, actively blocking the Dyck-2 solution path. Singular Learning Theory (Appendix M) gives this a possible formalization: the loss-landscape singularities induced by language pretraining may be incompatible with the basin a trained transformer finds for Dyck-2.

Distinguishing (1) from (2) requires a third measurement: an *un-pretrained* Gemma-architecture transformer at matched depth, or a controlled fine-tune of frozen Gemma on Dyck-2 to test whether the plateau persists under gradient access. Neither was run.

![Dyck-2 plateau — frozen-LM-specific, not architectural](figures/fig4_dyck.pdf){width=85%}

**Figure 4. Dyck-2 plateau on frozen Gemma; cracked by matched-capacity trained transformer.** *Dyck-2 L30 best-checkpoint per-bit error across 12 methods. All five extraction surfaces on frozen Gemma plus three frozen-stack depths cluster in the 0.024--0.036 band. LSTM 256 (0.56M) and matched-capacity trained Trained-Transformer (6.36M) both reach the band's lower edge or below. The frozen-Gemma plateau is robust across surface and depth but is not an architectural ceiling.*

### 6.2 The GoL ceiling (4-surface)

2D Game of Life, Hilbert and raster encodings:

| Method | Best L8 (Hilbert) | n |
|---|---:|---:|
| LSTM-big (6.07M LSTM) | 0.050 | 1 |
| **FrozenGemma-L24-29** (6.1M Gemma) | **0.213** | 1 |
| HR per-head | 0.261 | 1 |
| LIMe K/V | 0.322 | 1 |
| AGCN | 0.286 | 2 |

Four surfaces, all plateau. AGCN is the sharpest negative — it gives direct access to the substrate's 192 attention-score matrices as graph adjacencies, and still fails. Exapted 1D text-sequential primitives do not compose into 2D spatial neighborhood computation.

### 6.3 Continuous-valued time series

NARMA-10, Mackey-Glass $\tau{=}17$, Lorenz-z. On NARMA-10 and MG, frozen Gemma $\approx$ Echo State Network and LSTM beats both (NARMA-10 L2000 NRMSE: LSTM 0.34, ESN 0.85, Gemma 0.87; MG L2000: LSTM 0.003, ESN 0.051, Gemma 0.122). On Lorenz-z, only LSTM and ESN were run (LSTM 0.018, ESN 0.034). LSTM advantage over ESN ranges 1.9× (Lorenz) to 15.5× (MG). Exapted discrete-token primitives do not support smooth continuous regression.

### 6.4 D4RL HalfCheetah / Hopper — precision continuous control

| Env | Gemma-DT best | DT \citep[][]{chen2021decision}) | BC | IQL |
|---|---:|---:|---:|---:|
| HalfCheetah-medium-v2 | 37.7 | 42.6 | 42.6 | 47.4 |
| Hopper-medium-v2 | 47.7 (peak 30k, then collapse) | 67.6 | 52.9 | 66.3 |

HalfCheetah: 89% of DT. Hopper: catastrophic collapse post-40k, consistent with known offline-RL instability. Exapted primitives do not provide the fine-continuous-control precision HalfCheetah demands or the compounding-error recovery Hopper demands. (Walker2d is the exception — §9.)

### 6.5 Addition carries — reclassified to boundary

Best-ckpt + n=3: LSTM-NTM-small mean L30 = 0.195 vs FrozenGemma-L24-29 mean L30 = 0.209 — LSTM beats by 7%. Earlier "geometry wins addition" claim was a final-step artifact at smaller $n$. Exaptation still applies (L27.28 is #1 critical head per §3) but decoding precision at OOD fails: exapted heads identify position and suggest carry values; the decoder cannot compose this into zero-error multi-bit propagation. Per-seed table in App A.

### 6.6 Memorization ceilings — Sokoban, MiniGrid, Pong

- **Sokoban BC**: 4× action-accuracy speedup; 0% held-out solve rate across all architectures (FrozenGemma-L24-29-thin 60% training / 0% held-out). Memorization without generalization.
- **MiniGrid MultiRoom-N4-S5**: LSTM-NTM-small beats FrozenGemma-L24-29 by 1.4% at 10-envs. Environment-OOD generalization outside exapted coverage.
- **Pong BC**: all architectures hit ~74% action-accuracy ceiling (LSTM-NTM-small 6.2M = FrozenGemma-L24-29-thin 742K = Trained-Transformer 30M). Task data-bound; Trained-Transformer 30M-transformer comparison is the one matched-compute trained-transformer baseline we ran (§12). Null result; data quality is the bottleneck.

### 6.7 The unified boundary statement

The substrate supports token-matching primitives and pattern-completion with bounded length-OOD radius. It does not support (a) unbounded state accumulation (Dyck), (b) 2D relational computation (GoL), (c) smooth continuous regression (reservoir, precise addition, HalfCheetah precision), (d) environment-OOD generalization (MiniGrid, Sokoban rollout), (e) stable recovery under compounding error (Hopper).

The boundary runs along a **pattern-completion vs precision-regression** axis, not along discrete/continuous. Walker2d (§9.3) and OGBench scene-play-task1 (§9.1) sit on the pattern-completion side and produce DT-parity / SOTA-beating results. OGBench cube-double-play-task1 (§9.2) is more demanding; the borrowed-geometry pipeline does not beat published GCIQL absolutely, but pretrained-vs-random-Gemma isolation is +59pt — the substrate contributes substantially even when absolute performance loses to a task-tuned baseline.

**What the boundaries do NOT say.** We have not proven the substrate *lacks* these capabilities — only that current extractions do not surface them through exapted primitives. The Dyck-2 five-surface case is the strongest structural case; others rest on fewer tested surfaces.

![Task coverage along pattern-completion vs precision-regression axis](figures/fig11_axis.pdf){width=100%}

**Figure 11. Coverage map.** *Every task placed along the pattern-completion vs precision-regression axis. Green = positive, red = negative, yellow = memorization-without-generalization, gray = null / data-bound ceiling, teal = positive at n=1. All positives lie on the pattern-completion side; all negatives on the precision-regression side. Exapted text-copying primitives compose for pattern completion but not for precision regression.*

---

## 7. Behavioral consequences of the exaptation hypothesis

### 7.1 Prediction — sample efficiency on copy-family tasks (vs LSTM)

If exapted heads provide ready-made text-copying primitives, the trainable interface has less to learn from scratch on non-language copy-family tasks than on tasks that can't reuse copying primitives.

Observed (step-to-threshold computed from per-step `metrics.json` eval trajectories; threshold = first step at which per-length error first crosses below 0.01):

| Task | FrozenGemma-L24-29 reaches <0.01 | LSTM matched step | Speedup |
|---|---:|---:|---:|
| Copy (L10) | ~4k (n=3 seeds, all 4k) | ~13k (LSTM-NTM-small, mean of s42=12k, s1337=14k) | ~3× |
| Associative recall (L4) | ~2k (n=2 seeds) | does not cross 0.01 within 50k (final 0.060) | LSTM does not converge under our protocol |
| 1D CA R90 (L10) | ~12k (mean of s42=16k, s1337=8k) | ~24k (LSTM-matched 6.1M, s42 only) | ~2× |
| Binary addition (L10) | ~17k (n=3, mean of s42=14k, s99=24k, s1337=14k) | ~12k (n=2, both 12k) | LSTM-NTM-small beats FrozenGemma by ~1.4× |

Mixed: FrozenGemma wins copy and CA R90 in-dist sample efficiency by ~2–3×, dominates AR (LSTM cannot solve AR under this protocol), and *loses* binary addition. Addition consistent with §6.5 reclassification to boundary. The remaining wins are consistent with exapted primitives reducing the trainable-interface search on copy-family in-distribution behavior.

**Scope.** This is a vs-LSTM claim. Against the matched-capacity from-scratch trained transformer (Trained-Transformer, §4.6.2), the picture is mixed: on copy and Dyck-2 the sample-efficiency advantage does not generalize past LSTM (Trained-Transformer matches or beats FrozenGemma-L24-29/FrozenGemma-L24-29-thin at the L30 best-checkpoint metric); on AR the advantage strengthens (Trained-Transformer cannot solve AR at all under our protocol). We did not run a wall-time matched-budget sample-efficiency comparison vs Trained-Transformer at fixed compute.

**Caveat** (important): on Sokoban BC, action-accuracy shows 4× speedup but rollout solve rate is 0\% held-out across all architectures (§6.6). High-rank capacity supports training-set memorization indistinguishable from generalization at the per-action level. Sample-efficiency claims require held-out generalization evaluation.

### 7.2 Prediction — narrow-band length-OOD

If exapted heads compose primitives that bounded training examples don't fully exercise, we predict OOD generalization past training width — but only within the radius over which the composed primitives remain valid.

Observed on CA R90 (training distribution: lengths 3–20 inclusive; FrozenGemma-L24-29 n=2, LSTM-matched n=1):

| Length | Regime | FrozenGemma-L24-29 (6.1M frozen Gemma) | LSTM-matched (6.1M LSTM) | Ratio |
|---:|---|---:|---:|---:|
| L10 | in-dist mid | 0.0001 | 0.0003 | 4× |
| **L20** | **training-edge (in-dist top)** | **0.0001** | **0.0661** | **492×** |
| L30 | 1.5× training width (OOD) | 0.257 | 0.287 | 1.12× |
| L40 | 2× training width (OOD) | 0.347 | 0.352 | tied |
| L60 | 3× training width (OOD) | 0.419 | 0.410 | tied (LSTM marginal) |

The headline 492× ratio is at the training-edge length (L20), not strictly past-training-width. The first strictly-OOD row is L30 at 1.12×. Read together: FrozenGemma generalizes to the top of the training-length range while LSTM-matched does not (LSTM-matched does not internalize full-length CA R90 under our protocol — additional training to 50k does not close the L20 gap), and the OOD radius past the training boundary is short (1.12× at L30, tied by L40). This is a "training-coverage + short OOD radius" effect, not a wide-radius OOD generalization claim. Vs the matched-capacity from-scratch trained transformer (Trained-Transformer, 6.36M, §4.6.4) the L20 ratio is 217× at Trained-Transformer-best LR — the effect survives matched-capacity trained-transformer control.

On CA Rule 110 the narrow-band advantage flips at Trained-Transformer-best LR (§4.6.4): FrozenGemma-L24-29 narrowly leads at L20 but Trained-Transformer beats FrozenGemma-L24-29 at L30 by 2.4×. Associative recall shows the strongest pretraining-load-bearing effect (§4.6.1, FrozenGemma-L24-29 vs Trained-Transformer 8.7×) but is not a length-OOD finding — it is an in-distribution-difficulty finding.

### 7.3 Prediction — copy-family replication at seed scale

Copy (directly reuses TxtCopy head L27.28 from §3) should show stable advantage across seeds.

Observed: FrozenGemma-L24-29 copy mean L30 = 0.181, population std = 0.037, n=6 seeds (42, 99, 101, 202, 303, 1337; s404 lost to compute shutdown; data pooled across A5 and A5_smooth_sharp configs as recorded in `docs/BASELINES.md`). LSTM-NTM-small copy mean L30 = 0.249, population std = 0.0005, n=2 (s42, s1337). FrozenGemma-L24-29 wins copy by 1.38×; FrozenGemma-L24-29 (0.181 ± 0.037) and LSTM-NTM-small (0.249 ± 0.0005) std-based CIs non-overlapping.

![Copy n=6 seed replication — non-overlapping CIs](figures/fig8_copy_seeds.pdf){width=65%}

**Figure 8. Copy seed replication.** *Copy L30 best-checkpoint per-bit error per seed. Horizontal bars = per-group mean; vertical lines = ±1 population std. FrozenGemma-L24-29 (n=6) at 0.181 ± 0.037; LSTM-NTM-small (n=2) at 0.249 ± 0.0005. Ratio 1.38×. Confidence intervals non-overlapping. Caveat: LSTM-NTM-small std at n=2 is the population std of two samples and is therefore a tight summary, not a robust spread estimate; the non-overlap conclusion holds even under sample-std (n−1) inflation.*

---

## 8. Exaptation predicts distillation strategy

### 8.1 Setup

Student: 4-layer pre-LN decoder transformer, hidden=256, 5.27M trainable. Teacher: FrozenGemma-L24-29-thin-like pipeline (113K trainable around frozen slice). Joint task + auxiliary alignment loss with three aux variants — **DS-MSE** (learnable $5376{\times}256$ up-projection + L2), **DS-CKA** (unbiased HSIC CKA on Gaussian-projected teacher), **DS-PROC** (orthogonal Procrustes residual via fp64 SVD per batch). Hint pairing: *single* = student final ↔ Gemma L29; *multi* = student L1↔G24, L2↔G26, L3↔G28, L4↔G29. Three-phase schedule (warmup aux-only / joint / fine-tune with $\lambda_{\text{aux}}{=}0.1$). Full formulation App E.

### 8.2 Associative recall — distributed circuit requires multi-hint

§3 shows AR's critical head is L27.2 (single head at low $\Delta$ = +0.097) but §5 shows AR's critical heads spread across L26 / L27 / L29 — a **distributed circuit**. Prediction: multi-hint required; single-hint with fixed-dim projection will fail.

Observed, best-ckpt per-length bit-error:

| Condition | L4 | L8 | L12 | L20 | L30 |
|---|---:|---:|---:|---:|---:|
| Student-only | 0.068 | 0.246 | 0.334 | 0.377 | 0.408 |
| DS-CKA single-hint | 0.356 | 0.397 | 0.405 | 0.415 | 0.443 (harms) |
| DS-PROC single-hint | 0.007 | 0.063 | 0.124 | 0.255 | 0.331 |
| DS-MSE single-hint | 0.0005 | 0.013 | 0.023 | 0.036 | 0.094 |
| DS-CKA multi-hint | 0.002 | 0.009 | 0.019 | 0.040 | 0.106 |
| **DS-PROC multi-hint (s42)** | **0.002** | **0.008** | **0.015** | **0.029** | **0.051** |
| DS-PROC multi-hint (s1337) | 0.002 | 0.009 | 0.037 | 0.079 | 0.144 |
| FrozenGemma-L25-27-thin reference (Gemma online, 113K) | 0.0015 | 0.0073 | 0.0127 | 0.0195 | 0.0415 |

DS-PROC multi-hint at s42 closes AR to within 24% of Gemma online (L30 0.0513 vs 0.0415, ratio 1.24×) at zero Gemma forward at inference. DS-CKA single-hint (256-d alignment only) actively harms. DS-MSE single-hint works via learnable up-projection that recovers the distributed signal. Prediction confirmed.

**Seed sensitivity.** s1337 L30 = 0.144 vs s42 = 0.051. Short-length AR is robust at both seeds (L4 = 0.002); OOD AR is basin-dependent. Honest aggregate: full transfer at short lengths, partial at OOD.

![Associative recall — distillation results](figures/fig5_distill.pdf){width=85%}

**Figure 5. Distillation circuit-prediction.** *AR per-bit error vs. length for the distillation zoo. DS-PROC multi-hint at s42 closes to within 24% of online Gemma (1.24× ratio at L30) at zero Gemma inference cost. DS-CKA single-hint actively harms. DS-MSE single-hint works via learnable up-projection that recovers the distributed signal. AR's distributed circuit requires multi-hint — prediction confirmed at s42, partially at s1337.*

### 8.3 Other tasks — circuit-layout prediction extends

Three additional tasks confirm the localized-vs-distributed prediction:

- **Copy** (localized at L27.28): DS-PROC single-hint L30 = 0.030 (1.2× over Student-only); multi-hint does not improve. Prediction confirmed.
- **CA R90**: DS-PROC multi-hint L30 = 0.138 vs Student-only 0.171 (-19%). Partial.
- **Addition**: DS-PROC L30 = 0.067 vs Student-only 0.085 (-21%). Partial at OOD boundary.

Two supporting findings (App E full detail): (i) aux-loss topology is load-bearing — once aux loss pulls student into a bad basin, task gradients alone cannot escape; (ii) the trained 256-d student holds a *task-adapted projection* of Gemma's task-relevant subspace, not a compressed-Gemma geometry — DS-CKA at 256-d alignment fails, DS-MSE works via up-projection to 5376.

### 8.4 Distill-embed contrastive (App E)

A 27.5M-parameter bidirectional student encoder trained on MS-MARCO BM25-50 triples with DS-PROC multi-hint auxiliary alignment reaches training-set probe InfoNCE 0.087 vs batch-softmax baseline 0.189 (2.2× lower at matched compute). The "dev" probe shares `dev_path == train_path` so the comparison is training-loss-shape, not generalization; MTEB transfer is unmeasured. Cited as training-dynamics evidence that the §8.2 multi-hint pattern reproduces under a contrastive retrieval objective; **not** a retrieval claim. Full setup, caveats, and Figure 10 in App E. Held-out re-eval + MTEB pre-registered.

---

## 9. Practical transfer — text-only weights across modality boundaries

**Scope.** Three transfer modalities, all using the same frozen Gemma 4 31B substrate trained exclusively on text tokens. Input modalities tested here: continuous goal-conditioned manipulation state-action vectors (OGBench), Decision-Transformer-style $(R, s, a)$ token sequences over D4RL locomotion (Walker2d). The trainable interface maps each modality into the substrate's input space; downstream task-specific heads (V/Q/π for IQL, sequence-model wrapping for DT) consume the substrate's output representations and produce actions or values. **The substrate has not been trained on any of these input distributions.**

### 9.1 OGBench scene-play-task1 — published-SOTA win at $n=3$

Pre-registered (`research/2026-04-28_ogbench_iql_cube_double_plan.md`). GemmaIQL: V/Q/π heads over a shared frozen Gemma slice (single layer L24, 488M frozen, 488M parameters not in training-set distribution at any point). Reward / observation / action come from OGBench scene-play-singletask-task1-v0 \citep{park2025ogbench}. lr=1e-4, batch=1024, 100K iters, $n=3$ seeds (42, 1337, 2024). Last-3-eval-mean per OGBench paper Table 2 protocol. NC1 control = same architecture, random-init Gemma weights (matched depth and shape, no pretraining).

| Substrate | $n$ | Last-3-mean | GCIQL per-task (Park 2024 Table 18) | $\Delta$ |
|---|---:|---:|---:|---:|
| **Pretrained Gemma L24** | 3 | **97.33% ± 0.74** | 93% | **+4.33** |
| Random Gemma L24 (NC1) | 3 | 86.89% ± 8.70 | 93% | $-6.11$ |

**Headline.** Frozen text-pretrained Gemma + IQL beats published GCIQL on scene-play-task1 by $+4.33$pt at $n=3$ with std 0.74 — extreme cross-seed consistency, all three seeds independently above 96%. The substrate has only ever processed text tokens; the +4.33 gap is entirely the borrowed-geometry contribution above what the same architecture without pretrained weights achieves. Running episodes confirm real task-solving (ep_len 92--170 of 1000-step max), not trivial-by-default.

**NC1 (random Gemma) reaches 87% on scene-task1**, suggesting scene-play is a regime where IQL + sufficient capacity does most of the work; pretrained advantage is +10.44 over random architecture and +4.33 over published GCIQL. The substrate is not strictly necessary for trainability on this task, but the +4.33pt over the published SOTA is reproducible across seeds.

![OGBench substrate effect — pretrained vs random Gemma, both tasks](figures/fig15_ogbench_summary.pdf){width=100%}

**Figure 13. OGBench substrate isolation (last-3-mean, $n=3$ seeds).** *Left: scene-play-task1. Pretrained Gemma L24 (red) reaches 97.33% mean ± 0.74 std, +4.33pt over published GCIQL (93%, green dashed reference). NC1 random-Gemma (gray) reaches 86.89% — within 10pt, confirming scene-task1 is solvable by IQL + capacity. Right: cube-double-play-task1. Pretrained Gemma L26 (purple, in §3 named-head triple) and L24 (red, edge-of-slice) reach 60.22% / 42.44% mean. NC1 random-Gemma (gray) collapses to 0.89%. Substrate isolation $+59$pt at L26 / $+41$pt at L24. Cube-task1 absolute performance loses to GCIQL (74%); the substrate-vs-random gap is the load-bearing finding.*

### 9.2 OGBench cube-double-play-task1 — substrate isolation

Same setup as §9.1, different task (cube-double-play-singletask-task1-v0). Both layers L24 and L26 tested.

| Substrate | $n$ | Last-3-mean | GCIQL per-task (Park 2024 Table 19) | $\Delta$ |
|---|---:|---:|---:|---:|
| Pretrained Gemma L24 | 3 | 42.44% ± 5.36 | 74% | $-31.56$ |
| Pretrained Gemma L26 | 3 | 60.22% ± 45.87 | 74% | $-13.78$ |
| **Random Gemma L26 (NC1)** | **3** | **0.89%** | **74%** | $-73.11$ |

**The substrate-isolation result is the strongest mechanistic claim in the paper.** Random-init Gemma slice fails entirely on cube-double-play-task1 ($\sim 1\%$ across $n=3$ / 30 evals). Pretrained Gemma at the same depth and shape reaches 42--60\%. **Pretrained-vs-random gap: $+41$pt at L24, $+59$pt at L26.** Architecture without pretraining cannot learn this task at all; pretraining contributes the difference between 1% and 60%.

**Absolute performance loses to GCIQL** (-13.78pt at L26 mean, -31.56pt at L24). The borrowed-geometry pipeline does not beat published SOTA on cube-double-play-task1 absolutely. **What it does demonstrate is the cleanest substrate-specific transfer measurement in the paper**: at matched architecture and matched depth, pretrained text-only weights are doing 41--59pt of work that random weights cannot.

**Layer-task interaction.** L26 wins on cube (n=3 mean 60.22, max 96% at s42) where L24 wins on scene-task1 (§9.1) and Walker2d (§9.4). L26 is in the §3 named-head triple (L26.28); L24 is not. Cube-double-play-task1 is the first transfer task in this paper that recruits the supervised-task-ablation-identified named heads. **The §3 mechanism partially survives on cube; it inverts on scene + Walker2d.** Layer choice for downstream transfer is task-dependent and is itself a sensitive hyperparameter (L26 std at 45.87 across n=3 — one seed collapses; the other two reach 80--96\%).

### 9.3 D4RL Walker2d-medium-v2 — DT-parity at $n=3$

Setup: Gemma-DT replaces Decision Transformer's 3-layer GPT-2 body with frozen Gemma L24--L29. Trainable interface: per-modality linear embeddings (reward / state / action), position embedding, action head, LayerNorm + input-statistics matcher (full layer dimensions in App G). Walker2d trainable: 521,478. DT reference: ~1.2M. Frozen: 2.93B.

Best-checkpoint normalized score across three seeds (full-episode rollouts, 10 episodes per eval):

| Seed | Peak iter | Best-ckpt norm score |
|---:|---:|---:|
| s42 | 20k | 75.8 |
| s1337 | 80k | 75.6 |
| s2024 | 60k | 77.1 |
| **mean ± std** | — | **76.2 ± 0.8** |

All three seeds independently exceed Chen 2021 DT (74.0, ~1.2M trainable) at 521K trainable parameters — roughly $0.43\times$ DT's trainable count. Also exceeds BC (63.9), approaches CQL (72.5) and IQL (78.3).

Peak-iteration distribution is near-uniform across the [20k, 80k] training budget and each seed exhibits a qualitatively distinct collapse profile (early terminal on s42; permanent bimodal oscillation on s1337; late terminal after long oscillation on s2024). Whether Gemma-DT reaches DT-parity at *fewer training steps* than from-scratch DT is open: peak normalized score occurs at iter 20k / 80k / 60k across our three seeds, near-uniform distribution. The offline-RL instability documented in §9.7 — training loss $\approx 0.04$ held constant while eval score swung 0 to 77 across seeds under identical configuration — prevents attributing the s42 early peak to substrate effects rather than seed variance. We do not claim sample-efficiency on Walker2d as a result of this paper; pre-registered for follow-up.

![Walker2d-medium-v2 — n=3](figures/fig6_walker2d.pdf){width=85%}

**Figure 6. Walker2d n=3 result.** *Gemma-DT D4RL normalized score: per-seed best-checkpoint trajectories (s42, s1337, s2024). All three seeds reach DT-parity; peak iterations are dispersed across the training budget. Reference lines: BC (63.9), DT 1.2M (74.0), IQL (78.3). Trainable parameters: 521K (vs DT 1.2M).*

### 9.4 Walker2d frozen-substrate compression — layer-drop curve

Pre-registered (`research/2026-04-27_walker2d_compress_plan.md`). Tier A1 of the substrate-extraction plan: hold all training hyperparameters fixed and shrink the frozen slice from L24--L29 (6 layers, 2.93B) down to single-layer floors. 18 runs total (n=3 × 6 variants). Each cell is best-checkpoint normalized score on walker2d-medium-v2 (10 episodes per eval).

| Frozen slice | Frozen params | Reduction | n | Mean | Std | Spread | Δ vs 6L |
|---|---:|---:|---:|---:|---:|---|---:|
| 6L L24--L29 (baseline) | 2.93B | 1× | 3 | 76.18 | 0.79 | 75.63--77.10 | — |
| **5L L25--L29 (drop L24)** | 2.45B | 1.2× | 3 | **77.84** | **0.62** | 77.13--78.28 | **+1.66** |
| 3L L26--L28 (named-head core) | 1.46B | 2× | 3 | 74.52 | 2.31 | 72.78--77.15 | -1.66 |
| 2L L26--L27 | 977M | 3× | 3 | 75.58 | 3.16 | 71.93--77.63 | -0.60 |
| 1L L27 (§3 universal head layer) | 488M | 6× | 3 | 65.89 | 18.30 | 44.72--76.78 | -10.29 |
| 1L L26 | 488M | 6× | 3 | 65.88 | 15.86 | 47.73--76.49 | -10.30 |
| 1L L24 (edge-of-slice control) | 488M | 6× | 3 | 73.81 | 8.04 | 64.57--79.05 | -2.37 |

**Headline.** Dropping L24 (5L slice, 2.45B frozen, 1.2× substrate reduction) **robustly beats 6L baseline by +1.66 across all three seeds with tighter std (0.62 vs 0.79).** This is the cleanest result on the curve — 5L is monotonically robust where every other variant hits at least one weak seed. Compression to 488M (6×) is achievable at favorable seeds (1L_24 best = 79.05; 1L_27 best = 76.78; 1L_26 best = 76.49) but bimodal: across the three single-layer variants, ~2/3 of seeds match baseline and ~1/3 collapse early (norm 44--65). Single-layer floor exists; reaching it reliably requires more than what fixed-hparam training provides at this capacity.

**Mechanism inversion (pre-registered as H0c FAIL).** L24 was selected as edge-of-slice control — explicitly *not* in the §3 named-head triple (L26.28 / L27.28 / L27.2 / L27.3). The pre-reg decision rule (H0c) stated: "FAIL: L24 ties or beats named layers — §3 mechanism narrative narrows; signal is generic across the slice, not located in named heads." This is what the data shows. At n=3, 1L_24 (mean 73.81, std 8.04) is the *most robust* single-layer slice — 1L_27 (the §3 universal-head layer on supervised tasks) and 1L_26 both have std > 15 and lower means (65.89, 65.88). 1L_24's max (79.05) is also the curve's overall best single-layer score. The Walker2d transfer signal does not localize to the heads identified by ablation on supervised tasks.

This is not a contradiction with §3 — the supervised-task ablation results stand unchanged. It is a statement about the scope of the dual-measurement protocol: what crystallizes into nameable heads under per-bit-error token-prediction ablation does not predict what carries (R, s, a) sequence-modeling signal at single-layer floor. We discuss this dissociation in §14.

**Caveats.** Single-layer rows are bimodal (2/3 robust, 1/3 collapse-early). Reporting both means and best-seed values; the means hide the bimodality, the spreads expose it. The robust 1.2× compression headline (5L) is therefore the load-bearing claim; single-layer parity is real but seed-fragile, and accessing it reliably is open (training-stability mitigations not tested here).

### 9.5 Walker2d Phase 2 — standalone-student distillation (zero Gemma at inference)

Pre-registered (`research/2026-04-28_walker2d_distill_plan.md`). Tier B of the substrate-extraction plan: distill the frozen Gemma teacher into a smaller standalone student that operates with **no Gemma at inference**. Student: 4-layer pre-LN transformer, hidden=256, 28M trainable. Teacher: pretrained 5L slice from §9.4 (the robust 1.2× compression winner). Auxiliary alignment loss: orthogonal Procrustes on hidden states between matched student/teacher layer pairs (multi-hint), aux\_alpha=1.0, cosine LR decay, 100K iterations. Best-checkpoint protocol per §9.7.

| Run | Best norm | Trainable | Frozen at inference | Role |
|---|---:|---:|---|---|
| **D1 distill, cosine, $\alpha{=}1.0$** | **79.97** | 28M | **0** | **Standalone student, beats teacher** |
| E0_5L cosine (teacher) | 78.19 | 521K | 2.45B | Pretrained 5L baseline |
| GemmaDTFast 6L cosine | 74.53 | 521K | 2.93B | Pretrained 6L baseline |
| NC4_5L random Gemma cosine | 63.09 | 521K | 2.45B (random) | Architecture-alone control |
| NC1 random teacher distill | 0.06 | 28M | 0 | Distill from random teacher fails |
| NC2 student-only (no teacher) | 0.04 | 28M | 0 | From-scratch student fails |

**Headline.** A 28M-trainable standalone student, distilled from the pretrained 5L Gemma slice, reaches normalized score 79.97 on walker2d-medium-v2 — beating the in-Gemma teacher (78.19) by $+1.78$pt **at zero Gemma at inference**. Three negative controls falsify alternative explanations: random-Gemma architecture (NC4) hits 63.09 ($-15.10$ vs pretrained), random-teacher distill (NC1) collapses to 0.06, student-only without teacher (NC2) collapses to 0.04. Caveat: the 79.97 is $n=1$ s42 with extreme cross-seed consistency unconfirmed; $n=3$ replication is in flight at submission time. The substrate-isolation result (pretrained 78.19 vs random 63.09 = $+15.10$pt) is at $n=3$.

**What this closes.** The Walker2d FullTrainDT confound (§9.6 limitations: "the 76.2 score could in principle reflect the DT sequence-modeling architecture rather than Gemma-substrate contribution") is now substantially closed. The same architecture under matched cosine schedule (a) without pretraining (NC4) reaches 63.09, (b) distilled from random teacher (NC1) reaches 0.06, (c) without any teacher (NC2) reaches 0.04. Pretrained Gemma weights are necessary; the architecture alone is not sufficient. The deployable-distillation result also resolves the inference-compute-asymmetry caveat (previously $\sim 2{,}400\times$ DT FLOPs; at D1 deployment, dominated by the 28M-parameter student transformer with no Gemma in the inference path). Full Phase 2c apples-to-apples table at `docs/WALKER2D_DISTILL_STABILITY.md`.

### 9.6 Limitations

- **Singletask-task1 scope on OGBench.** §9.1 / §9.2 results are on cube-double-play-singletask-task1-v0 and scene-play-singletask-task1-v0 specifically; multi-goal variants in OGBench Table 2 are pre-registered for follow-up. Compute-parity check vs Park 2024 implementations: matched 100K-iter budget; full hyperparameter table in App G.
- **Cube-task1 absolute loss to GCIQL.** Pretrained Gemma loses 14--32pt to published GCIQL on cube-task1 absolute score. The substrate-isolation result (+59pt over random Gemma) is the load-bearing finding; absolute SOTA on cube-task1 is not claimed.
- **D1 distill at $n=1$ s42 only.** The +1.78pt distill > teacher result is single-seed at submission; $n=3$ in flight. The substrate-isolation NC table (§9.5) is $n=3$ for E0_5L pretrained vs NC4 random.
- **Walker2d only within D4RL.** HalfCheetah and Hopper do not transfer (§6.4); boundary inside locomotion-control untested beyond one task. Compression curve (§9.4) tested on Walker2d only.
- **Best-checkpoint required.** `final.pt` normalized score varied 0.1–61.9 across same-configuration seeds on Walker2d. A training protocol that retains only `final.pt` selects a dead policy with non-trivial probability; per-iter checkpointing + online-eval history is mandatory.
- **No matched-param random-init DT (FullTrainDT) on Walker2d.** Substantially closed by §9.5 (NC4 random Gemma on same architecture reaches 63 vs 78 pretrained), but the strict matched-param random-init *Decision-Transformer-architecture* control is still open. Pre-registered.
- **Literature-baseline numbers** ($n=1$ in original reports for DT 74.0; OGBench GCIQL per-task numbers from Park 2024 Tables 18/19) are on the comparison side, not ours; our results are $n=3$.
- **Inference-compute asymmetry.** At full 6L slice $\sim 2{,}400\times$ DT FLOPs; at 5L $\sim 2{,}000\times$; at 1L L24 floor (§9.4, achievable at 2/3 seeds) $\sim 400\times$; at D1 distill (§9.5) — **0× Gemma** at inference.

### 9.7 Methodology note + audit-discipline anecdote

**Best-checkpoint + per-iter checkpointing.** Training loss decoupled from eval return throughout: loss $\approx 0.04$ across all three seeds while Walker2d eval scores diverged from 0 to 77 under identical configuration. `final.pt` varied 0.1--61.9 across same-config seeds. Per-iter checkpointing + online-eval history is mandatory for ceiling recovery; $n=1$ in offline RL is structurally unreliable under this regime. App G details three candidate $n=1$ findings (initial s42 Walker2d report) all falsified at $n=3$.

**Audit-discipline anecdote (OGBench).** An initial draft of §9.1 / §9.2 reported scene-play +47pt over GCIQL (51%) and cube-double +4pt over GCIQL (40%). A cold-fork audit (`research/2026-04-29_ogbench_audit_report.md`) revealed the 51% / 40% baselines were the **5-task-mean** numbers from Park 2024 Table 2, not the per-task task1 baselines. The correct per-task numbers from Tables 18-19 are 93% (scene-task1) and 74% (cube-task1). The corrected §9.1 / §9.2 report +4.33pt SOTA on scene and substrate-isolation (rather than absolute SOTA) on cube. Retraction documented inline at 23 places in the experiment log; pre-registration + cold-fork audit are mandatory under our protocol; this is the second time the discipline (per `CLAUDE.md` baseline-discipline rule) caught an error pre-publication.

---

## 10. The extraction surface

The architecture used throughout is the simplest possible extraction. The substrate has internal signals — per-head outputs, K/V projections, attention-score matrices, intermediate layer residuals — that single-tap residual extraction collapses. §6's boundaries are properties of (substrate, extraction) pairs.

Five extraction surfaces tested:

| Surface | Reads | Key finding |
|---|---|---|
| **Residual** (FrozenGemma-L24-29-thin, canonical) | Post-L29 residual | Baseline; wins on working tasks |
| **Per-head** (HR) | 192 per-head outputs + gate | No working-task improvement; task-specific gate patterns |
| **Multi-layer K/V** (LIMe) | K/V from each of 6 layers | Dyck-2 plateau holds; L29 dominates (App H) |
| **Attention adjacency** (AGCN) | 192 attention-score matrices as graph | GoL plateau holds; copy L30 = 0.177 (n=1) vs FrozenGemma-L24-29-thin 0.193 — only non-residual to beat FrozenGemma-L24-29-thin |
| **Recurrent depth** | Cycle slice K times | Dyck plateau holds; copy destroyed at K=8 |

KV-cache-memory (K/V cache as memory) also tested: 4× simpler than FrozenGemma-L24-29, matches FrozenGemma-L24-29, does not exceed.

**Collective message.** On working tasks, residual stream is near-optimal (4 of 5 alternatives worse). AGCN's 8% copy improvement needs seed-2 replication. On boundaries, Dyck-2 clusters at 0.025–0.035 across 5 surfaces; GoL Hilbert L8 clusters at 0.213–0.322 across 4. Different extractions don't break different boundaries.

**Unresolved.** Steering vectors, prefix-tuning, pre-computed text-K/V retrieval memory were queued but not run. Whether these unlock boundaries is the cleanest open engineering question.

**Body-replacement as a sixth extraction style.** §9's Gemma-DT substitutes frozen Gemma L24–L29 for Decision Transformer's GPT-2 body, wrapping the substrate in a sequence model over (reward-to-go, state, action) tokens. This is categorically different from the five read-out surfaces above: it embeds the substrate as the body of an outer sequence model rather than tapping signals out of it. The Walker2d $n=3$ result suggests body-replacement is a viable surface on pattern-completion-compatible control tasks; its coverage map (which offline-RL tasks, which sequence formulations) is not charted here.

---

## 11. Related work

**Frozen Pretrained Transformers \citep{lu2022frozen}** — frozen GPT-2 matching fine-tuning on non-language classification. **\citet{naikgupta2021}** refuted the strong claim via LR sweeps. Our contribution differs on four axes: (a) generation, not classification; (b) length generalization as primary metric; (c) head-level mechanism analysis; (d) — crucially — FrozenRandom-GPT2 architecture control with correct $1/\sqrt{d}$ scaling (§4.1), closing the confound Naik & Gupta identified. Our LR sweep (§4.4) directly addresses their methodology objection.

**Mechanistic interpretability — distinct goal.** We use interpretability tools (head probing, attention-pattern classification, zero-ablation; following \citet{elhage2021mathematical}, \citet{olsson2022induction}) but pursue a different end. Mechanistic interpretability targets *human understanding* of model computation — for transparency, alignment, and safety. We use the same primitives — named heads, identifiable functions — toward *reuse*: borrowing those primitives, frozen, for non-language tasks the model was never trained on. The named-head finding (§3) extends mechanistic interpretability's catalogue (Anthropic's program: Olah, Elhage, \citet{olsson2022induction} on induction heads) by showing the same heads, identified by text-probing, are independently picked out by non-language-task ablation. We make no claim that this advances human-readable interpretability of the model itself, nor that it serves alignment or safety goals. Interpretability here is instrumental, not terminal.

**Distributed representations vs circuits/superposition.** Borrowed geometry sits at a tension between distributed-representation theory \citep{rumelhart1986pdp}, which predicts pretrained knowledge is smeared across units (ablating any one unit produces graceful degradation), and the circuits/superposition view \citep{elhage2021mathematical, elhage2022toy, olsson2022induction}, which predicts that specific functions crystallize into specific identifiable components. The empirical finding of this paper — sharp single-head exaptation for some primitives (47.5\% of critical pairs single-function above 1.5× threshold, §5.2), distributed criticality for the other 52\% — is the shape predicted by superposition with functional specialization riding on a distributed substrate. The high effective rank of the slice (§5.4: 50\% of singular values needed for 90\% spectral energy) is the distributed property; the head-localized criticality (§3) is the specialization property. The Walker2d compression curve (§9.4: 5L drop-L24 robustly beats 6L baseline at $n=3$; single-layer 488M floor reached at favorable seeds with L24 — outside the §3 named-head triple — most robust) is direct empirical evidence for the distributed-substrate property at scale — borrowed geometry suffices on Walker2d at substantially compressed budget, but the per-head localization that crystallizes under supervised-task ablation does not extend to the (R, s, a) sequence-modeling modality. Universal-approximator-style arguments do not distinguish these regimes; only empirical decomposition does. The lottery-ticket hypothesis \citep{frankle2019lottery} is structurally adjacent: specific sub-networks at init carry trained-network function. Borrowed geometry extends this — once trained, those specific connections can be reused outside the original task. The **Platonic Representation Hypothesis** \citep{huh2024platonic} predicts that neural network representations converge toward a shared statistical model of reality — formally, the pointwise mutual information kernel $K_{\mathrm{PMI}}(z_a, z_b) = \log[P(z_a | z_b)/P(z_a)]$ over a shared reality $Z$ — under three selective pressures: multitask scaling (fewer representations competent for $N$ tasks than $M < N$), capacity (larger models more likely to find globally-optimal representations), and simplicity bias (larger models converge to the most parsimonious representations fitting the data). PRH is a claim about representation alignment, demonstrated empirically via mutual $k$-NN kernel-alignment between vision and language models; our work is the natural extension to **computational reuse**: if the converged substrate genuinely encodes a shared model of reality, frozen weights should be transferable across tasks the substrate was never trained on. The Walker2d-at-1L result (§9.4) — edge-of-slice L24 carrying the offline-RL signal despite not appearing in the §3 named-head triple — and the OGBench scene-task1 SOTA result (§9.1) — text-only weights beating published GCIQL on robotic manipulation despite never having seen manipulation data — are consistent with PRH-style convergence at the *substrate* level: usability is a property of the converged geometry, not localized to the specific heads identifiable by per-bit-error ablation on token-prediction tasks. The §3 named-head finding and the §9.4 / §9.1 mechanism inversion are not in tension under this framing — they describe two layers: a substrate that converges (per PRH) and per-task crystallization on top of it that ablation can detect. OGBench cube-task1 (§9.2) recruits L26 (in §3 named triple, partial alignment with supervised-task ablation); scene-task1 + Walker2d recruit L24 (substrate-level signal). Both layers, both modes of recruitment, on the same frozen substrate.

**Decision Transformer \citep{chen2021decision}** — sequence modeling for offline RL. §9 substitutes frozen Gemma for DT's 3-layer GPT-2 body, replicating Walker2d performance ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ DT's trainable parameters.

**Reservoir computing (\citet{jaeger2001echo}, \citet{maass2002liquid}).** §6.3 shows frozen text-pretrained transformers do not outperform classical ESNs on continuous-valued reservoir tasks.

Parameter-efficient fine-tuning / adapters (\citet{houlsby2019parameter}, \citet{pfeiffer2020adapterfusion}, LoRA \citep{hu2021lora}). Adapter literature targets in-domain fine-tuning of existing model capabilities; we target transfer to non-language domains via exapted circuits.

Distillation (\citet{hinton2015distilling}; CKA-based, SVCCA-based geometric distillation). §8 finds that **circuit layout predicts distillation strategy** — localized circuits distill via single-hint, distributed circuits require multi-hint. A practical consequence of the exaptation claim.

Universal Transformers (\citet{dehghani2018universal}), PonderNet (\citet{banino2021pondernet}) use iterative depth. §5.5/§10 show cycling a *frozen* slice does not extend computational power — fixed weights iterated compute a fixed-point function, not a universal computer.

---

## 12. Limits

1. **n=1 on key recent results.** DS-PROC multi-hint AR at s1337 differs substantially from s42 at OOD. AGCN copy improvement single-seed. Multi-task routing single-seed (Appendix L).

2. **Single-model exaptation claim.** Only Gemma 4 31B tested. Whether L26.28 or equivalent heads exist in Llama 3 405B, DeepSeek-V3, or other frontier-scale text-pretrained models is untested. The exaptation mechanism predicts they should, with architecture-dependent head-numbering. The effect should also scale with the number of identifiable functional heads in the pretrained slice — at Gemma 4 31B, L24--L29 contains 192 heads and $\geq 4$ independently-identifiable exapted circuits, while smaller text transformers carry fewer (e.g. no induction heads below 2B per \citet{olsson2022induction}). Cross-model and cross-scale replication is pre-registered.

3. **Compute-bound coverage.** Steering vectors, prefix-tuning, text-K/V retrieval memory, multi-hop AR extensions queued but not run before compute shutdown. Whether unexplored extraction surfaces break §6 boundaries is open. Distill-embed §8.4 reports training-set probe loss only (configs share `dev_path == train_path`); held-out re-run + MTEB pre-registered for next compute window. §7.1 sample-efficiency claims based on action-accuracy where rollout was not run (Sokoban-style memorization caveat applies).

4. **D4RL: only Walker2d-medium tested within locomotion.** HalfCheetah and Hopper do not transfer (§6.4). AntMaze, FrankaKitchen, Adroit untested.

5. **LR sweep limited to CA R90.** Copy 1.38× and AR 8.7× rely on canonical lr=3e-4.

6. **Theoretical framework absent.** No theory maps the exapted-primitive inventory to pretraining properties. Empirical map is ahead of theory.

7. **Task-selection lineage.** The four working tasks (copy, AR, CA R90, addition) inherit from the Neural Turing Machine lineage (Graves et al. 2014), which targets primitives that overlap text copying / induction / previous-token attention; a reviewer could argue the exaptation finding is partially circular. Defenses: (a) Dyck-2 was pre-registered (Prediction B: frozen Gemma does not help) and confirmed — an NTM-adjacent task where the exaptation pattern does not rescue performance, so the framework predicts differential outcomes; (b) Walker2d (§9) and reservoir benchmarks (§6) are outside the NTM lineage and yield one positive + one negative consistent with the pattern-completion vs precision-regression axis. A stronger defense requires text-orthogonal-primitive tasks; flagged as future work (§14).

---

## 13. Closure status — matched-capacity sweep

The matched-capacity from-scratch trained transformer (Trained-Transformer, 6.36M, $n=2$, LR sweep) was run on four sub-cases: CA R90, copy, AR, Dyck-2 (§4.6). The remaining open sub-cases are addition, GoL, and Walker2d FullTrainDT.

**Surviving frozen-Gemma transfer claims** (Trained-Transformer cannot match): AR L30 (FrozenGemma-L24-29 wins $8.7\times$, §4.6.1) and CA R90 narrow-band L20 ($217\times$, §4.6.4).

**Closures** (Trained-Transformer matches or beats at matched capacity): copy L30 (Trained-Transformer wins $2.85\times$, §4.6.2), Dyck-2 L30 ($25\times$, §4.6.3), CA R90 mid-band L30 ($1.57\times$, §4.6.4), CA R110 L30 ($2.4\times$, §4.6.4).

**Open sub-cases**: (a) *Addition* — already a boundary at the LSTM comparison (LSTM beats FrozenGemma by 7% at $n=3$, §6.5); a Trained-Transformer run would only confirm this. (b) *GoL* — already a boundary at the LSTM comparison (LSTM-big beats FrozenGemma 4× at L8 Hilbert, §6.2). (c) *Walker2d FullTrainDT* — matched-param random-init DT at 521K, $n \geq 3$, per-iter checkpointing. The published DT baseline (74.0 at 1.2M) is $2.3\times$ our trainable count, so the parameter-efficiency sub-claim (DT-parity at $0.43\times$ published-DT trainable count) holds against literature DT regardless of FullTrainDT; the strict matched-param equality claim is what FullTrainDT would test, and is pre-registered.

**The exaptation claim (§3) is independent of this sweep.** Head ablation and text-probing convergence are facts about the frozen network regardless of what a trained transformer can also achieve, and survive on every sub-case (closed and open). What narrows is the *transfer-helps* generalization: from "frozen-Gemma broadly helps the working-task suite" to "frozen-Gemma helps on AR L30 and CA R90 narrow-band L20, where matched-capacity from-scratch alternatives fail."

**Walker2d frozen-substrate compression — closed at $n=3$ (§9.4).** Robust headline: a 5L slice (drop L24, 2.45B frozen, 1.2× reduction) beats the 6L baseline by $+1.66$ normalized points across all three seeds (mean 77.84, std 0.62 vs baseline 76.18, std 0.79). Compression to 488M (6× reduction) is achievable at favorable seeds (1L_24 best = 79.05) but bimodal across the single-layer variants. **Mechanism inverts**: L24 is *outside* the §3 named-head triple. Walker2d uses a substrate property other than the supervised-task-ablation-identified heads.

**Walker2d Phase 2 distillation — substantially closes the FullTrainDT confound (§9.5).** A 28M-trainable standalone student distilled from the pretrained 5L slice reaches normalized score 79.97 at zero Gemma at inference ($n=1$ s42; $n=3$ in flight). Negative controls under matched cosine schedule: NC4 random-Gemma 5L = 63.09 ($n=3$, $-15.10$ vs pretrained); NC1 random-teacher distill = 0.06; NC2 student-only = 0.04. The architecture without pretrained weights cannot match the pretrained pipeline; pretrained Gemma is necessary, not the architecture alone.

**OGBench architecture-confound — closed at $n=3$ (§9.1, §9.2).** Random-Gemma NC1 on cube-double-play-task1 fails entirely (0.89\% across $n=3$ / 30 evals) while pretrained Gemma reaches 42--60\%. Random-Gemma NC1 on scene-play-task1 reaches 86.89\% (architecture+IQL get most of the way; pretrained adds $+10.44$pt). The architecture-alone failure on cube-task1 is the strongest substrate-isolation result in the paper, parallel to §4.1 FrozenRandom-GPT2 closing the architecture-alone confound on supervised tasks.

---

## 14. Discussion and future work

The exaptation finding is a precondition, not a deployment result. It establishes that specific computational structure inside a pretrained text transformer is identifiable at the individual-head level by a dual-measurement protocol. Whether identifying that structure also produces a transfer-helps advantage depends on what the strongest matched-capacity baseline can do on a given task. §4.6 narrows the surviving transfer-helps claim to (associative recall) and (CA R90 narrow-band length-OOD); on copy, Dyck-2, and CA mid-band L30 a matched-capacity from-scratch trained transformer matches or exceeds the frozen-Gemma pipeline. The mechanism finding (§3) is unaffected. Four follow-ups map onto the larger research program.

**Cross-model generalization.** L26.28 is a head in Gemma 4 31B. Whether analogous exapted heads exist in Llama 3, DeepSeek-V3, or Qwen — and whether they can be identified by the same dual-measurement probing protocol — is the first experiment to run. If the mechanism is general, the research program has a foundation; if it is specific to Gemma, the finding is narrower than claimed. The 141-pair sweep (§5.1) gives a template: run the same protocol on a new model, measure whether the text-probe and ablation top-1 heads coincide at the same rate.

**Cross-modality scarce-data transfer.** OGBench scene-play-task1 (§9.1, $+4.33$ over published GCIQL at $n=3$ std 0.74) and OGBench cube-double-play-task1 (§9.2, +59pt pretrained-vs-random isolation) demonstrate that text-only pretraining transfers to robotic manipulation tasks the substrate has never seen. Walker2d (§9.3-§9.5) replicates Decision Transformer parity at $0.43\times$ trainable count and compresses to a 28M-trainable standalone student at zero Gemma at inference. The next-tier tests are tasks where from-scratch training is not competitive at any data budget — AntMaze (sparse-reward navigation), FrankaKitchen (manipulation skill chaining), real-robot benchmarks — and OGBench multi-goal variants beyond singletask-task1. The substrate-isolation result on cube-task1 (random-Gemma fails entirely at 0.89%; pretrained reaches 60%) is the strongest empirical anchor for "pretrained-text-weights specifically, not architecture, drive cross-modality transfer."

**Cross-task standalone student.** Walker2d Phase 2 (§9.5) shows the substrate distills into a 28M-trainable standalone student that beats the in-Gemma teacher on Walker2d at zero Gemma at inference. The natural extension: one student distilled from Gemma teacher, evaluated jointly across the supervised suite (copy / AR / CA / addition), Walker2d, and OGBench scene/cube. If a single ≤100M student carries all task families simultaneously, borrowed geometry consolidates into a deployable artifact rather than a pipeline that requires Gemma residency. The §8 multi-hint Procrustes setup is the load-bearing methodological choice; cross-task aux-loss balancing is the open question.

**Circuit identification on Gemma-DT (now sharper).** §9.4 demonstrates that the supervised-task-identified heads (L26.28, L27.28, L27.2, L27.3) are *not* what carries the Walker2d signal at single-layer floor — L24 (outside the named triple) holds parity while 1L_27 (the supervised-task universal head) collapses at one of two seeds. So the question is no longer "are the same heads recruited" but "what *is* recruited in L24 that the §3 protocol does not detect on supervised tasks?" The head-ablation protocol from §3.2 applies directly to the Gemma-DT body running on (R, s, a) token sequences; compute is modest. We expect the loaded heads to be different from the §3 set, and we expect them to be detectable by the same protocol but with the Walker2d task as the ablation target.

**Mechanism-vs-substrate dissociation.** On the four supervised tasks (copy / AR / CA / addition), the §3 named heads are load-bearing — zero-ablating L26.28 produces $\Delta$ L30 $= +0.221$ on copy. On Walker2d, the same heads are *not* load-bearing at single-layer floor — L24 alone matches the full slice (§9.4). This dissociation suggests pretraining produces (at least) two distinct things usable downstream: (a) sharply localized circuits identifiable by per-bit-error ablation on token-prediction tasks, and (b) a more diffuse substrate property usable for token-sequence policy modeling. Borrowed geometry on Walker2d is the second; borrowed geometry on copy is the first. **The dual-measurement protocol of §3 detects (a) but not (b)** — it depends on a per-bit-error metric and individual-token-effect ablations that don't translate cleanly to (R, s, a) sequence policy. We found the heads we searched for; what else is in the substrate, the protocol does not say. The pattern recapitulates §12 limit 7 (task-selection lineage from the NTM origin): the four working tasks were chosen because the NTM-lineage primitives they exercise are exactly what early experiments showed pretrained text transformers contain. The Walker2d-at-1L result is direct evidence that the substrate has computational properties beyond what those original tasks could detect.

**Extraction surface expansion.** §10 shows five extraction surfaces tested; steering vectors, prefix-tuning, and text-K/V retrieval memory are queued but not yet run. Whether any of these unlock the boundaries in §6 is the cleanest engineering question the paper leaves open. A positive result on Dyck-2 or GoL from an unexplored surface would substantially change the coverage map and would shift the interpretation of §6 from "structural substrate limit" toward "extraction-choice artifact."

**Borrowed geometry as theoretical adjudicator.** Beyond a particular empirical result, the borrowed-geometry program (test specific reuse claims at the level where they can be falsified) is empirically distinguishing between pure-distributed and circuits/superposition theories of pretrained-network structure (§11). Pure-distributed predicts that pretrained knowledge cannot be addressably borrowed — there would be nothing to point to. The fact that L26.28 can be named, ablated, and reused for binary copy is empirical evidence for a particular theoretical position about how pretrained networks store function. Future work in this paradigm — cross-model replication, primitive crystallization across pretraining objectives, the relationship between feature importance and head-localization rate — is contributing data to a question that universal-approximator-style arguments cannot adjudicate.

The larger claim — that text-only pretrained transformer weights are a structured computational resource borrowable at near-zero marginal cost across modality boundaries — is no longer speculative on the cross-modality side: we beat a published manipulation-task SOTA at $n=3$ (§9.1), isolate $+59$pt of pretrained-vs-random-Gemma contribution on a harder manipulation task (§9.2), and reach DT-parity on D4RL Walker2d that compresses to a deployable standalone student (§9.5). On supervised tasks, pretraining produces identifiable circuits (§3) whose *transfer-helps* generalization is task-dependent — surviving on AR + CA L20, closed by matched-capacity Trained-Transformer on copy / Dyck-2 / CA mid-band. The two layers — supervised-task per-head crystallization (§3) and cross-modality substrate-level transfer (§9) — coexist on the same frozen weights.

---

## Appendix

Supplementary materials (full per-task training curves, FrozenRandom-GPT2 n=2 failure-mode analysis, LR sweep table, 141-pair text-probing data, distillation hyperparameter / seed-sensitivity / loss formulation detail, D4RL full trajectories + Hopper-collapse analysis, Walker2d Phase 2 apples-to-apples distillation table at `docs/WALKER2D_DISTILL_STABILITY.md`, OGBench raw runs and per-seed tables at `research/2026-04-28_ogbench_iql_cube_double_log.md`, OGBench audit report at `research/2026-04-29_ogbench_audit_report.md`, extraction-surface full tables + L29 non-residual layer concentration, memorization-without-generalization data, pre-registration documents and prediction scorecards, baseline-discipline protocol via `scripts/compute_baselines.py` and `docs/BASELINES.md @ f257032`) are hosted at the project repository and referenced by App letter throughout the body. The inline appendices below contain content too task-specific to relegate to a repository link.

- **Appendix K** — **Matched-compute closures (full detail §4.6, §9.5; closure status summary in §13)**: source data at `docs/BASELINES.md @ f257032` and `docs/WALKER2D_DISTILL_STABILITY.md`. Raw runs: `results/CA_MT_r90/`, `results/CA_MT_r90_lr1e4/`, `results/MT_copy/`, `results/MT_assoc_recall/`, `results/Dyck_MT/` (supervised-task MT closures, §4.6). Phase 2 distillation runs at `runs/D1_5L_StudentTx100_cosine_a*_walker2d_s42/` and Phase 2c apples-to-apples NCs at `runs/{E0_5L_cosine,GemmaDTFast_cosine,NC1_*,NC2_*,NC4_5L_FRT_cosine}_*/`. Compute used: ~9 L40S GPU-hours (CA R90 MT closure) + ~6 H100 GPU-hours (Phase 2b/c) + ~24 H100-hours (OGBench Phase 1+2). OGBench raw runs at `runs/phase{1,2}__*__s{42,1337,2024}__*/`.
- **Appendix L** — **Multi-task shared adapter (n=1 observation)**: A single trained interface with 128-param task-ID embedding routes across four tasks. At matched-exposure budget (12.5k effective per-task), 3/5 task-length pairs show positive transfer through the shared interface, 1 ties, 1 favors per-task. n=1 seed; cannot support body-text primitive-sharing claim per Nanda's one-seed rule. Reported as an observation; upgrade requires $n \geq 3$ replication.

| Task / metric | Per-task FrozenGemma-L24-29 (12.5k best) | Multi-task (50k total best) | Verdict |
|---|---:|---:|---|
| Copy L30 | 0.188 | 0.225 | per-task 1.2× |
| AR L30 | 0.051 | 0.051 | tied |
| CA R90 L20 | 0.133 | 0.076 | Trained-Transformer 1.7× |
| CA R90 L30 | 0.325 | 0.234 | Trained-Transformer 1.4× |
| Addition L30 | 0.361 | 0.254 | Trained-Transformer 1.4× |

- **Appendix N — Cross-modality control (vintage caveat)**. Frozen DINOv2-base L4--L9 (86M, 6 layers, hidden 768; \citet{oquab2024dinov2}) substituted as backbone in the FrozenGemma-L24-29 wrapper, causal mask applied, otherwise identical training. Fails every task in the suite: copy L30 = 0.34, CA R90 L10 = 0.27 (indistinguishable from LSTM), addition and AR similarly negative. Two structural caveats limit the conclusion that can be drawn from this. **Vintage**: DINOv2 was current at experiment-time (mid-2024) but has since been superseded by DINOv3, V-JEPA 2, AIMv2, and SigLIP-2; we did not back-test under our protocol with newer vision SSL transformers. **Scale**: even DINOv3-giant ($\sim 7$B) is roughly an order of magnitude smaller than Gemma 4 31B's pretraining compute. A scale-matched cross-modality control is currently impossible because no vision foundation model exists at compute parity with frontier text LLMs --- a structural property of the cross-modality literature, not of our experiment. The result therefore reads only as: a 2024-vintage 86M-parameter vision SSL transformer fails our task suite. The strictly stronger claim "no vision pretraining transfers" requires a frontier-scale vision substrate that does not yet exist.

---

## Acknowledgments

Independent research project, self-funded compute (capped before all planned experiments could be run; pre-registered cross-model replication, matched-compute trained-transformer baseline on remaining sub-cases, MTEB held-out evaluation, and second-seed replications on multi-task routing and AR DS-PROC-MH not yet executed). Heavy use of AI coding and research agents (Claude, OpenAI models) for literature review, experiment design iteration, code generation, and draft review; all empirical results, pre-registrations, and claims were run, verified, and written by the author. Code, logs, and pre-registrations are public at the project repository.
