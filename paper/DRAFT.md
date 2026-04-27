---
title: "Exapted Attention Heads: Computational Reuse in Frozen Pretrained Transformers"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: April 2026
abstract: |
  Attention head L26.28 in Gemma 4 31B scores $3.7\times$ the slice mean on English copying (4th of 192 heads in the L24--L29 band, measured on 95 English sentences with no task context) and is independently the \#2 most-critical head for binary copy under zero-ablation ($\Delta$ L30 $= +0.221$, measured with no language input). Same individual head, two independent measurement protocols, two different domains, same function. We call this \textbf{computational exaptation} and treat it as the central claim of this paper. Head L27.28 exhibits the same pattern ($2.6\times$ text-copying, \#1 critical for both binary copy and binary addition). Across four supervised tasks where the dual-measurement protocol applies (copy, associative recall, 1D cellular automaton Rule 90, binary addition), the \#1 ablation-critical head independently classifies as a TxtCopy head by text probing in all four cases. Controls rule out competing explanations: a frozen random transformer with correct $1/\sqrt{d_k}$ scaling stays at random-chance training loss on CA Rule 90 for 50k steps; a parameter-matched LSTM (LSTM-matched) closes in-distribution gaps but loses $492\times$ to FrozenGemma at the CA R90 training-edge length L20 (n=2 mean ratio; first strictly-OOD length L30 is 1.12×); the trainable adapter is not load-bearing (a 113K-parameter linear interface around three Gemma layers reproduces the 6.1M NTM-pipeline result). Whether \emph{transfer-helps} survives a stronger baseline is an independent question. Against a matched-capacity from-scratch trained transformer (Trained-Transformer, 6.36M, $n=2$, best LR per task), the frozen-Gemma transfer advantage holds on associative recall (FrozenGemma-L24-29 beats Trained-Transformer $8.7\times$ at L30) and on CA R90 narrow-band L20 ($217\times$); it does not hold on copy (Trained-Transformer wins $2.85\times$), Dyck-2 (Trained-Transformer wins $25\times$), CA R90 mid-band L30 (Trained-Transformer wins $1.57\times$), or CA R110 (Trained-Transformer wins $\sim 2.4\times$). The exaptation finding (head identification by dual measurement) is a fact about the frozen network and is unaffected by these closures; the transfer-helps generalization narrows. Other negative results: 2D Game of Life, reservoir time series, addition carries, cross-environment navigation. Distillability holds: a 5.27M-parameter student trained with DS-PROC multi-hint reaches AR L30 $= 0.051$ (s42; s1337 $= 0.144$, basin-dependent), within $24\%$ of online Gemma at s42. Walker2d D4RL parity with Decision Transformer ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ DT's trainable parameters. Surviving thesis: pretrained-text-transformer attention heads contain identifiable computational primitives that can be read off via a thin trainable interface; transfer-helps is real on a narrowed task set; exaptation is the mechanism.
---

## 1. Introduction

Frontier language models absorb hundreds of millions of dollars of compute during pretraining. The artifacts of that compute — weight matrices encoding attention patterns, feature decompositions, representational geometry over tokens — are currently used for one downstream purpose: generating text, or fine-tuning the model for text-adjacent tasks. We ask whether specific *computational structure* inside a pretrained text transformer can be read off, without modification, for problems pretraining never saw. If the answer is yes even partially, it opens a direction for domains where training data is scarce and from-scratch training is not viable — robotics being the canonical case, where the Walker2d result in §9 is a replicated first step ($n=3$, DT-parity at $0.43\times$ trainable parameters).

This paper is a first step in that direction, not a finished answer. It tests whether the structure is there to be read off at all, using toy-scale non-language tasks where the signal-to-noise on individual attention-head contribution can actually be measured. The central claim is narrower than the research program it belongs to: individual attention heads in a pretrained text transformer are computationally exapted — they perform identifiable functions that can be independently verified in both natural-language probing and non-language task-ablation. The mechanism finding is independent of the question of \emph{transfer-helps}: head identification is a fact about the frozen network regardless of which baselines a frozen-Gemma pipeline does or does not beat. After running matched-capacity from-scratch trained-transformer controls (§4.6), the transfer-helps generalization narrows: it holds on associative recall and on CA Rule 90 narrow-band length-OOD; it does not hold on copy, Dyck-2, or CA mid-band L30. The exapted-circuits explanation continues to fit the surviving cases. The larger claim — that pretrained-weight structure is a reusable computational resource across domains — is not settled here.

The claim rests on a single sharp fact. Take Gemma 4 31B's L24–L29 layer band, freeze it, and measure each of the 192 attention heads in two unrelated ways. First, probe each head's attention pattern on 95 diverse English sentences along eight stylized dimensions (copying, induction, previous-token, content-similarity, BOS-sink, positional-stride, entropy, mean-distance). Second, wrap the frozen slice in a minimal linear encoder/decoder, train on a non-language task (binary copy), and measure the drop in task performance when each head's output projection is zeroed. These two measurements have nothing in common — different input distribution, different objective, different signal.

Head L26.28 wins both. It has TxtCopy = 0.524 (3.7× slice baseline) on English text and ablation $\Delta$ L30 = +0.221 on binary copy — the #2 most-critical head for the task. Head L27.28 has TxtCopy = 0.365 (2.6× baseline) and is the #1 critical head for both binary copy ($\Delta$ = +0.244) and binary addition ($\Delta$ = +0.215). The #1 ablation-critical head for each of four working tasks (copy, associative recall, CA Rule 90, binary addition) classifies as TxtCopy by independent text probing in all four cases.

This is, to our knowledge, the first empirical demonstration in a deep network that (i) identifies the source function by independent measurement on text, (ii) identifies the target function by independent measurement on a non-language task, and (iii) names the same individual head in both. We call it computational exaptation because nothing in the substrate was built for binary copy — the head was shaped by text copying in language modeling — yet it is recruited, frozen, for analogous computation in a non-language domain.

**The rest of the paper organizes around this one claim.** §3 establishes it. §4 rules out confounds — including (§4.5) that the trainable adapter is not load-bearing and (§4.6) that matched-capacity from-scratch trained transformers narrow the transfer-helps generalization while leaving the head-identification finding intact. §5 generalizes the exaptation finding (141-pair sweep, full-rank geometry, L29 as extraction interface). §6 maps its boundaries — including the Dyck-2 plateau, which is a frozen-language-pretrained-mid-band-specific deficit rather than a transformer-architectural ceiling, since matched-capacity trained transformers do solve Dyck-2 (§4.6). §7 shows that the surviving behavioral consequences of the exaptation hypothesis are observed (sample-efficiency vs LSTM, narrow-band length-OOD generalization which holds against both LSTM and trained-transformer controls on CA L20). §8 shows that the exaptation hypothesis predicts distillation strategy — a 5.27M-parameter student reproduces the AR task-helping property at zero Gemma inference cost when hint-pairing matches the teacher's circuit layout. §9 reports a practical-transfer result on D4RL Walker2d replicated across three seeds. §10 documents the extraction surface. §11 positions against prior work. §12 states limits and the closure status of the §4.6 matched-compute sweep (4 of 6 task sub-cases now answered).

**Intellectual antecedents.** The hypothesis that pretrained computational structure is reusable did not originate here. The immediate inspiration is \citet{lin2017why} --- Lin, Tegmark, and Rolnick's \emph{Why Does Deep and Cheap Learning Work So Well?} --- which argues that deep networks approximate natural-world functions cheaply because the laws of physics are low-order, symmetric, and hierarchical, and those three properties are exactly what deep hierarchical feature extraction is structured to exploit. If physics-level compositionality explains why deep learning works at all, then the computational primitives that pretraining discovers should inherit that compositional structure and be reusable wherever it applies. The word \emph{exaptation} we borrow from evolutionary biology \citep{gouldvrba1982} --- structures selected for one function repurposed for another without redesign. Our experimental setup (frozen substrate plus thin trainable interface) is structurally a pretrained generalization of \emph{reservoir computing} \citep{jaeger2001echo, maass2002liquid}. The choice to probe mid-depth layers --- and our finding that L24--L29 carries transferable primitives while deeper layers do not --- is consistent with the \emph{renormalization-group / deep-learning} correspondence \citep{mehtaschwab2014}. A fuller survey of the cross-disciplinary framings we considered is in Appendix M.

**Prior work (full detail §11).** Frozen Pretrained Transformers \citep{lu2022frozen} proposed that frozen GPT-2 could match fine-tuning on non-language classification. \citet{naikgupta2021} refuted the strong claim via LR sweeps. Our FrozenRandom-GPT2 control (§4.1) closes the architecture-alone confound Naik & Gupta identified; the §4.6 matched-capacity trained-transformer sweep further closes the trained-transformer confound on copy, AR, CA R90, and Dyck-2. Our mechanism claim (§3, §5) goes substantially further than either prior work: not "frozen transformers help in aggregate," but "specific named attention heads are exapted from language to non-language computation." The mechanism claim survives the matched-capacity trained-transformer sweep; the transfer-helps generalization narrows to AR + CA L20.

### 1.1 Scope and resources

This work was conducted as an independent research project. Compute was self-funded and capped before all planned experiments could be run — specifically, cross-model replication (§12 limit 2), the matched-compute trained-transformer baseline (§12 limit 3), MTEB evaluation of the distill-embed run (§8.7), and second-seed replications on multi-task routing and AR DS-PROC-MH (§12 limit 1) are pre-registered but not yet executed.

Research was carried out with heavy use of AI coding and research agents (Claude, OpenAI models) for literature review, experiment design iteration, code generation, and draft review. All empirical results, pre-registrations, and claims in the paper were run, verified, and written by the author. Code, logs, and pre-registrations are public at the project repository.

---

## 2. Setup

**Model.** Gemma 4 31B \citep{gemmateam2026gemma4}, publicly released under Apache 2.0. 60 transformer layers, hidden 5376, 32 attention heads, head_dim 168 (sliding) / 256 (global). Global attention on L{5, 11, 17, 23, 29, 35, 41, 47, 53, 59}, sliding-window (window 1024) elsewhere. We freeze L24–L29 (sliding band ending at one global-attention layer) for canonical experiments; L25–L27 for the 113K-trainable minimal model. Frozen parameters bf16, zero gradient.

**Why Gemma 4 31B.** Three reasons.

*Pareto-frontier at small scale.* As of April 2026, Gemma 4 31B-thinking reaches Elo within ~10 points of 600B--1000B+ open-weight frontier models (qwen3.5-397b-a17b, glm-5, kimi-k2.5-thinking) at roughly $10\times$ fewer parameters --- the smallest model on the current performance-vs-size Pareto frontier (Figure 12). Other ~30B-class open models (e.g. qwen3.5-27b, ~50 Elo lower) sit substantially below. The choice of substrate is therefore not an arbitrary "convenient size" pick but a frontier-of-its-own.

![Model-performance vs total-parameter-count, LMArena Text Elo](figures/fig12_pareto.pdf){width=70%}

**Figure 12. Gemma 4 31B occupies a Pareto frontier in performance vs scale.** *LMArena Text Elo (April 2026) vs total parameter count (log scale) for ten open-weight LLMs spanning ~30B to ~1T parameters. Gemma 4 31B-thinking and Gemma 4 26B-A4B-thinking (red) reach within ~10 Elo of the strongest 600B--1000B+ models (glm-5 745B, kimi-k2.5-thinking ~1T, qwen3.5-397b-a17b) at roughly an order of magnitude fewer parameters. Pareto-frontier region shaded blue. Source: LMArena Text leaderboard (\url{https://arena.ai/leaderboard/text}), accessed 2026-04-26; parameter counts from official model cards. Active-parameter counts for MoE models are smaller than the totals shown (e.g. glm-5 ~44B active, kimi-k2.5 ~32B active, qwen3.5-397b ~17B active).*

*Independent-research compute.* The 192-head $\times$ 4-task ablation sweep (§3, §5.1), the per-head zero-out protocol, and the 141-pair text-probe regression are tractable at 31B; the same protocols at 400--1000B+ scale are roughly an order of magnitude more expensive per forward pass and infeasible at this paper's compute budget. Gemma 4 31B is the smallest substrate at which the dual-measurement protocol reaches signal at independent-research compute.

*Geometry density predicts substrate quality.* The exaptation hypothesis (§3) predicts pretrained mid-band weights encode reusable computational primitives. A model achieving frontier-Elo at 30B vs ~1T parameters must, by capacity-vs-competence arithmetic, store its language-modeling competence in a more compressed representational geometry --- fewer parameters per unit of encoded function, hence less margin for memorization-style high-dimensional fillers in the weights. Compressed pretraining geometry should therefore give *cleaner* recovery of the exapted circuits the paper identifies. This aligns with the deep-and-cheap-learning argument of \citet{lin2017why} adopted in §1 (compositionality lets good models compress structure efficiently) and is consistent with §5.4 (50% of singular values needed for 90% spectral energy in our slice; high-rank but structurally sparse). We treat "compressed substrate $\rightarrow$ cleaner exapted-circuit recovery" as a working prediction of the framework, not an established empirical result; testing it requires the cross-model replication pre-registered in §12 limit 2.

The mechanism claim remains single-model. The exaptation prediction (§5) is that analogous heads should be identifiable in any frontier-scale text-pretrained transformer at architecture-dependent head-numbering; if confirmed on Llama 3 405B, DeepSeek-V3, or Qwen 3, the framing here generalizes.

**Trainable interface.** (i) Linear encoder $\rightarrow$ 5376-d. (ii) Per-channel input-statistics matcher aligned to Gemma's English-prose activation statistics (calibrated once, frozen). (iii) Linear output decoder. Ablation variants: FiLM adapter (~5M), NTM memory (~500K), 60M-param transformer adapter (interface-scaling test). None necessary for working tasks.

**Tasks.** *Supervised:* copy, associative recall, 1D CA Rule 90/110, binary addition, multi-task, Dyck-2, 2D GoL (raster + Hilbert). *Continuous-valued:* NARMA-10, NARMA-30, Mackey-Glass $\tau{=}17$, Lorenz-z. *Behavior cloning:* Atari Pong (RAM), Sokoban (Boxoban), MiniGrid MultiRoom-N4-S5. *D4RL:* halfcheetah-medium-v2, hopper-medium-v2, walker2d-medium-v2. All supervised + BC: AdamW, lr=3e-4, 50k steps, batch 32, grad-clip 10. No per-task hyperparameter tuning on headline numbers.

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

For 95 diverse English sentences, we compute each head's attention pattern and score it on eight dimensions:

- **TxtCopy**: attention to tokens that match current token's lemma/type (copying signature).
- **Induction**: attention to tokens following a previous occurrence of current token.
- **PrevToken**: attention to the immediately preceding token.
- **ContentSim**: attention to semantically similar tokens.
- **BOS-sink**: attention mass on BOS.
- **PositionalStride**: peaks at fixed offsets.
- **Entropy**: distribution sharpness.
- **MeanDistance**: average attended distance.

Each per-head score is divided by the slice-wide mean. Ratios above 1.5× indicate a single-function head.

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

TxtCopy is the modal classification among the 141 critical (task, head) pairs (41% of those pairs; 18% of all 192 slice heads have TxtCopy as their #1 feature above 1.5× threshold). The aggregate claim "all four #1 ablation-critical heads classify as TxtCopy" involves only **three distinct heads**, since L27.28 is #1 for both copy and addition. Under independence, the base-rate probability that three randomly drawn critical heads all classify as TxtCopy is $0.41^{3}$ $\approx$ 6.9% — statistically distinguishable from random but not overwhelming, and weaker than the $0.41^{4}$ figure naive independence would suggest. The sharp single-head cases (L27.28 at 2.6×, L26.28 at 3.7×) carry the claim; the aggregate is supporting, not primary. We lead with L26.28 because its 3.7× ratio is substantially above modal chance regardless of how the aggregate reads.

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

Does the CA R90 advantage hold across learning rates? FrozenGemma-L24-29 vs LSTM-NTM-small (LSTM 256, the Graves baseline) at 50k steps:

| LR | LSTM-NTM-small L30 | FrozenGemma-L24-29 L30 | FrozenGemma-L24-29/LSTM-NTM-small ratio |
|---|---:|---:|---:|
| 1e-4 | 0.402 | 0.214 | **1.88×** |
| **3e-4** (canonical) | 0.393 | 0.252 | **1.56×** |
| 1e-3 | 0.348 | — | not run |

Advantage **widens** at lower LR (1.56× → 1.88× from 3e-4 to 1e-4). At LSTM-NTM-small's best LR (1e-3, L30 = 0.348), FrozenGemma-L24-29 at 3e-4 (0.252) still wins 1.38×. The advantage is not a hyperparameter artifact within the tested range. *Caveat:* the matched-capacity LR sweep (vs LSTM-matched 6.1M, hidden=864) was not completed before compute shutdown; the table above uses LSTM-NTM-small (0.56M) as the LSTM baseline. FrozenGemma-L24-29 at lr=1e-3 was not run; whether 3e-4 is the maximum stable LR is therefore unverified at the artifact level. Addresses the Naik--Gupta methodology objection within the LSTM-NTM-small comparison.

![LR robustness on CA R90](figures/fig9_lr_sweep.pdf){width=85%}

**Figure 9. LR robustness.** *FrozenGemma-L24-29 vs. LSTM-NTM-small CA R90 L30 best-checkpoint per-bit error across two learning rates (1e-4, 3e-4). Ratios annotated above each pair. At lr=1e-4 the advantage widens to 1.88×. lr=1e-3 was run for LSTM-NTM-small only (0.348); FrozenGemma-L24-29 lr=1e-3 not completed (compute shutdown).*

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

Scaling the adapter up (NTM N=128, 60M transformer adapter §5.6) does not help; scaling it down (linear decoder, 3-layer slice) does not hurt. The trainable interface is a conduit, not the computation. This rules out the adapter-does-the-work alternative for the head-identification finding (§3): if the adapter were the computer, the head-ablation criticality would not localize to specific Gemma heads.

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

SVD on Q, K, V, O, MLP matrices shows high effective rank — ~50% of singular values needed to capture 90% of spectral energy. Truncating output projections to top 256 singular components (~5% of full rank) collapses task performance to random chance. **Each critical head uses high-dimensional geometry**, even though only a sparse subset of heads is recruited.

Memorization signature: a 60M-param transformer adapter can memorize the GoL training distribution (near-zero in-dist error) while failing catastrophically OOD. Sokoban BC reproduces this — 60% training solve rate, 0% held-out. High-rank capacity supports training-set memorization without generalization; separate from exaptation.

### 5.5 L29 as non-residual extraction interface

When downstream extraction uses the **residual stream** (canonical FrozenGemma-L24-29-thin), the per-task top layer spreads across L26–L28. When extraction uses **non-residual signals** (K/V projections, attention-score adjacency), the per-task top layer shifts to **L29 — the only full-attention layer in the slice**:

| Extraction | Dyck-2 top | Copy top | GoL top | AR top |
|---|---|---|---|---|
| HR (per-head o_proj) | L27+L28 | L28-29 | uniform | L26 |
| LIMe (multi-layer K/V) | **L29 only** | L24+L28 | L24+L28 | L28 |
| AGCN (attention GCN) | — | **L29 only** | **L29 only** | — |

The substrate's computation is distributed across L24–L28; the information useful to non-residual extractions concentrates at L29. A structural property of extraction, consistent with the exaptation finding: the exapted heads live in L26-L28, and L29's global attention is the bottleneck through which non-residual readouts access them.

### 5.6 What doesn't matter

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

| Config | Seed | L30 best-ckpt |
|---|---|---:|
| LSTM-NTM-small (LSTM+NTM) | 42 | 0.1934 |
| LSTM-NTM-small | 1337 | 0.1967 |
| **LSTM-NTM-small mean (n=2)** | — | **0.1951** |
| ADD_FrozenGemma-L24-29 | 42 | 0.2075 |
| ADD_FrozenGemma-L24-29 | 1337 | 0.2031 |
| ADD_FrozenGemma-L24-29 | 99 | 0.2166 |
| **ADD_FrozenGemma-L24-29 mean (n=3)** | — | **0.2091** |

Strict best-ckpt + n=3: LSTM-NTM-small beats FrozenGemma-L24-29 by 7%. The v1.3–v1.6 "geometry wins addition" claim was a final-step artifact at smaller n.

Exaptation still applies — L27.28 remains the critical head (§3) — **but decoding precision at OOD fails**. The exapted heads identify position and suggest carry values; the decoder cannot cleanly compose this into zero-error multi-bit propagation.

### 6.6 Memorization ceilings — Sokoban, MiniGrid, Pong

- **Sokoban BC**: 4× action-accuracy speedup; 0% held-out solve rate across all architectures (FrozenGemma-L24-29-thin 60% training / 0% held-out). Memorization without generalization.
- **MiniGrid MultiRoom-N4-S5**: LSTM-NTM-small beats FrozenGemma-L24-29 by 1.4% at 10-envs. Environment-OOD generalization outside exapted coverage.
- **Pong BC**: all architectures hit ~74% action-accuracy ceiling (LSTM-NTM-small 6.2M = FrozenGemma-L24-29-thin 742K = Trained-Transformer 30M). Task data-bound; Trained-Transformer 30M-transformer comparison is the one matched-compute trained-transformer baseline we ran (§12). Null result; data quality is the bottleneck.

### 6.7 The unified boundary statement

The substrate supports token-matching primitives and pattern-completion with bounded length-OOD radius. It does not support (a) unbounded state accumulation (Dyck), (b) 2D relational computation (GoL), (c) smooth continuous regression (reservoir, precise addition, HalfCheetah precision), (d) environment-OOD generalization (MiniGrid, Sokoban rollout), (e) stable recovery under compounding error (Hopper).

The boundary runs along a **pattern-completion vs precision-regression** axis, not along discrete/continuous. Walker2d sits on the pattern-completion side — see §9.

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

**Scope.** This is a vs-LSTM claim. Against the matched-capacity from-scratch trained transformer (Trained-Transformer, §4.6), the picture is mixed: on copy and Dyck-2 the sample-efficiency advantage does not generalize past LSTM (Trained-Transformer matches or beats FrozenGemma-L24-29/FrozenGemma-L24-29-thin at the L30 best-checkpoint metric); on AR the advantage strengthens (Trained-Transformer cannot solve AR at all under our protocol). We did not run a wall-time matched-budget sample-efficiency comparison vs Trained-Transformer at fixed compute.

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

The headline 492× ratio is at the training-edge length (L20), not strictly past-training-width. The first strictly-OOD row is L30 at 1.12×. Read together: FrozenGemma generalizes to the top of the training-length range while LSTM-matched does not (LSTM-matched does not internalize full-length CA R90 under our protocol — additional training to 50k does not close the L20 gap), and the OOD radius past the training boundary is short (1.12× at L30, tied by L40). This is a "training-coverage + short OOD radius" effect, not a wide-radius OOD generalization claim. Vs the matched-capacity from-scratch trained transformer (Trained-Transformer, 6.36M, §4.6) the L20 ratio is 217× at Trained-Transformer-best LR — the effect survives matched-capacity trained-transformer control.

On CA Rule 110 the narrow-band advantage flips at Trained-Transformer-best LR (§4.6): FrozenGemma-L24-29 narrowly leads at L20 but Trained-Transformer beats FrozenGemma-L24-29 at L30 by 2.4×. Associative recall shows the strongest pretraining-load-bearing effect (§4.6.1, FrozenGemma-L24-29 vs Trained-Transformer 8.7×) but is not a length-OOD finding — it is an in-distribution-difficulty finding.

### 7.3 Prediction — copy-family replication at seed scale

Copy (directly reuses TxtCopy head L27.28 from §3) should show stable advantage across seeds.

Observed: FrozenGemma-L24-29 copy mean L30 = 0.181, population std = 0.037, n=6 seeds (42, 99, 101, 202, 303, 1337; s404 lost to compute shutdown; data pooled across A5 and A5_smooth_sharp configs as recorded in `docs/BASELINES.md`). LSTM-NTM-small copy mean L30 = 0.249, population std = 0.0005, n=2 (s42, s1337). FrozenGemma-L24-29 wins copy by 1.38×; FrozenGemma-L24-29 (0.181 ± 0.037) and LSTM-NTM-small (0.249 ± 0.0005) std-based CIs non-overlapping.

![Copy n=6 seed replication — non-overlapping CIs](figures/fig8_copy_seeds.pdf){width=65%}

**Figure 8. Copy seed replication.** *Copy L30 best-checkpoint per-bit error per seed. Horizontal bars = per-group mean; vertical lines = ±1 population std. FrozenGemma-L24-29 (n=6) at 0.181 ± 0.037; LSTM-NTM-small (n=2) at 0.249 ± 0.0005. Ratio 1.38×. Confidence intervals non-overlapping. Caveat: LSTM-NTM-small std at n=2 is the population std of two samples and is therefore a tight summary, not a robust spread estimate; the non-overlap conclusion holds even under sample-std (n−1) inflation.*

---

## 8. Exaptation predicts distillation strategy

### 8.1 Setup

Student: 4-layer pre-LN decoder transformer, hidden=256, 5.27M trainable. Teacher: FrozenGemma-L24-29-thin-like pipeline wrapping frozen Gemma L24–L29 (113K trainable around frozen slice). Letting $s_\ell \in \mathbb{R}^{256}$ denote student layer-$\ell$ hidden states and $t_m \in \mathbb{R}^{5376}$ denote Gemma layer-$m$ hidden states at matched positions, the joint objective is
$$
\mathcal{L} \;=\; \lambda_{\text{task}} \cdot \mathcal{L}_{\text{task}} \;+\; \lambda_{\text{aux}} \cdot \sum_{(\ell, m) \in \mathcal{H}} \mathcal{L}_{\text{aux}}(s_\ell,\, t_m),
$$
where $\mathcal{H}$ is a set of hint pairs (single-hint: $\{(\text{last},\,L29)\}$; multi-hint: $\{(1,24),(2,26),(3,28),(4,29)\}$) and $\mathcal{L}_{\text{aux}}$ is one of three alignment losses:

- **DS-MSE**: $\mathcal{L}_{\text{aux}}(s, t) = \| \mathrm{LN}(W\,\mathrm{LN}(s)) - \mathrm{LN}(t) \|_2^2$, learnable $W \in \mathbb{R}^{5376 \times 256}$ (outer LN on the projected student is a scale-control applied after $W$, matching the implementation).
- **DS-CKA**: unbiased HSIC CKA on student vs. *fixed* random-Gaussian-projected teacher $P\,t \in \mathbb{R}^{256}$.
- **DS-PROC**: orthogonal Procrustes residual, $\mathcal{L}_{\text{aux}}(s, t) = \| s - R\,(Pt) \|_2^2$ with $R \in \mathrm{O}(256)$ solved in fp64 SVD per batch.

Schedule: warmup (0–5k) $\lambda_{\text{task}}{=}0$, $\lambda_{\text{aux}}{=}1$; joint (5–35k) $\lambda_{\text{task}}{=}1$, $\lambda_{\text{aux}}{=}1$; fine-tune (35–50k) $\lambda_{\text{task}}{=}1$, $\lambda_{\text{aux}}{=}0.1$.

**Hint pairing.** Single = student final $\leftrightarrow$ Gemma L29. Multi = student L1$\leftrightarrow$G24, L2$\leftrightarrow$G26, L3$\leftrightarrow$G28, L4$\leftrightarrow$G29.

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

### 8.3 Copy — localized head, single-hint suffices

§3 shows L27.28 is a localized single dominant head for copy. Prediction: single-hint at L29 already captures the useful geometry; multi-hint does not improve.

Observed: DS-PROC single-hint L30 = 0.030 (1.2× better than Student-only 0.036 at best-ckpt), L60 = 0.263. Multi-hint does not beat single-hint on copy. Prediction confirmed.

### 8.4 CA R90 and addition — partial transfer

- **CA R90**: DS-PROC multi-hint L30 = 0.138 vs Student-only 0.171 (-19%). Partial throughout.
- **Addition**: DS-PROC L30 = 0.067 vs Student-only 0.085 (-21%). Partial at OOD boundary; in-dist saturated for both.

### 8.5 Aux-loss topology is load-bearing

Ablation: $\lambda_{\text{aux}}^{\text{finetune}}{=}0$ on AR DS-CKA-single. Student stays locked in failure basin even with 15k additional pure task-gradient steps — end-step L30 = 0.453 with $\lambda_{\text{aux}}^{\text{finetune}}{=}0$ vs 0.455 with $\lambda_{\text{aux}}^{\text{finetune}}{=}0.1$ (|ΔL30| = 0.0024; both runs share the pre-split best-checkpoint at step 14000 since the schedules diverge only at step 35000). Once aux loss pulls student into a bad basin, task gradients alone cannot escape. Hint placement is upstream of every other lever.

### 8.6 Portable behaviorally, not geometrically-minimal

The 256-d student after training does **not** hold a compressed Gemma geometry; it holds a **task-adapted projection** of Gemma's task-relevant subspace. DS-CKA single (matching 256-d CKA-aligned geometry) fails. DS-MSE succeeds because it projects back up to 5376 before measuring distance. Refined substrate claim: Gemma's mid-depth layers are a reusable source of task-relevant basis vectors, which a much smaller model can absorb via auxiliary alignment — but the alignment must happen in the teacher's native dimensionality, at the layer that hosts the relevant exapted circuit.

### 8.7 Substrate survives contrastive distillation on real text (training-dynamics only)

A 27.5M-parameter bidirectional student encoder trained on MS-MARCO BM25-50 triples (InfoNCE, $\tau{=}0.02$, 150k steps) with DS-PROC multi-hint auxiliary alignment to frozen Gemma L24–L29. Pre-reg deviation: the teacher contrastive term ($\lambda_t$) was forced to 0 in the implementation despite appearing in the schedule, so teacher signal enters the student only via the auxiliary alignment, not via a teacher-side InfoNCE.

Result: final training-set probe InfoNCE 0.087 vs batch-softmax-only baseline 0.189 — **2.2× lower** at matched compute. DS-MSE multi-hint (learnable $384\rightarrow5376$ projection, +8.3M params) ran worse than baseline through step 77.5k.

**Critical caveats.** (i) The "dev" probe is **not held out**: the configs share `dev_path == train_path`, so the 64-item probe lives in the training set and the DataLoader has revisited it many times by step 147.5k. The 2.2× ratio is therefore a training-loss-shape comparison, not a generalization metric. (ii) MTEB / BEIR / STS transfer is unmeasured — training server was terminated before MTEB evaluation and before DS-PROC checkpoint rsync completed. Cited as training-dynamics evidence that the exaptation $\rightarrow$ distillation-strategy link reproduces under a contrastive retrieval objective on real text — **not as a retrieval claim**. Both held-out re-evaluation and MTEB are pre-registered for the next compute window.

![Distill-embed — MS-MARCO training dynamics (transfer unmeasured)](figures/fig10_distill_embed.pdf){width=85%}

**Figure 10. Distill-embed training dynamics.** *MS-MARCO training-set probe InfoNCE loss (log scale) vs. training step, 150k steps; the probe set is a 64-item subset of the training data, not held-out (configs share `dev_path == train_path`). DS-PROC multi-hint reaches 0.087 vs. baseline 0.189 — a 2.2× lower training-loss shape at matched compute. DS-MSE multi-hint (with +8.3M learnable-projection params) runs worse than baseline through step 77.5k. **Held-out and MTEB evaluation unmeasured** (server shutdown before eval) — training-dynamics evidence only.*

---

## 9. Practical transfer — D4RL Walker2d (n=3)

**Scope.** A subsection, not a chapter. One task within D4RL locomotion. Cited because it's the first result on a standard real-world benchmark with literature baselines, replicated across three seeds under the best-checkpoint retention protocol discussed in §9.6.

### 9.1 Setup

Gemma-DT replaces Decision Transformer's 3-layer GPT-2 body with frozen Gemma L24–L29. Trainable interface: r_embed Linear(1, 5376), s_embed Linear(17, 5376), a_embed Linear(6, 5376), position Embedding(60, 5376), action head Linear(5376, 6), LayerNorm + input-statistics matcher. Walker2d trainable: 521,478. DT reference: ~1.2M. Frozen: 2.93B.

### 9.2 Result

Best-checkpoint normalized score across three seeds (full-episode rollouts, 10 episodes per eval):

| Seed | Peak iter | Best-ckpt norm score |
|---:|---:|---:|
| s42 | 20k | 75.8 |
| s1337 | 80k | 75.6 |
| s2024 | 60k | 77.1 |
| **mean ± std** | — | **76.2 ± 0.8** |

All three seeds independently exceed Chen 2021 DT (74.0, ~1.2M trainable) at 521K trainable parameters — roughly $0.43\times$ DT's trainable count. Also exceeds BC (63.9), approaches CQL (72.5) and IQL (78.3).

Peak-iteration distribution is near-uniform across the [20k, 80k] training budget and each seed exhibits a qualitatively distinct collapse profile (early terminal on s42; permanent bimodal oscillation on s1337; late terminal after long oscillation on s2024). We discuss this dispersion and its implications for sample-efficiency claims in §9.4 and for experimental methodology in §9.6.

![Walker2d-medium-v2 — n=3](figures/fig6_walker2d.pdf){width=85%}

**Figure 6. Walker2d n=3 result.** *Gemma-DT D4RL normalized score: per-seed best-checkpoint trajectories (s42, s1337, s2024). All three seeds reach DT-parity; peak iterations are dispersed across the training budget. Reference lines: BC (63.9), DT 1.2M (74.0), IQL (78.3). Trainable parameters: 521K (vs DT 1.2M).*

### 9.3 Interpretation

Walker2d's dynamics admit pattern-completion-style policy prediction (the exapted-primitive side of §6.7 axis). HalfCheetah's fine-continuous-control precision and Hopper's compounding-error recovery do not. The n=3 result is consistent with the coverage map of §6 — all three seeds independently reach DT-parity, placing Walker2d on the side of the axis where exapted primitives apply, with tight cross-seed variance ($\sigma = 0.8$ on a 76-point scale) at the ceiling.

### 9.4 Sample efficiency — open question

Whether Gemma-DT reaches DT-parity at *fewer training steps* than from-scratch DT is under active investigation but not yet claimable. Peak normalized score across our three seeds occurred at iteration 20k (s42=75.8), 80k (s1337=75.6), and 60k (s2024=77.1) — a near-uniform distribution across the training budget. One seed (s42) did reach DT-parity in approximately half the standard training schedule. However, the offline-RL instability documented in §9.6 — training loss $\approx 0.04$ held constant while eval score swung 0 to 77 across seeds under identical configuration — prevents us from attributing the s42 early peak to substrate effects rather than seed variance.

Resolving this requires (a) a larger seed sweep to estimate the peak-iteration distribution, (b) matched-compute from-scratch DT under the same per-iter checkpointing and online-eval protocol, and (c) learning-curve comparison under matched wall-time rather than iteration count. We flag sample-efficiency-on-Walker2d as an open direction of this research program; we do not claim it as a result of this paper.

### 9.5 Limitations

- **Walker2d only.** HalfCheetah and Hopper do not transfer (§6.4); boundary inside locomotion-control untested beyond one task.
- **Best-checkpoint required.** `final.pt` normalized score varied 0.1–61.9 across same-configuration seeds. A training protocol that retains only `final.pt` selects a dead policy with non-trivial probability; per-iter checkpointing + online-eval history is mandatory.
- **No matched-param random-init comparator (FullTrainDT).** A from-scratch DT at 521K trainable parameters was scoped out. The 76.2 score could in principle reflect the DT sequence-modeling architecture rather than Gemma-substrate contribution. Partial defense: the existing DT baseline (74.0 at 1.2M) is $\sim 2.3\times$ our trainable count, so the parameter-efficiency sub-claim — DT-parity at $0.43\times$ trainable — holds against the published DT regardless of FullTrainDT.
- **Literature-baseline DT.** The Chen 2021 DT is $n=1$ in the original report; our $n=3$ is on our side of the comparison, not theirs.
- **$n=3$ only.** Larger seed sweeps pre-registered; additional locomotion tasks (hopper, halfcheetah under DT formulation, AntMaze, FrankaKitchen) pre-registered.
- **Inference-compute asymmetry.** The "$0.43\times$ DT's trainable parameters" comparison covers gradient-update cost, not per-step inference cost. Each forward pass routes a 60-token sequence through 2.93B frozen Gemma parameters in addition to the 521K trainable interface, so per-step inference FLOPs are approximately $\tfrac{2 \cdot 2.93\text{B} \cdot 60}{2 \cdot 1.2\text{M} \cdot 60} \approx 2{,}400\times$ higher than DT's GPT-2 body. Trainable-parameter parity is the right metric for fine-tuning efficiency; deployment-FLOPs are the relevant metric for robotics latency, and on that axis Gemma-DT is much more expensive than DT.

Honest framing: replicated $n=3$ evidence that the exaptation-supported primitives transfer to at least one standard real-world benchmark at substantially fewer trainable parameters. Not a practical-deployment claim; not a sample-efficiency claim (§9.4).

### 9.6 Methodology — $n=1$ in offline RL is structurally unreliable

Our initial Walker2d report was $n=1$ (s42) and produced three candidate findings: (a) `torch.compile` yields sample-efficiency gains (peak at 20k vs un-compiled peak later in the schedule); (b) optimized runs collapse earlier than un-optimized; (c) a single characteristic collapse profile. All three were falsified at $n=3$. `torch.compile` is a $1.43\times$ wall-time speedup, not a quality change: the un-compiled baseline reaches the same ceiling at a different but also-variable peak iteration. Peak iteration across seeds is near-uniform in the training window, not preferentially early. Collapse profile is seed-specific — early terminal, permanent bimodal oscillation, late terminal after oscillation.

Training loss gave no signal throughout. Loss remained $\approx 0.04$ across all three seeds while evaluation scores diverged from 0 to 77 under identical configuration. An early-stopping criterion based on training loss would have terminated each run at a random iteration uncorrelated with policy quality.

Best-checkpoint retention is load-bearing. `final.pt` normalized score varied 0.1 to 61.9 across same-configuration seeds. A protocol that retains only the final checkpoint selects a dead policy with probability roughly $2/3$ in this regime. Per-iteration checkpointing combined with online-evaluation history during training is the only information from which the ceiling can be recovered after the fact.

This generalizes the cross-project best-checkpoint discipline established for supervised tasks (see `docs/BASELINES.md`) to offline RL specifically, where the instability is larger and the training-loss / eval-return decoupling is more extreme. We flag it because the offline-RL literature commonly reports $n=1$ results, a practice incompatible with the instability structure we observe. Reviewers comparing Walker2d numbers against published DT ($n=1$), CQL, or IQL baselines should weight this.

---

## 10. The extraction surface

The architecture used throughout is the simplest possible extraction. The substrate has internal signals — per-head outputs, K/V projections, attention-score matrices, intermediate layer residuals — that single-tap residual extraction collapses. §6's boundaries are properties of (substrate, extraction) pairs.

Five extraction surfaces tested:

| Surface | Reads | Key finding |
|---|---|---|
| **Residual** (FrozenGemma-L24-29-thin, canonical) | Post-L29 residual | Baseline; wins on working tasks |
| **Per-head** (HR) | 192 per-head outputs + gate | No working-task improvement; task-specific gate patterns |
| **Multi-layer K/V** (LIMe) | K/V from each of 6 layers | Dyck-2 plateau holds; L29 dominates (§5.5) |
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

**Decision Transformer \citep{chen2021decision}** — sequence modeling for offline RL. §9 substitutes frozen Gemma for DT's 3-layer GPT-2 body, replicating Walker2d performance ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ DT's trainable parameters.

**Reservoir computing (\citet{jaeger2001echo}, \citet{maass2002liquid}).** §6.3 shows frozen text-pretrained transformers do not outperform classical ESNs on continuous-valued reservoir tasks.

Parameter-efficient fine-tuning / adapters (\citet{houlsby2019parameter}, \citet{pfeiffer2020adapterfusion}, LoRA \citep{hu2021lora}). Adapter literature targets in-domain fine-tuning of existing model capabilities; we target transfer to non-language domains via exapted circuits.

Distillation (\citet{hinton2015distilling}; CKA-based, SVCCA-based geometric distillation). §8 finds that **circuit layout predicts distillation strategy** — localized circuits distill via single-hint, distributed circuits require multi-hint. A practical consequence of the exaptation claim.

Universal Transformers (\citet{dehghani2018universal}), PonderNet (\citet{banino2021pondernet}) use iterative depth. §5.6/§10 show cycling a *frozen* slice does not extend computational power — fixed weights iterated compute a fixed-point function, not a universal computer.

---

## 12. Limits

1. **n=1 on key recent results.** DS-PROC multi-hint AR at s1337 differs substantially from s42 at OOD. AGCN copy improvement single-seed. Multi-task routing single-seed (Appendix L).

2. **Single-model exaptation claim.** Only Gemma 4 31B tested. Whether L26.28 or equivalent heads exist in Llama 3 405B, DeepSeek-V3, or other frontier-scale text-pretrained models is untested. The exaptation mechanism predicts they should, with architecture-dependent head-numbering. The effect should also scale with the number of identifiable functional heads in the pretrained slice — at Gemma 4 31B, L24--L29 contains 192 heads and $\geq 4$ independently-identifiable exapted circuits, while smaller text transformers carry fewer (e.g. no induction heads below 2B per \citet{olsson2022induction}). Cross-model and cross-scale replication is pre-registered.

3. **Matched-compute trained-transformer baseline — partial closure (4 of 6 sub-cases).** §4.6 reports a matched-capacity from-scratch trained transformer (Trained-Transformer, 6.36M, $n=2$, LR sweep) on CA R90, copy, AR, and Dyck-2. **Surviving frozen-Gemma transfer claims**: AR L30 (FrozenGemma-L24-29 wins 8.7×) and CA R90 narrow-band L20 (FrozenGemma-L24-29 wins 217×). **Closures**: copy (Trained-Transformer wins 2.85×), Dyck-2 (Trained-Transformer wins 25×), CA R90 mid-band L30 (Trained-Transformer wins 1.57×), CA R110 (Trained-Transformer wins 2.4×). **Open sub-cases**: addition, GoL, Walker2d (FullTrainDT). The exaptation claim (§3) is independent of this sweep. Per §9.6, any new offline-RL comparator must use $n \geq 3$ with per-iter checkpointing. Appendix K details remaining sub-cases. **Walker2d sub-case**: no FullTrainDT (matched-param random-init DT at 521K) was run, leaving a Gemma-substrate-vs-DT-architecture confound open; however, the parameter-efficiency sub-claim (DT-parity at $0.43\times$ published-DT trainable count) holds independent of FullTrainDT.

4. **Extraction surfaces not exhausted.** Steering vectors, prefix-tuning, text-K/V retrieval memory queued. Whether these break §6 boundaries is open.

5. **Distill-embed eval not held-out + MTEB not measured.** §8.7 reports loss on a 64-item probe drawn from the training set (configs share `dev_path == train_path`); the 2.2× ratio is training-loss-shape evidence, not generalization. MTEB / BEIR / STS transfer also unmeasured (server shutdown). Held-out re-run + MTEB pre-registered for next compute window.

6. **D4RL: only Walker2d-medium tested within locomotion.** HalfCheetah and Hopper do not transfer (§6.4). AntMaze, FrankaKitchen, Adroit untested.

7. **LR sweep limited to CA R90.** Copy 1.38× and AR 7× rely on canonical lr=3e-4.

8. **Action-accuracy vs task-success.** §7.1 Sokoban caveat applies to all BC evaluations. Where rollout was not run, accuracy is provisional.

9. **Compute exhausted before boundary proofs.** Steering vectors, text-K/V reservoir, multi-hop AR extensions could not run.

10. **Theoretical framework absent.** No theory maps the exapted-primitive inventory to pretraining properties. Empirical map is ahead of theory.

11. **Task-selection lineage.** The four working tasks (copy, associative recall, CA Rule 90, binary addition) inherit from the Neural Turing Machine lineage (Graves et al. 2014), where they were designed specifically to exercise content-based and location-based addressing — primitives that overlap substantially with text copying, induction, and previous-token attention. A reviewer could reasonably argue that the exaptation finding is partially circular: we chose tasks that exercise primitives we already had reason to believe language models contain, then showed the language heads are recruited. Two partial defenses. First, the Dyck-2 plateau was pre-registered (Prediction B: frozen Gemma does not help) and confirmed; Dyck-2 is also an NTM-adjacent task but one where the exaptation pattern *does not* rescue performance, so the framework predicts differential outcomes rather than uniform positive. Second, the Walker2d result (§9) and reservoir benchmarks (§6.3) are outside the NTM lineage and yield one positive + one negative respectively, consistent with the pattern-completion-vs-precision-regression axis rather than with "any NTM-lineage task wins." A stronger defense requires tasks whose primitives are *orthogonal* to text — a direction we flag as future work (§13).

---

## 13. Discussion and future work

The exaptation finding is a precondition, not a deployment result. It establishes that specific computational structure inside a pretrained text transformer is identifiable at the individual-head level by a dual-measurement protocol. Whether identifying that structure also produces a transfer-helps advantage depends on what the strongest matched-capacity baseline can do on a given task. §4.6 narrows the surviving transfer-helps claim to (associative recall) and (CA R90 narrow-band length-OOD); on copy, Dyck-2, and CA mid-band L30 a matched-capacity from-scratch trained transformer matches or exceeds the frozen-Gemma pipeline. The mechanism finding (§3) is unaffected. Four follow-ups map onto the larger research program.

**Cross-model generalization.** L26.28 is a head in Gemma 4 31B. Whether analogous exapted heads exist in Llama 3, DeepSeek-V3, or Qwen — and whether they can be identified by the same dual-measurement probing protocol — is the first experiment to run. If the mechanism is general, the research program has a foundation; if it is specific to Gemma, the finding is narrower than claimed. The 141-pair sweep (§5.1) gives a template: run the same protocol on a new model, measure whether the text-probe and ablation top-1 heads coincide at the same rate.

**Scarce-data transfer.** Walker2d (§9) replicates Decision Transformer at $0.43\times$ the trainable parameters across three independent seeds ($76.2 \pm 0.8$). The real test of "borrowed geometry for robotics" is a task where from-scratch training is not competitive at any data budget — AntMaze (sparse-reward navigation), FrankaKitchen (manipulation skill chaining), or a real-robot manipulation benchmark — and where the exapted primitives in §3 can be traced to specific policy sub-computations. Sample-efficiency as a separate claim (§9.4) is an open sub-question of this direction. This is the direction the research program was designed to enable.

**Circuit identification on Gemma-DT.** Walker2d establishes a ceiling match; it does not establish a mechanism match. The remaining question is whether the same exapted heads identified on the supervised tasks (§3, §5) — L26.28, L27.28, and the broader TxtCopy/Induction/PrevToken primitives — are recruited inside the Gemma-DT body when it predicts actions from (R, s, a) token sequences. A positive finding would extend the exaptation claim from text$\rightarrow$sequence to text$\rightarrow$control. A negative finding would narrow the Walker2d result to an architectural-wrapper effect without mechanism continuity. The head-ablation protocol from §3.2 applies directly; compute is modest.

**Extraction surface expansion.** §10 shows five extraction surfaces tested; steering vectors, prefix-tuning, and text-K/V retrieval memory are queued but not yet run. Whether any of these unlock the boundaries in §6 is the cleanest engineering question the paper leaves open. A positive result on Dyck-2 or GoL from an unexplored surface would substantially change the coverage map and would shift the interpretation of §6 from "structural substrate limit" toward "extraction-choice artifact."

The larger claim — that pretrained transformer weights are a structured computational resource that can be borrowed, at near-zero marginal cost, for problems pretraining never saw — is not settled by this paper. **It is made less speculative by it.** The §4.6 closures sharpen the claim rather than disprove it: where the borrowed structure cannot be matched by a from-scratch model at comparable compute (AR, CA L20), the borrowing is real. Where a from-scratch model at matched compute does the same job (copy, Dyck-2, CA mid-band L30), the mechanistic exaptation observation still holds but the transfer advantage was either an artifact of the LSTM comparison or not specific to pretrained weights at all. The honest reading is: pretraining produces identifiable circuits; whether the circuits are uniquely useful depends on the task.

---

## Appendix — preserved from v1.8

- **Appendix A**: Full per-task training curves (supervised + RL + D4RL), all seeds, best-checkpoint trajectories.
- **Appendix B**: FrozenRandom-GPT2 n=2 replication details (copy + addition + CA), failure-mode analysis.
- **Appendix C**: LR sweep full results (lr $\in \{1\mathrm{e}{-4}, 3\mathrm{e}{-4}, 1\mathrm{e}{-3}\}$, CA R90 + spot checks on copy and AR).
- **Appendix D**: All 141 critical (task, head) pairs + text-probing scores, full exaptation table.
- **Appendix E**: Distillation hyperparameters + ablations (schedule, $\lambda_{\text{aux}}^{\text{finetune}}$ ablation, seed-sensitivity traces for AR DS-PROC-MH, full distill-embed metrics).
- **Appendix F**: Pre-registration documents (Dyck-2, Sokoban, Pong, reservoir, distillation, D4RL) + prediction scorecards.
- **Appendix G**: D4RL full training trajectories, Hopper catastrophic-collapse analysis, best-checkpoint selection justification.
- **Appendix H**: Extraction-surface full tables (HR, LIMe, AGCN, recurrent-depth, KV-cache-memory).
- **Appendix I**: Baseline-discipline protocol (`scripts/compute_baselines.py`, `docs/BASELINES.md @ f257032`).
- **Appendix J**: Memorization-without-generalization signatures (60M GoL adapter, Sokoban rollout) — data and diagnostic plots.
- **Appendix K** — **Matched-compute trained-transformer baseline (4 of 6 sub-cases closed; full results in §4.6)**:
  - **§3 exaptation**: unchanged on every sub-case. Head identification is a fact about the frozen network.
  - **§4.1 FrozenRandom-GPT2 / §4.3 FrozenGemma-L24-29-random caveat**: unchanged. Architecture-alone and scaling-pathology confounds. (DINOv2 cross-modality reported only in Appendix N.)
  - **CA R90 sub-case (closed; §4.6.4)**: FrozenGemma-L24-29 wins L20 217× vs Trained-Transformer (narrow-band claim survives). Trained-Transformer wins L30 1.57× vs FrozenGemma-L24-29 (mid-band claim collapses). Source: `docs/BASELINES.md @ f257032`; raw runs at `results/CA_MT_r90/`, `results/CA_MT_r90_lr1e4/`. Compute used: 9 L40S GPU-hours.
  - **Copy sub-case (closed; §4.6.2)**: Trained-Transformer wins L30 2.85× vs FrozenGemma-L24-29-thin. The frozen-Gemma copy advantage was a finite-LR / finite-capacity artifact relative to LSTM. Raw runs: `results/MT_copy/`.
  - **AR sub-case (closed; §4.6.1)**: FrozenGemma-L24-29 wins L30 8.7× vs Trained-Transformer. Trained-Transformer cannot solve AR at all under our protocol. Strongest surviving frozen-Gemma transfer claim. Raw runs: `results/MT_assoc_recall/`.
  - **Dyck-2 sub-case (closed; §4.6.3)**: Trained-Transformer wins L30 25× vs FrozenGemma-L24-29-thin mean and 33× vs the deepest 18-layer frozen control. The plateau is frozen-LM-mid-band-specific, not architectural; §6.1 develops the framing. Raw runs: `results/Dyck_MT/`.
  - **§7.1 sample efficiency**: revised against verified per-step `metrics.json` step-to-threshold trajectories — vs LSTM, FrozenGemma wins copy (~3×), AR (LSTM does not converge to <0.01 within 50k under our protocol), CA R90 (~2×); LSTM beats FrozenGemma on binary addition (~1.4×). The original "2--6×" headline was based on incorrect threshold-crossing values. Sample efficiency vs Trained-Transformer at matched compute untested.
  - **§7.2 length-OOD**: 492× over LSTM-matched at CA R90 training-edge L20 (n=2 mean) holds; **217× over Trained-Transformer at CA R90 L20** also holds (§4.6.4). The headline ratio is at the training-edge length, not strictly past-training-width — first strictly-OOD length L30 is 1.12×. On copy / AR length-OOD, length-extrapolation comparison vs Trained-Transformer not directly reported; Trained-Transformer matches or beats FrozenGemma-L24-29-thin on copy at L60+ (§4.6.2).
  - **§9 Walker2d (open)**: literature-cited DT at ~1.2M vs our 521K is a trained-transformer data point, $2.3\times$ gap, from literature. FullTrainDT (matched-param 521K random-init DT, $n \geq 3$, per-iter checkpointing) not run. Pre-registered.
  - **§8 distillation**: unchanged. Student-with-teacher vs student-without-teacher.
  - **Open sub-cases**: addition, GoL, Walker2d FullTrainDT.
- **Appendix L** — **Multi-task shared adapter (n=1 observation)**: A single trained interface with 128-param task-ID embedding routes across four tasks. At matched-exposure budget (12.5k effective per-task), 3/5 task-length pairs show positive transfer through the shared interface, 1 ties, 1 favors per-task. n=1 seed; cannot support body-text primitive-sharing claim per Nanda's one-seed rule. Reported as an observation; upgrade requires $n \geq 3$ replication.

| Task / metric | Per-task FrozenGemma-L24-29 (12.5k best) | Multi-task (50k total best) | Verdict |
|---|---:|---:|---|
| Copy L30 | 0.188 | 0.225 | per-task 1.2× |
| AR L30 | 0.051 | 0.051 | tied |
| CA R90 L20 | 0.133 | 0.076 | Trained-Transformer 1.7× |
| CA R90 L30 | 0.325 | 0.234 | Trained-Transformer 1.4× |
| Addition L30 | 0.361 | 0.254 | Trained-Transformer 1.4× |

- **Appendix N — Cross-modality control (vintage caveat)**. Frozen DINOv2-base L4--L9 (86M, 6 layers, hidden 768; \citet{oquab2024dinov2}) substituted as backbone in the FrozenGemma-L24-29 wrapper, causal mask applied, otherwise identical training. Fails every task in the suite: copy L30 = 0.34, CA R90 L10 = 0.27 (indistinguishable from LSTM), addition and AR similarly negative. Two structural caveats limit the conclusion that can be drawn from this. **Vintage**: DINOv2 was current at experiment-time (mid-2024) but has since been superseded by DINOv3, V-JEPA 2, AIMv2, and SigLIP-2; we did not back-test under our protocol with newer vision SSL transformers. **Scale**: even DINOv3-giant ($\sim 7$B) is roughly an order of magnitude smaller than Gemma 4 31B's pretraining compute. A scale-matched cross-modality control is currently impossible because no vision foundation model exists at compute parity with frontier text LLMs --- a structural property of the cross-modality literature, not of our experiment. The result therefore reads only as: a 2024-vintage 86M-parameter vision SSL transformer fails our task suite. The strictly stronger claim "no vision pretraining transfers" requires a frontier-scale vision substrate that does not yet exist.
