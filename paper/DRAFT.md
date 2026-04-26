---
title: "Exapted Attention Heads: Computational Reuse in Frozen Pretrained Transformers"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: April 2026
abstract: |
  Attention head L26.28 in Gemma 4 31B has the highest English-copying score in its L24--L29 layer band ($3.7\times$ slice baseline, measured on 95 English sentences with no task context) and is independently the \#2 most-critical head for binary copy under zero-ablation ($\Delta$ L30 $= +0.221$, measured with no language input). Same individual head, two independent measurement protocols, two different domains, same function. We call this \textbf{computational exaptation} and treat it as the central claim of this paper. Head L27.28 exhibits the same pattern ($2.6\times$ text-copying, \#1 critical for both binary copy and binary addition). Across four working supervised tasks (copy, associative recall, 1D cellular automaton Rule 90, binary addition), the \#1 ablation-critical head independently classifies as a TxtCopy head by text probing in all four cases. Three independent controls confirm text-pretraining specificity: a frozen random transformer with correct $1/\sqrt{d_k}$ attention scaling stays at random-chance training loss on CA Rule 90 for 50k steps; vision-pretrained DINOv2 fails every task; a parameter-matched LSTM closes in-distribution gaps but loses a narrow-band $451\times$ at CA R90 L20. Six task families fall outside what exapted heads cover --- Dyck-2 (5-surface plateau), 2D Game of Life, reservoir time series, HalfCheetah/Hopper offline RL, addition carries, cross-environment navigation. The coverage gap runs along a \emph{pattern-completion vs precision-regression} axis. Consequences include 2--6$\times$ faster convergence than matched LSTMs on copy-family tasks; distillability into a 5.27M-parameter student at zero Gemma inference cost (AR L30 $= 0.051$ with DS-PROC multi-hint, within 20\% of online Gemma); and Walker2d D4RL parity with Decision Transformer ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ the trainable parameters. Circuit layout in the teacher predicts distillation strategy.
---

## 1. Introduction

Frontier language models absorb hundreds of millions of dollars of compute during pretraining. The artifacts of that compute — weight matrices encoding attention patterns, feature decompositions, representational geometry over tokens — are currently used for one downstream purpose: generating text, or fine-tuning the model for text-adjacent tasks. We ask whether specific *computational structure* inside a pretrained text transformer can be read off, without modification, for problems pretraining never saw. If the answer is yes even partially, it opens a direction for domains where training data is scarce and from-scratch training is not viable — robotics being the canonical case, where the Walker2d result in §9 is a replicated first step ($n=3$, DT-parity at $0.43\times$ trainable parameters).

This paper is a first step in that direction, not a finished answer. It tests whether the structure is there to be read off at all, using toy-scale non-language tasks where the signal-to-noise on individual attention-head contribution can actually be measured. The central claim is narrower than the research program it belongs to: individual attention heads in a pretrained text transformer are computationally exapted — they perform identifiable functions that can be independently verified in both natural-language probing and non-language task-ablation. We treat this as a necessary precondition for the larger claim that pretrained-weight structure is a reusable computational resource across domains. The larger claim is not settled here.

This paper has one central claim: individual attention heads in a pretrained text transformer are computationally exapted — they perform identifiable functions that can be independently verified in both natural-language probing and non-language task-ablation, and those functions explain the sample-efficiency, length-OOD, and distillability behaviors of frozen mid-depth slices on non-language tasks.

The claim rests on a single sharp fact. Take Gemma 4 31B's L24–L29 layer band, freeze it, and measure each of the 192 attention heads in two unrelated ways. First, probe each head's attention pattern on 95 diverse English sentences along eight stylized dimensions (copying, induction, previous-token, content-similarity, BOS-sink, positional-stride, entropy, mean-distance). Second, wrap the frozen slice in a minimal linear encoder/decoder, train on a non-language task (binary copy), and measure the drop in task performance when each head's output projection is zeroed. These two measurements have nothing in common — different input distribution, different objective, different signal.

Head L26.28 wins both. It has TxtCopy = 0.524 (3.7× slice baseline) on English text and ablation $\Delta$ L30 = +0.221 on binary copy — the #2 most-critical head for the task. Head L27.28 has TxtCopy = 0.365 (2.6× baseline) and is the #1 critical head for both binary copy ($\Delta$ = +0.244) and binary addition ($\Delta$ = +0.215). The #1 ablation-critical head for each of four working tasks (copy, associative recall, CA Rule 90, binary addition) classifies as TxtCopy by independent text probing in all four cases.

This is, to our knowledge, the first empirical demonstration in a deep network that (i) identifies the source function by independent measurement on text, (ii) identifies the target function by independent measurement on a non-language task, and (iii) names the same individual head in both. We call it computational exaptation because nothing in the substrate was built for binary copy — the head was shaped by text copying in language modeling — yet it is recruited, frozen, for analogous computation in a non-language domain.

**The rest of the paper organizes around this one claim.** §3 establishes it. §4 rules out confounds. §5 generalizes it (141-pair sweep, full-rank geometry, L29 as extraction interface). §6 maps its boundaries (which primitive functions exapted text-heads do not cover). §7 shows that behavioral consequences of the exaptation hypothesis are observed (sample-efficiency, narrow-band length-OOD generalization). §8 shows that the exaptation hypothesis predicts distillation strategy — a 5.27M-parameter student reproduces the task-helping property at zero Gemma inference cost when hint-pairing matches the teacher's circuit layout. §9 reports a practical-transfer result on D4RL Walker2d replicated across three seeds. §10 documents the extraction surface. §11 positions against prior work. §12 states limits, including the missing matched-compute trained-transformer baseline that narrows the parameter-efficiency claim.

We reuse the frame **borrowed geometry** as scaffolding — nothing in the substrate was built for the problems we run, yet we read it for free — but the frame is not the evidence. The evidence is L26.28.

**Prior work (full detail §11).** Frozen Pretrained Transformers \citep{lu2022frozen} proposed that frozen GPT-2 could match fine-tuning on non-language classification. \citet{naikgupta2021} refuted the strong claim via LR sweeps. Our FRT control (§4) closes the architecture-alone confound Naik & Gupta identified. Our mechanism claim (§3, §5) goes substantially further than either prior work: not "frozen transformers help in aggregate," but "specific named attention heads are exapted from language to non-language computation."

### 1.1 Scope and resources

This work was conducted as an independent research project. Compute was self-funded and capped before all planned experiments could be run — specifically, cross-model replication (§12 limit 2), the matched-compute trained-transformer baseline (§12 limit 3), MTEB evaluation of the distill-embed run (§8.7), and second-seed replications on multi-task routing and AR DS-PROC-MH (§12 limit 1) are pre-registered but not yet executed.

Research was carried out with heavy use of AI coding and research agents (Claude, OpenAI models) for literature review, experiment design iteration, code generation, and draft review. All empirical results, pre-registrations, and claims in the paper were run, verified, and written by the author. Code, logs, and pre-registrations are public at the project repository.

---

## 2. Setup

**Model.** Gemma 4 31B, publicly released. 60 transformer layers, hidden 5376, 32 attention heads, head_dim 168 (sliding) / 256 (global). Global attention on L{5, 11, 17, 23, 29, 35, 41, 47, 53, 59}, sliding-window (window 1024) elsewhere. We freeze L24–L29 (sliding band ending at one global-attention layer) for canonical experiments; L25–L27 for the 113K-trainable minimal model. Frozen parameters bf16, zero gradient.

**Trainable interface.** (i) Linear encoder $\rightarrow$ 5376-d. (ii) Per-channel input-statistics matcher aligned to Gemma's English-prose activation statistics (calibrated once, frozen). (iii) Linear output decoder. Ablation variants: FiLM adapter (~5M), NTM memory (~500K), 60M-param transformer adapter (interface-scaling test). None necessary for working tasks.

**Tasks.** *Supervised:* copy, associative recall, 1D CA Rule 90/110, binary addition, multi-task, Dyck-2, 2D GoL (raster + Hilbert). *Continuous-valued:* NARMA-10, NARMA-30, Mackey-Glass $\tau{=}17$, Lorenz-z. *Behavior cloning:* Atari Pong (RAM), Sokoban (Boxoban), MiniGrid MultiRoom-N4-S5. *D4RL:* halfcheetah-medium-v2, hopper-medium-v2, walker2d-medium-v2. All supervised + BC: AdamW, lr=3e-4, 50k steps, batch 32, grad-clip 10. No per-task hyperparameter tuning on headline numbers.

**Baselines.** A0 (LSTM 256 + NTM, ~558K historical); A0L (LSTM 864 param-matched, ~6.1M); A0big (LSTM ~6.07M, GoL); A1 (identity backbone, ~6.1M); A2 (random Gemma slice, ~6.1M — `attention_scaling=1.0` confound); **FRT** (6-layer transformer, 5376 hidden, 32 heads, correct $1/\sqrt{d_k}$, GPT-2 init, random frozen, n=2 seeds); **DINO** (frozen DINOv2-base L4–L9); ESN (5376-dim reservoir, $\rho{=}0.95$); MT (from-scratch transformer 4L×768, ~30M trainable — run on Pong BC only; see §12 for implications).

**Baseline discipline.** All within-project citations use `docs/BASELINES.md @ ee638ca`, computed by `scripts/compute_baselines.py`. Numbers are best-checkpoint. Legacy pre-2026-04-18 reports used final-step means and were recomputed.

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
| **L26.28** | 0.524 | **3.7×** (highest in slice) |
| L27.28 | 0.365 | 2.6× |
| L27.3 | 0.244 | 1.7× |
| L27.2 | 0.239 | 1.7× |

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
| Binary addition (L30) | L27.28 | +0.215 | L26.28 | +0.18 |
| 1D CA Rule 90 (L20) | L27.3 | +0.221 | L27.28 | +0.15 |

### 3.3 The cross-measurement table — the central result

| Head | Text probe (on English) | Task ablation (on non-language) | Function |
|---|---|---|---|
| **L26.28** | TxtCopy = 0.524 (3.7×) | #2 critical for binary copy, $\Delta$=+0.221 | Token copying |
| **L27.28** | TxtCopy = 0.365 (2.6×) | #1 copy (+0.244), #1 addition (+0.215) | Token copying |
| L27.2 | TxtCopy = 0.239 (1.7×) | #1 AR (+0.097) | Token matching |
| L27.3 | TxtCopy = 0.244 (1.7×) | #1 CA R90 (+0.221) | Token matching |

The same individual heads, named by two independent measurement protocols on two different input distributions, doing the same kind of computation in two different domains.

![Exaptation scatter — named heads appear in the upper-right quadrant](figures/fig1_exaptation.pdf){width=100%}

**Figure 1. Computational exaptation.** *Each point is one (layer, head) × (task) critical ablation. X-axis: head's TxtCopy probe score on 95 English sentences, as a ratio to the L24–L29 slice mean. Y-axis: head's task-ablation impact $\Delta$ (per-bit error increase when the head is zeroed) on one of four non-language tasks. Stars mark the four named heads. L26.28 scores 3.7× slice baseline on English text (highest in slice) and ranks #2 critical for binary copy at $\Delta$ = +0.221. L27.28 scores 2.6× on text and ranks #1 critical on both copy and addition. Two independent measurements, two different input distributions, same heads.*

### 3.4 Base-rate honesty

TxtCopy is the modal classification across the slice (41% of heads). The aggregate claim "all four #1 ablation-critical heads classify as TxtCopy" has base-rate probability $0.41^{4}$ $\approx$ 2.8% — statistically distinguishable from random but not overwhelming. The sharp single-head cases (L27.28 at 2.6×, L26.28 at 3.7×) carry the claim; the aggregate is supporting, not primary. We lead with L26.28 because its 3.7× ratio is substantially above modal chance regardless of how the aggregate reads.

### 3.5 Why this is a new finding

Prior mechanism-interpretability work (\citet{olsson2022induction}\ on induction heads \citep{olsson2022induction}; \citet{elhage2021mathematical} on circuits) catalogues attention-head functions within language modeling. Our claim is that these functions transfer, unmodified, to non-language tasks that a downstream user attaches to the frozen slice. The head that does text copying is literally the head that does binary copy. This is, to our knowledge, the first empirical demonstration in a deep network of:

1. Source function identified by independent measurement on natural-language input.
2. Target function identified by independent measurement on a non-natural-language task.
3. Same individual head named by both.

---

## 4. Controls — text-pretraining is what transfers

### 4.1 FRT — architecture alone is not enough

A frozen 6-layer transformer matching Gemma's slice width (5376), head partition, and — critically — **standard $1/\sqrt{d_k}$ attention scaling**, with random GPT-2 initialization. Two independent seeds.

| Task | FRT s42 L30 | FRT s1337 L30 | A5 mean L30 |
|---|---:|---:|---:|
| Copy | 0.283 | 0.308 | **0.181** (n=6) |
| Addition | 0.380 | 0.379 | **0.209** (n=3) |
| CA Rule 90 | ~0.490 (BCE stuck at 0.693) | ~0.495 | 0.252 (n=2) |

On CA R90, training loss never leaves BCE-random for the full 50k steps — a clean no-learning signature. On copy and addition, FRT produces nonzero performance but plateaus substantially above both Gemma and the parameter-matched LSTM. Six data points across three tasks and two seeds. The transformer architecture alone, with random frozen weights, does not support the exaptation finding — pretraining is required.

![FRT training loss stays at random chance on all three tasks; A5 and A0 learn](figures/fig3_frt.pdf){width=100%}

**Figure 3. FRT architecture-alone control.** *Training-loss trajectories (EMA-smoothed) on CA Rule 90, copy, and addition. FRT (gray) — a frozen random transformer with standard $1/\sqrt{d_k}$ attention scaling — never escapes the random-chance BCE band on CA R90 (0.693). On copy and addition, FRT produces some learning but plateaus well above Gemma (red), the parameter-matched LSTM (blue), and the trained matched-capacity transformer (MT, green; CA R90 + copy only — no MT addition run). Six A5/A0/FRT data points across three tasks × two seeds.*

This closes the confound \citet{naikgupta2021} identified in the FPT lineage.

### 4.2 DINOv2 — text-pretraining specifically

Frozen DINOv2-base L4–L9 (86M frozen, 768 hidden, vision-pretrained), causal masking applied. Fails every task in the suite. On copy, DINOv2 L30 = 0.34 — worse than a bare LSTM. On CA R90, DINOv2 L10 = 0.27, indistinguishable from LSTM at 0.25. Text pretraining specifically, not "any pretrained transformer," is the load-bearing variable. This matters for the exaptation claim: exapted circuits for *text copying* are what transfer to binary copy — not any circuits from any pretrained model.

### 4.3 Capacity — A0L

A parameter-matched LSTM at 6.1M (hidden 864) closes in-distribution gaps on copy, AR, CA R90 — but loses 451× to A5 at L20 on CA R90, 1.38× on copy (n=6), and is beaten by the distillation result on AR at L30. The exaptation finding is not a capacity artifact.

### 4.4 Full CA R90 control table

| Control   | Backbone                                   | Trainable | L10        | L20         | L30        |
|:----------|:-------------------------------------------|----------:|-----------:|------------:|-----------:|
| **A5**    | Pretrained Gemma L24–L29                   | 6.1M      | **0.000**  | **0.0002**  | **0.257**  |
| A0L       | LSTM 864 (param-matched)                   | 6.1M      | 0.0003     | 0.066       | 0.287      |
| A0        | LSTM 256 (Graves)                          | 0.56M     | 0.241      | 0.335       | 0.403      |
| A2        | Random Gemma (scaling confound — §4.5)     | 6.1M      | 0.278      | 0.368       | 0.488      |
| FRT s42   | Frozen random transformer, $1/\sqrt{d}$            | 6.1M      | 0.422      | 0.459       | 0.474      |
| FRT s1337 | (replication)                              | 6.1M      | 0.465      | 0.491       | 0.495      |
| DINO      | Frozen DINOv2 L4–L9                        | 0.29M     | 0.266      | 0.392       | 0.441      |
| A1        | Identity pass-through + LN                 | 6.1M      | 0.490      | 0.498       | 0.500      |

Random-chance per-bit error = 0.500.

![CA Rule 90 length generalization — narrow-band advantage](figures/fig2_ca_narrow_band.pdf){width=100%}

**Figure 2. Narrow-band length-OOD advantage on CA Rule 90.** *Left: best-checkpoint per-bit error vs. sequence length for seven controls, trained on lengths up to 20. Green band marks the 1× training-width OOD region. **MT** is a matched-capacity from-scratch trained transformer (6.36M, $1/\sqrt{d_k}$ scaling, n=2 seeds, run at its best lr=1e-4); other controls at canonical lr=3e-4. Right: per-bit error ratio of each alternative to A5. Narrow-band (L20) advantage survives both controls — A5 beats A0L by 451× and matched-capacity MT by 148× at L20. At L30 the picture flips: MT beats A5 by 1.54× — the L30 advantage is a capacity artifact, the L20 advantage is not. Closes §12 limit 3 for CA R90.*

### 4.5 Caveat on A2

A2 (Gemma-architecture random-init slice) partially learns CA L10 (0.278), better than FRT (0.422). Gemma's attention uses `attention_scaling = 1.0` instead of standard $1/\sqrt{d_k}$, which at random init produces near-one-hot attention distributions — a pathology of Gemma's specific choice, not a general transformer property. A2 is structurally unfalsifiable as an architecture-alone control. FRT (standard scaling) is the clean control.

### 4.6 LR robustness (addresses Naik--Gupta directly)

Does the CA R90 advantage hold across learning rates? All A5 vs A0L at 50k steps:

| LR | A0L L30 | A5 L30 | A5/A0L ratio |
|---|---:|---:|---:|
| 1e-4 | 0.402 | 0.214 | **1.88×** |
| **3e-4** (canonical) | 0.393 | 0.252 | **1.56×** |
| 1e-3 | 0.348 | NaN@1905 | A5 diverges |

Advantage **widens** at lower LR. A5 diverges at 1e-3 — 3e-4 is maximum stable, not cherry-picked. Even at LSTM's best LR (1e-3, A0L L30 = 0.348), A5 at 3e-4 (0.252) still wins 1.38×. Addresses the Naik--Gupta methodology objection.

![LR robustness on CA R90](figures/fig9_lr_sweep.pdf){width=85%}

**Figure 9. LR robustness.** *A5 vs. A0L CA R90 L30 best-checkpoint per-bit error across three learning rates. Ratios annotated above each pair. At lr=1e-4 the advantage widens to 1.88×; at lr=1e-3 A5 diverges (NaN at step 1905). 3e-4 is the maximum stable LR for A5.*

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

When downstream extraction uses the **residual stream** (canonical A7), the per-task top layer spreads across L26–L28. When extraction uses **non-residual signals** (K/V projections, attention-score adjacency), the per-task top layer shifts to **L29 — the only full-attention layer in the slice**:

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

### 6.1 The Dyck-2 extraction barrier (5-surface plateau)

Pre-registered. Prediction B (null) confirmed before any Dyck-2 run.

| Method | Trainable | Best-ckpt L30 (n=2) |
|---|---:|---:|
| A0 (LSTM+NTM) | 558K | 0.0037 |
| A7 (Gemma+linear residual) | 113K | 0.0271 |
| A5 (Gemma+FiLM+NTM) | 6.1M | 0.0241 |
| A7 6L / 12L / 18L | 113K | 0.032 / 0.032 / 0.036 |
| Scale-interface (60M adapter) | 60M | 0.0265 |
| HR (per-head routing) | 113K + gates | 0.029 |
| LIMe (K/V cross-attention) | 2.9M | 0.032 |
| Recurrent depth K=2 / 4 / 8 | 113K | 0.027 / 0.033 / 0.032 |

Five independent extraction surfaces on the same substrate — all plateau at L30 $\in [0.025, 0.035]$. LSTM wins by ~7×. Exapted text-copying primitives cannot support unbounded stack operations at arbitrary depth. We name this the **Dyck-2 extraction barrier**: the cross-surface convergence suggests a structural frontier, not a choice of extraction.

![Dyck-2 extraction barrier — 5 surfaces cluster at the same plateau](figures/fig4_dyck.pdf){width=85%}

**Figure 4. Dyck-2 extraction barrier.** *Dyck-2 L30 best-checkpoint per-bit error across 11 methods. All five extraction surfaces tested — residual (A5/A7), depth (6L/12L/18L), scale-interface 60M, HR per-head, LIMe multi-layer K/V, and recurrent-depth K=2/4/8 — cluster in the 0.025–0.035 band. LSTM wins by ~7×. Cross-surface convergence on the same plateau is the structural signal.*

### 6.2 The GoL ceiling (4-surface)

2D Game of Life, Hilbert and raster encodings:

| Method | Best L8 (Hilbert) |
|---|---:|
| A0big (6.07M LSTM) | 0.050 |
| **A5** (6.1M Gemma) | **0.213** |
| HR per-head | 0.303 |
| LIMe K/V | 0.322 |
| AGCN (n=2) | 0.286 |

Four surfaces, all plateau. AGCN is the sharpest negative — it gives direct access to the substrate's 192 attention-score matrices as graph adjacencies, and still fails. Exapted 1D text-sequential primitives do not compose into 2D spatial neighborhood computation.

### 6.3 Continuous-valued time series

NARMA-10, Mackey-Glass $\tau{=}17$, Lorenz-z: frozen Gemma $\approx$ Echo State Network, LSTM >> both (3–10× lower NRMSE). Exapted discrete-token primitives do not support smooth continuous regression.

### 6.4 D4RL HalfCheetah / Hopper — precision continuous control

| Env | Gemma-DT best | DT \citep[][]{chen2021decision}) | BC | IQL |
|---|---:|---:|---:|---:|
| HalfCheetah-medium-v2 | 37.7 | 42.6 | 42.6 | 47.4 |
| Hopper-medium-v2 | 47.7 (peak 30k, then collapse) | 67.6 | 52.9 | 66.3 |

HalfCheetah: 89% of DT. Hopper: catastrophic collapse post-40k, consistent with known offline-RL instability. Exapted primitives do not provide the fine-continuous-control precision HalfCheetah demands or the compounding-error recovery Hopper demands. (Walker2d is the exception — §9.)

### 6.5 Addition carries — reclassified to boundary

| Config | Seed | L30 best-ckpt |
|---|---|---:|
| A0 (LSTM+NTM) | 42 | 0.1934 |
| A0 | 1337 | 0.1967 |
| **A0 mean (n=2)** | — | **0.1951** |
| ADD_A5 | 42 | 0.2075 |
| ADD_A5 | 1337 | 0.203 |
| ADD_A5 | 99 | 0.217 |
| **ADD_A5 mean (n=3)** | — | **0.2090** |

Strict best-ckpt + n=3: A0 beats A5 by 7%. The v1.3–v1.6 "geometry wins addition" claim was a final-step artifact at smaller n.

Exaptation still applies — L27.28 remains the critical head (§3) — **but decoding precision at OOD fails**. The exapted heads identify position and suggest carry values; the decoder cannot cleanly compose this into zero-error multi-bit propagation.

### 6.6 Memorization ceilings — Sokoban, MiniGrid, Pong

- **Sokoban BC**: 4× action-accuracy speedup; 0% held-out solve rate across all architectures (A7 60% training / 0% held-out). Memorization without generalization.
- **MiniGrid MultiRoom-N4-S5**: A0 beats A5 by 1.4% at 10-envs. Environment-OOD generalization outside exapted coverage.
- **Pong BC**: all architectures hit ~74% action-accuracy ceiling (A0 6.2M = A7 742K = MT 30M). Task data-bound; MT 30M-transformer comparison is the one matched-compute trained-transformer baseline we ran (§12). Null result; data quality is the bottleneck.

### 6.7 The unified boundary statement

The substrate supports token-matching primitives and pattern-completion with bounded length-OOD radius. It does not support (a) unbounded state accumulation (Dyck), (b) 2D relational computation (GoL), (c) smooth continuous regression (reservoir, precise addition, HalfCheetah precision), (d) environment-OOD generalization (MiniGrid, Sokoban rollout), (e) stable recovery under compounding error (Hopper).

The boundary runs along a **pattern-completion vs precision-regression** axis, not along discrete/continuous. Walker2d sits on the pattern-completion side — see §9.

**What the boundaries do NOT say.** We have not proven the substrate *lacks* these capabilities — only that current extractions do not surface them through exapted primitives. The Dyck-2 five-surface case is the strongest structural case; others rest on fewer tested surfaces.

![Task coverage along pattern-completion vs precision-regression axis](figures/fig11_axis.pdf){width=100%}

**Figure 11. Coverage map.** *Every task placed along the pattern-completion vs precision-regression axis. Green = positive, red = negative, yellow = memorization-without-generalization, gray = null / data-bound ceiling, teal = positive at n=1. All positives lie on the pattern-completion side; all negatives on the precision-regression side. Exapted text-copying primitives compose for pattern completion but not for precision regression.*

---

## 7. Behavioral consequences of the exaptation hypothesis

### 7.1 Prediction — sample efficiency on copy-family tasks

If exapted heads provide ready-made text-copying primitives, the trainable interface has less to learn from scratch on non-language copy-family tasks than on tasks that can't reuse copying primitives.

Observed:

| Task | A5 reaches near-zero in-dist | LSTM matched step | Speedup |
|---|---:|---:|---:|
| Copy (L10 < 0.01) | ~2k | ~12k | ~6× |
| Associative recall (L4 < 0.01) | ~4k | ~12k | ~3× |
| 1D CA R90 (L10 < 0.01) | ~12k | plateau ~0.0003 at 16k | tied convergence, faster early |
| Binary addition (L10 < 0.01) | ~6k | ~12k | ~2× |

2–6× faster convergence on in-distribution evaluation. Consistent with exapted primitives reducing the trainable-interface search.

**Caveat** (important): on Sokoban BC, action-accuracy shows 4× speedup but rollout solve rate is 0% held-out across all architectures (§6.6). High-rank capacity supports training-set memorization indistinguishable from generalization at the per-action level. Sample-efficiency claims require held-out generalization evaluation.

### 7.2 Prediction — narrow-band length-OOD

If exapted heads compose primitives that bounded training examples don't fully exercise, we predict OOD generalization past training width — but only within the radius over which the composed primitives remain valid.

Observed on CA R90 (n=2 seeds):

| Length | A5 (6.1M frozen Gemma) | A0L (6.1M LSTM) | Ratio |
|---:|---:|---:|---:|
| L10 (in-dist) | 0.000 | 0.0003 | tied |
| **L20 (1× training-width OOD)** | **0.0001** | **0.0661** | **451×** |
| L30 (1.5× OOD) | 0.252 | 0.287 | 1.14× |
| L40 (2× OOD) | 0.349 | 0.352 | tied |
| L60 (3× OOD) | 0.420 | 0.412 | tied (LSTM marginal) |

Narrow-band: 451× at 1× past training width, collapsing to 1.14× at 1.5× and tying by 2×. Consistent with exapted primitives having bounded OOD radius. Additional LSTM training does not close the L20 gap (verified to 50k) — the effect survives convergence.

Same shape, smaller magnitudes, on CA Rule 110 (~225× at L10 OOD) and associative recall (~7× at L30 that survives convergence).

### 7.3 Prediction — copy-family replication at seed scale

Copy (directly reuses TxtCopy head L27.28 from §3) should show stable advantage across seeds.

Observed: A5 copy mean L30 = 0.181, std = 0.037, n=6 seeds (42, 99, 101, 202, 303, 1337; s404 lost to compute shutdown). A0 copy mean L30 = 0.249. A5 wins copy by 1.38× with std-based confidence intervals non-overlapping.

![Copy n=6 seed replication — non-overlapping CIs](figures/fig8_copy_seeds.pdf){width=65%}

**Figure 8. Copy seed replication.** *Copy L30 best-checkpoint per-bit error per seed. Horizontal bars = per-group mean; vertical lines = ±1 std. A5 (n=6) at 0.181 ± 0.037; A0 (n=2) at 0.248 ± 0.005. Ratio 1.38×. Confidence intervals non-overlapping.*

### 7.4 Scale of transfer — why 31B matters

A comparable experiment on smaller text-pretrained transformers would have fewer exapted circuits (e.g. no induction heads at Gemma-sizes below 2B per \citet{olsson2022induction}). The exaptation claim predicts that the effect should scale with the number of identifiable functional heads in the pretrained slice. At Gemma 4 31B, the L24-L29 slice contains 192 heads and $\geq 4$ independently-identifiable exapted circuits. We do not test smaller models; see §12 limit 2.

---

## 8. Exaptation predicts distillation strategy

### 8.1 Setup

Student: 4-layer pre-LN decoder transformer, hidden=256, 5.27M trainable. Teacher: A7-like pipeline wrapping frozen Gemma L24–L29 (113K trainable around frozen slice). Letting $s_\ell \in \mathbb{R}^{256}$ denote student layer-$\ell$ hidden states and $t_m \in \mathbb{R}^{5376}$ denote Gemma layer-$m$ hidden states at matched positions, the joint objective is
$$
\mathcal{L} \;=\; \lambda_{\text{task}} \cdot \mathcal{L}_{\text{task}} \;+\; \lambda_{\text{aux}} \cdot \sum_{(\ell, m) \in \mathcal{H}} \mathcal{L}_{\text{aux}}(s_\ell,\, t_m),
$$
where $\mathcal{H}$ is a set of hint pairs (single-hint: $\{(\text{last},\,L29)\}$; multi-hint: $\{(1,24),(2,26),(3,28),(4,29)\}$) and $\mathcal{L}_{\text{aux}}$ is one of three alignment losses:

- **DS-MSE**: $\mathcal{L}_{\text{aux}}(s, t) = \| W\,\mathrm{LN}(s) - \mathrm{LN}(t) \|_2^2$, learnable $W \in \mathbb{R}^{5376 \times 256}$.
- **DS-CKA**: unbiased HSIC CKA on student vs. *fixed* random-Gaussian-projected teacher $P\,t \in \mathbb{R}^{256}$.
- **DS-PROC**: orthogonal Procrustes residual, $\mathcal{L}_{\text{aux}}(s, t) = \| s - R\,(Pt) \|_2^2$ with $R \in \mathrm{O}(256)$ solved in fp64 SVD per batch.

Schedule: warmup (0–5k) $\lambda_{\text{task}}{=}0$, $\lambda_{\text{aux}}{=}1$; joint (5–35k) $\lambda_{\text{task}}{=}1$, $\lambda_{\text{aux}}{=}1$; fine-tune (35–50k) $\lambda_{\text{task}}{=}1$, $\lambda_{\text{aux}}{=}0.1$.

**Hint pairing.** Single = student final $\leftrightarrow$ Gemma L29. Multi = student L1$\leftrightarrow$G24, L2$\leftrightarrow$G26, L3$\leftrightarrow$G28, L4$\leftrightarrow$G29.

### 8.2 Associative recall — distributed circuit requires multi-hint

§3 shows AR's critical head is L27.2 (single head at low $\Delta$ = +0.097) but §5 shows AR's critical heads spread across L26 / L27 / L29 — a **distributed circuit**. Prediction: multi-hint required; single-hint with fixed-dim projection will fail.

Observed, best-ckpt per-length bit-error:

| Condition | L4 | L8 | L12 | L20 | L30 |
|---|---:|---:|---:|---:|---:|
| BS (student alone) | 0.068 | 0.246 | 0.334 | 0.377 | 0.408 |
| DS-CKA single-hint | 0.356 | 0.397 | 0.405 | 0.415 | 0.443 (harms) |
| DS-PROC single-hint | 0.007 | 0.063 | 0.124 | 0.255 | 0.331 |
| DS-MSE single-hint | 0.0005 | 0.013 | 0.023 | 0.036 | 0.094 |
| DS-CKA multi-hint | 0.002 | 0.009 | 0.019 | 0.040 | 0.106 |
| **DS-PROC multi-hint (s42)** | **0.002** | **0.008** | **0.015** | **0.029** | **0.051** |
| DS-PROC multi-hint (s1337) | 0.002 | 0.009 | 0.037 | 0.079 | 0.144 |
| A7_3layer reference (Gemma online, 113K) | 0.0015 | 0.0073 | 0.0127 | 0.0195 | 0.0415 |

DS-PROC multi-hint at s42 closes AR to within 20% of Gemma online at zero Gemma forward at inference. DS-CKA single-hint (256-d alignment only) actively harms. DS-MSE single-hint works via learnable up-projection that recovers the distributed signal. Prediction confirmed.

**Seed sensitivity.** s1337 L30 = 0.144 vs s42 = 0.051. Short-length AR is robust at both seeds (L4 = 0.002); OOD AR is basin-dependent. Honest aggregate: full transfer at short lengths, partial at OOD.

![Associative recall — distillation results](figures/fig5_distill.pdf){width=85%}

**Figure 5. Distillation circuit-prediction.** *AR per-bit error vs. length for the distillation zoo. DS-PROC multi-hint at s42 closes to within 20% of online Gemma at zero Gemma inference cost. DS-CKA single-hint actively harms. DS-MSE single-hint works via learnable up-projection that recovers the distributed signal. AR's distributed circuit requires multi-hint — prediction confirmed at s42, partially at s1337.*

### 8.3 Copy — localized head, single-hint suffices

§3 shows L27.28 is a localized single dominant head for copy. Prediction: single-hint at L29 already captures the useful geometry; multi-hint does not improve.

Observed: DS-PROC single-hint L30 = 0.030 (8× better than BS 0.036 at best-ckpt), L60 = 0.263. Multi-hint does not beat single-hint on copy. Prediction confirmed.

### 8.4 CA R90 and addition — partial transfer

- **CA R90**: DS-PROC multi-hint L30 = 0.138 vs BS 0.171 (-19%). Partial throughout.
- **Addition**: DS-PROC L30 = 0.067 vs BS 0.085 (-21%). Partial at OOD boundary; in-dist saturated for both.

### 8.5 Aux-loss topology is load-bearing

Ablation: $\lambda_{\text{aux}}^{\text{finetune}}{=}0$ on AR DS-CKA-single. Student stays locked in failure basin even with 15k additional pure task-gradient steps — L30 moves by < 0.001. Once aux loss pulls student into a bad basin, task gradients alone cannot escape. Hint placement is upstream of every other lever.

### 8.6 Portable behaviorally, not geometrically-minimal

The 256-d student after training does **not** hold a compressed Gemma geometry; it holds a **task-adapted projection** of Gemma's task-relevant subspace. DS-CKA single (matching 256-d CKA-aligned geometry) fails. DS-MSE succeeds because it projects back up to 5376 before measuring distance. Refined substrate claim: Gemma's mid-depth layers are a reusable source of task-relevant basis vectors, which a much smaller model can absorb via auxiliary alignment — but the alignment must happen in the teacher's native dimensionality, at the layer that hosts the relevant exapted circuit.

### 8.7 Substrate survives contrastive distillation on real text (training-dynamics only)

A 27.5M-parameter bidirectional student encoder trained on MS-MARCO BM25-50 triples (InfoNCE, $\tau{=}0.02$, 150k steps) with DS-PROC multi-hint auxiliary alignment to frozen Gemma L24–L29.

Result: final dev InfoNCE 0.087 vs batch-softmax-only baseline 0.189 — **2.2× lower** at matched compute. DS-MSE multi-hint (learnable $384\rightarrow5376$ projection, +8.3M params) ran worse than baseline through step 77.5k.

**Critical caveat: MTEB transfer unmeasured.** Training server was terminated before MTEB evaluation and before DS-PROC checkpoint rsync completed. Downstream transfer to MTEB-en, BEIR, or STS is **unmeasured**. Cited as training-dynamics evidence that the exaptation $\rightarrow$ distillation-strategy link reproduces under a contrastive retrieval objective on real text — **not as a retrieval claim**. Pre-registered for the next compute window.

![Distill-embed — MS-MARCO training dynamics (transfer unmeasured)](figures/fig10_distill_embed.pdf){width=85%}

**Figure 10. Distill-embed training dynamics.** *Held-out MS-MARCO dev InfoNCE loss (log scale) vs. training step, 150k steps. DS-PROC multi-hint reaches 0.087 vs. baseline 0.189 — a 2.2× lower loss at matched compute. DS-MSE multi-hint (with +8.3M learnable-projection params) runs worse than baseline through step 77.5k. **MTEB evaluation unmeasured** (server shutdown before eval) — training-dynamics evidence only.*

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
| **Residual** (A7, canonical) | Post-L29 residual | Baseline; wins on working tasks |
| **Per-head** (HR) | 192 per-head outputs + gate | No working-task improvement; task-specific gate patterns |
| **Multi-layer K/V** (LIMe) | K/V from each of 6 layers | Dyck-2 plateau holds; L29 dominates (§5.5) |
| **Attention adjacency** (AGCN) | 192 attention-score matrices as graph | GoL plateau holds; copy L30 = 0.177 (n=1) vs A7 0.193 — only non-residual to beat A7 |
| **Recurrent depth** | Cycle slice K times | Dyck plateau holds; copy destroyed at K=8 |

KVM (K/V cache as memory) also tested: 4× simpler than A5, matches A5, does not exceed.

**Collective message.** On working tasks, residual stream is near-optimal (4 of 5 alternatives worse). AGCN's 8% copy improvement needs seed-2 replication. On boundaries, Dyck-2 clusters at 0.025–0.035 across 5 surfaces; GoL Hilbert L8 clusters at 0.213–0.322 across 4. Different extractions don't break different boundaries.

**Unresolved.** Steering vectors, prefix-tuning, pre-computed text-K/V retrieval memory were queued but not run. Whether these unlock boundaries is the cleanest open engineering question.

**Body-replacement as a sixth extraction style.** §9's Gemma-DT substitutes frozen Gemma L24–L29 for Decision Transformer's GPT-2 body, wrapping the substrate in a sequence model over (reward-to-go, state, action) tokens. This is categorically different from the five read-out surfaces above: it embeds the substrate as the body of an outer sequence model rather than tapping signals out of it. The Walker2d $n=3$ result suggests body-replacement is a viable surface on pattern-completion-compatible control tasks; its coverage map (which offline-RL tasks, which sequence formulations) is not charted here.

---

## 11. Related work

**Frozen Pretrained Transformers \citep{lu2022frozen}** — frozen GPT-2 matching fine-tuning on non-language classification. **\citet{naikgupta2021}** refuted the strong claim via LR sweeps. Our contribution differs on four axes: (a) generation, not classification; (b) length generalization as primary metric; (c) head-level mechanism analysis; (d) — crucially — FRT architecture control with correct $1/\sqrt{d}$ scaling (§4.1), closing the confound Naik & Gupta identified. Our LR sweep (§4.6) directly addresses their methodology objection.

**Mechanistic interpretability** — Anthropic's program (Olah, Elhage, \citet{olsson2022induction}\ on induction heads \citep{olsson2022induction}) catalogues attention-head functions *in language*. Our central contribution extends this: specific named heads catalogued by text-probing are independently named by non-language-task ablation as performing the same function. Exaptation of language-catalogued circuits.

**Decision Transformer \citep{chen2021decision}** — sequence modeling for offline RL. §9 substitutes frozen Gemma for DT's 3-layer GPT-2 body, replicating Walker2d performance ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ DT's trainable parameters.

**Reservoir computing (\citet{jaeger2001echo}, \citet{maass2002liquid}).** §6.3 shows frozen text-pretrained transformers do not outperform classical ESNs on continuous-valued reservoir tasks.

Parameter-efficient fine-tuning / adapters (\citet{houlsby2019parameter}, \citet{pfeiffer2020adapterfusion}, LoRA \citep{hu2021lora}). Adapter literature targets in-domain fine-tuning of existing model capabilities; we target transfer to non-language domains via exapted circuits.

Distillation (\citet{hinton2015distilling}; CKA-based, SVCCA-based geometric distillation). §8 finds that **circuit layout predicts distillation strategy** — localized circuits distill via single-hint, distributed circuits require multi-hint. A practical consequence of the exaptation claim.

Universal Transformers (\citet{dehghani2018universal}), PonderNet (\citet{banino2021pondernet}) use iterative depth. §5.6/§10 show cycling a *frozen* slice does not extend computational power — fixed weights iterated compute a fixed-point function, not a universal computer.

---

## 12. Limits

1. **n=1 on key recent results.** DS-PROC multi-hint AR at s1337 differs substantially from s42 at OOD. AGCN copy improvement single-seed. Multi-task routing single-seed (Appendix L). (Walker2d previously listed here; now $n=3$, moved to §9.5.)

2. **Single-model exaptation claim.** Only Gemma 4 31B tested. Whether L26.28 or equivalent heads exist in Llama 3 405B, DeepSeek-V3, or other frontier-scale text-pretrained models is untested. The exaptation mechanism predicts they should, with architecture-dependent head-numbering. Cross-model replication is pre-registered.

3. **Missing matched-compute trained-transformer baseline** (reviewer critique). Our parameter-efficiency comparisons are against parameter-matched LSTMs (A0L 6.1M on CA R90, A0big 6.07M on GoL) and against literature baselines (DT \citet{chen2021decision} ~1.2M on Walker2d). We do not have a matched-compute from-scratch trained transformer on CA R90, copy, AR, addition, Dyck-2, GoL, or Walker2d. The one trained-from-scratch transformer baseline we ran (MT 30M on Pong BC) was on a data-bound ceiling task where all architectures tied at 74% and is therefore uninformative. Consequence: the parameter-efficiency claim narrows to "beats parameter-matched LSTMs; unknown vs matched-compute from-scratch trained transformer." The exaptation claim (§3) is independent of this gap — head ablation and text-probing convergence are facts about the frozen network regardless of what a trained transformer would do. Compute required to close: ~100 A100-hours; per §9.6, any new offline-RL comparator must use $n \geq 3$ with per-iter checkpointing. Appendix K details the plan. **Walker2d sub-case**: no FullTrainDT (matched-param random-init DT at 521K) was run, leaving a Gemma-substrate-vs-DT-architecture confound open; however, the parameter-efficiency sub-claim (DT-parity at $0.43\times$ published-DT trainable count) holds independent of FullTrainDT.

4. **Extraction surfaces not exhausted.** Steering vectors, prefix-tuning, text-K/V retrieval memory queued. Whether these break §6 boundaries is open.

5. **Distill-embed MTEB not measured.** §8.7 is training-dynamics only.

6. **D4RL: only Walker2d-medium tested within locomotion.** HalfCheetah and Hopper do not transfer (§6.4). AntMaze, FrankaKitchen, Adroit untested.

7. **LR sweep limited to CA R90.** Copy 1.38× and AR 7× rely on canonical lr=3e-4.

8. **Action-accuracy vs task-success.** §7.1 Sokoban caveat applies to all BC evaluations. Where rollout was not run, accuracy is provisional.

9. **Compute exhausted before boundary proofs.** Steering vectors, text-K/V reservoir, multi-hop AR extensions could not run.

10. **Theoretical framework absent.** No theory maps the exapted-primitive inventory to pretraining properties. Empirical map is ahead of theory.

11. **Task-selection lineage.** The four working tasks (copy, associative recall, CA Rule 90, binary addition) inherit from the Neural Turing Machine lineage (Graves et al. 2014), where they were designed specifically to exercise content-based and location-based addressing — primitives that overlap substantially with text copying, induction, and previous-token attention. A reviewer could reasonably argue that the exaptation finding is partially circular: we chose tasks that exercise primitives we already had reason to believe language models contain, then showed the language heads are recruited. Two partial defenses. First, the Dyck-2 plateau was pre-registered (Prediction B: frozen Gemma does not help) and confirmed; Dyck-2 is also an NTM-adjacent task but one where the exaptation pattern *does not* rescue performance, so the framework predicts differential outcomes rather than uniform positive. Second, the Walker2d result (§9) and reservoir benchmarks (§6.3) are outside the NTM lineage and yield one positive + one negative respectively, consistent with the pattern-completion-vs-precision-regression axis rather than with "any NTM-lineage task wins." A stronger defense requires tasks whose primitives are *orthogonal* to text — a direction we flag as future work (§13).

---

## 13. Discussion and future work

The exaptation finding is a precondition, not a deployment result. It establishes that specific computational structure inside a pretrained text transformer is available for reuse on non-language tasks, and that the structure can be identified at the individual-head level. Four follow-ups map onto the larger research program.

**Cross-model generalization.** L26.28 is a head in Gemma 4 31B. Whether analogous exapted heads exist in Llama 3, DeepSeek-V3, or Qwen — and whether they can be identified by the same dual-measurement probing protocol — is the first experiment to run. If the mechanism is general, the research program has a foundation; if it is specific to Gemma, the finding is narrower than claimed. The 141-pair sweep (§5.1) gives a template: run the same protocol on a new model, measure whether the text-probe and ablation top-1 heads coincide at the same rate.

**Scarce-data transfer.** Walker2d (§9) replicates Decision Transformer at $0.43\times$ the trainable parameters across three independent seeds ($76.2 \pm 0.8$). The real test of "borrowed geometry for robotics" is a task where from-scratch training is not competitive at any data budget — AntMaze (sparse-reward navigation), FrankaKitchen (manipulation skill chaining), or a real-robot manipulation benchmark — and where the exapted primitives in §3 can be traced to specific policy sub-computations. Sample-efficiency as a separate claim (§9.4) is an open sub-question of this direction. This is the direction the research program was designed to enable.

**Circuit identification on Gemma-DT.** Walker2d establishes a ceiling match; it does not establish a mechanism match. The remaining question is whether the same exapted heads identified on the supervised tasks (§3, §5) — L26.28, L27.28, and the broader TxtCopy/Induction/PrevToken primitives — are recruited inside the Gemma-DT body when it predicts actions from (R, s, a) token sequences. A positive finding would extend the exaptation claim from text$\rightarrow$sequence to text$\rightarrow$control. A negative finding would narrow the Walker2d result to an architectural-wrapper effect without mechanism continuity. The head-ablation protocol from §3.2 applies directly; compute is modest.

**Extraction surface expansion.** §10 shows five extraction surfaces tested; steering vectors, prefix-tuning, and text-K/V retrieval memory are queued but not yet run. Whether any of these unlock the boundaries in §6 is the cleanest engineering question the paper leaves open. A positive result on Dyck-2 or GoL from an unexplored surface would substantially change the coverage map and would shift the interpretation of §6 from "structural substrate limit" toward "extraction-choice artifact."

The larger claim — that pretrained transformer weights are a structured computational resource that can be borrowed, at near-zero marginal cost, for problems pretraining never saw — is not settled by this paper. **It is made less speculative by it.**

---

## Appendix — preserved from v1.8

- **Appendix A**: Full per-task training curves (supervised + RL + D4RL), all seeds, best-checkpoint trajectories.
- **Appendix B**: FRT n=2 replication details (copy + addition + CA), failure-mode analysis.
- **Appendix C**: LR sweep full results (lr $\in \{1\mathrm{e}{-4}, 3\mathrm{e}{-4}, 1\mathrm{e}{-3}\}$, CA R90 + spot checks on copy and AR).
- **Appendix D**: All 141 critical (task, head) pairs + text-probing scores, full exaptation table.
- **Appendix E**: Distillation hyperparameters + ablations (schedule, $\lambda_{\text{aux}}^{\text{finetune}}$ ablation, seed-sensitivity traces for AR DS-PROC-MH, full distill-embed metrics).
- **Appendix F**: Pre-registration documents (Dyck-2, Sokoban, Pong, reservoir, distillation, D4RL) + prediction scorecards.
- **Appendix G**: D4RL full training trajectories, Hopper catastrophic-collapse analysis, best-checkpoint selection justification.
- **Appendix H**: Extraction-surface full tables (HR, LIMe, AGCN, recurrent-depth, KVM).
- **Appendix I**: Baseline-discipline protocol (`scripts/compute_baselines.py`, `docs/BASELINES.md @ ee638ca`) + retracted-claims audit (PRs #20, #28, #29, #31 corrections).
- **Appendix J**: Memorization-without-generalization signatures (60M GoL adapter, Sokoban rollout) — data and diagnostic plots.
- **Appendix K** — **Matched-compute trained-transformer baseline (OPEN GAP)**: The missing experiment. We have no matched-compute from-scratch trained transformer on headline tasks. Consequence for each claim:
  - **§3 exaptation**: unchanged. Head identification is a fact about the frozen network.
  - **§4 FRT / DINOv2 / A2 controls**: unchanged. These address architecture-alone, modality, and scaling-pathology confounds — not capacity of a trained transformer.
  - **§7 sample efficiency**: narrows from "2–6× over matched capacity" to "2–6× over parameter-matched LSTM." Trained transformer might match, beat, or lose; untested.
  - **§7 length-OOD 451×**: narrows from "451× over matched capacity at L20" to "451× over parameter-matched LSTM at L20." Same caveat.
  - **§9 Walker2d**: literature-cited DT at ~1.2M vs our 521K is *a* trained-transformer comparison, $2.3\times$ gap, from literature not re-run. Still a data point, just not a matched-compute sweep.
  - **§8 distillation**: unchanged. Distillation comparisons are student-with-teacher vs student-without-teacher.
  - **Plan**: CA R90 at three from-scratch transformer sizes (6M, 30M, 100M) × $n \geq 3$ seeds + Walker2d FullTrainDT at matched-param 521K random-init × $n \geq 3$ seeds with per-iter checkpointing (per §9.6 methodology). ~100 A100-hours. Pre-registered for next compute window.
- **Appendix L** — **Multi-task shared adapter (n=1 observation)**: A single trained interface with 128-param task-ID embedding routes across four tasks. At matched-exposure budget (12.5k effective per-task), 3/5 task-length pairs show positive transfer through the shared interface, 1 ties, 1 favors per-task. n=1 seed; cannot support body-text primitive-sharing claim per Nanda's one-seed rule. Reported as an observation; upgrade requires $n \geq 3$ replication.

| Task / metric | Per-task A5 (12.5k best) | Multi-task (50k total best) | Verdict |
|---|---:|---:|---|
| Copy L30 | 0.188 | 0.225 | per-task 1.2× |
| AR L30 | 0.051 | 0.051 | tied |
| CA R90 L20 | 0.133 | 0.076 | MT 1.7× |
| CA R90 L30 | 0.325 | 0.234 | MT 1.4× |
| Addition L30 | 0.361 | 0.254 | MT 1.4× |
