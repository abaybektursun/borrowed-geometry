---
title: "Borrowed Geometry: Computational Reuse of Frozen Text-Pretrained Transformer Weights Across Modalities"
author:
  - name: Abay Bektursun
    affiliation: Independent research
date: April 2026
abstract: |
  Frozen Gemma 4 31B weights pretrained exclusively on text tokens, unmodified, transfer across modality boundaries through a thin trainable interface. (1) OGBench scene-play-singletask-task1-v0 \citep{park2025ogbench}: $+4.33$pt over published GCIQL at $n{=}3$ with std 0.74 --- a published-SOTA win on a robotic manipulation task the substrate has never seen. (2) D4RL Walker2d-medium-v2: Decision-Transformer parity ($76.2 \pm 0.8$, $n{=}3$) at $0.43\times$ DT's trainable count, with the frozen substrate compressing to a 5L slice ($+1.66$pt over the 6L baseline at $n{=}3$). (3) Associative recall as the cleanest pretraining-load-bearing case: the frozen slice + a 113K-parameter linear interface reaches L30 best-checkpoint per-bit error 0.0505 ($n{=}2$); a 6.36M-parameter from-scratch trained transformer at matched capacity ($1/\sqrt{d_k}$ scaling, two seeds, LR sweep) cannot solve the task at all under the protocol (best L30 $=$ 0.4395), an $8.7\times$ advantage. Architecture-alone falsifications: a frozen random transformer with correct $1/\sqrt{d_k}$ scaling stays at random-chance loss for 50k steps; a random-init Gemma slice fails OGBench cube-double-play-task1 entirely (0.89\% across $n{=}3$ where pretrained reaches 60\%). A dual-measurement protocol --- text-activation probing on 95 English sentences plus task-ablation on a non-language target --- names individual heads independently identifiable on both protocols: head L26.28 scores $3.7\times$ the slice mean for English token-copying and is the \#2 most-critical head for binary copy ablation ($\Delta$ L30 $= +0.221$); three further heads (L27.28, L27.2, L27.3) classify by the same protocol. The mechanism is single-model and the cross-modality results are single-task within their respective benchmarks; cross-model replication is structurally constrained because Gemma 4 31B is the only model on the small-scale Pareto frontier as of April 2026.
---

## 1. Introduction

Pretraining a frontier text language model now costs hundreds of millions of dollars. The artifact is a set of weight matrices encoding attention patterns, feature decompositions, representational structure over tokens --- and an industry that uses those weights for one downstream purpose: generating text, or fine-tuning the model for text-adjacent tasks. We ask whether the weights, frozen and unmodified, are a *general computational substrate* that can be borrowed across modality boundaries the substrate has never seen during pretraining. All transfer experiments use frozen Gemma 4 31B \citep{gemmateam2026gemma4} weights pretrained exclusively on text tokens (web text, code, math, multilingual, chat); robotic state-action sequences, joint kinematics, manipulation rewards, 2D bit-grid patterns, and continuous-control feedback do not appear in pretraining at any point.

**Why expect borrowed geometry to work at all?** The hypothesis is older than transformers. \citet{lin2017why} (Lin, Tegmark, and Rolnick, *Why Does Deep and Cheap Learning Work So Well?*) argue that deep networks approximate natural-world functions cheaply because the laws of physics are low-order, symmetric, and hierarchical, and those three properties are exactly what deep hierarchical feature extraction is structured to exploit. If physics-level compositionality explains why deep learning works at all, then the computational primitives that pretraining discovers should inherit that compositional structure and be reusable wherever it applies. We borrow \emph{exaptation} from evolutionary biology \citep{gouldvrba1982} as the label: structures selected for one function repurposed for another without redesign --- feathers exapted from thermoregulation to flight; pretrained attention heads exapted from text-copying to whatever else token-copying solves. Our experimental setup --- frozen substrate plus thin trainable interface --- is structurally a pretrained generalization of \emph{reservoir computing} \citep{jaeger2001echo, maass2002liquid}: computation rides on a fixed high-dimensional substrate, only a small readout is learned. The choice to probe mid-depth layers, and the finding that L24--L29 carries transferable primitives while deeper layers do not, is consistent with the \emph{renormalization-group / deep-learning} correspondence \citep{mehtaschwab2014}. The most recent framing is the Platonic Representation Hypothesis \citep{huh2024platonic}: representations align across architectures and modalities under multitask scaling, capacity, and simplicity bias, converging to a parsimonious model of the data-generating distribution; transferability is a property of that converged geometry. The current paper is an empirical test of these intersecting predictions.

**The supervised proxies are extensions of the Neural Turing Machine.** The toy-experiment origin of this work was substituting a frozen Gemma slice for the LSTM controller in NTM \citep{graves2014ntm}: the original NTM tasks (binary copy, associative recall) became the first supervised stress-tests of borrowed geometry; 1D CA Rule 90 and binary addition extended the same shape (sequence-in, sequence-out, well-defined per-bit error). The dual-measurement protocol of §4 names heads on those four tasks because per-bit-error metrics support clean single-token-effect ablations; the boundary tasks (Dyck-2, GoL, reservoir continuous-time series, addition-OOD, BC ceilings) are the same input shape and fail in characterizable ways (§5).

**A concrete sharp fact anchors what borrowing means here.** Take Gemma 4 31B's L24--L29 layer band. Score each of the 192 attention heads on how strongly it copies tokens of matching lemma in 95 English sentences (one number per head). Separately, wrap the same frozen slice in a 113K-parameter linear interface, train it to copy bit strings, and zero each head's output projection one at a time (one number per head). The two measurements share nothing: different input distribution, different objective, different signal. **Head L26.28 wins both.** It scores $3.7\times$ the slice mean for English token-copying (4th of 192) and ranks \#2 most-critical for binary copy ablation ($\Delta$ L30 $= +0.221$). Three further heads (L27.28, L27.2, L27.3) classify by the same dual measurement. The same individual atoms of weight space, named by two unrelated procedures, doing the same kind of computation in two different domains. Computational exaptation in a deep network: a head shaped by text-copying in language modeling, recruited frozen for analogous computation in a non-language domain.

The exaptation pattern is single-model, on supervised proxies. The paper's larger empirical question is whether the borrowed substrate transfers to non-text input modalities the substrate has demonstrably never processed. We report three results, all on the same frozen Gemma 4 31B weights. **OGBench scene-play-singletask-task1-v0** \citep{park2025ogbench}: $+4.33$pt over published GCIQL at $n{=}3$ with std 0.74; all three seeds independently above 96\% --- a published-SOTA win on a robotic manipulation task the substrate has never seen (§3.1). **OGBench cube-double-play-singletask-task1**: a random-init Gemma slice fails entirely at 0.89\% across $n{=}3$ where pretrained reaches 60\% --- $+59$pt of pretrained-vs-architecture isolation, the cleanest substrate-isolation measurement in the paper (§3.2). **D4RL Walker2d-medium-v2**: Decision-Transformer parity ($76.2 \pm 0.8$, $n{=}3$) at $0.43\times$ DT's trainable count, with the substrate compressing to a 5L slice at $1.2\times$ reduction ($+1.66$pt at $n{=}3$ over the 6L baseline; §3.3). And associatively, on the supervised side: a 113K-parameter linear interface around the frozen slice solves AR at L30 = 0.0505 ($n{=}2$) where a matched-capacity 6.36M from-scratch trained transformer cannot solve the task at all under the protocol (best L30 = 0.4395) --- an $8.7\times$ frozen-Gemma advantage; pretraining is load-bearing, not capacity, not architecture (§4.1).

**Architecture-alone falsifications.** A frozen 6-layer transformer with correct $1/\sqrt{d_k}$ scaling and random GPT-2 initialization never escapes random-chance loss on CA Rule 90 across two seeds (§4.2). Random-init Gemma on cube-task1 (0.89\%) is the same falsification at modality scale. Pretrained text weights are necessary; the architecture, the schedule, and the protocol alone are not.

**The mechanism does not yet explain all the headlines.** The §4 dual-measurement names heads on supervised tasks where per-bit-error metrics support clean single-token-effect ablations. Cube-task1 (§3.2) recruits L26 --- inside the named triple. Scene-task1 (§3.1) and Walker2d (§3.3) recruit L24, the edge-of-slice control, *outside* the named triple. The frozen geometry has a crystallized facet the protocol detects (named heads) and broader manifolds it does not (the L24 facet carrying $(R, s, a)$ sequence-policy modeling). Cross-modality head-ablation --- zero-out L24's heads on Walker2d, L26's heads on cube-task1 --- is the immediate next experiment to convert this into a unified mechanism claim. We do not claim it here.

**Prior work (full §6).** Frozen Pretrained Transformers \citep{lu2022frozen} proposed frozen GPT-2 matches fine-tuning on classification; \citet{naikgupta2021} refuted via LR sweeps. Our FrozenRandom-GPT2 control (§4.2) closes the architecture-alone confound; matched-capacity Trained-Transformer (App B) closes the trained-transformer confound on four supervised sub-cases. Mechanistic-interpretability circuits work \citep{elhage2021mathematical, olsson2022induction} uses the same toolkit (head probing, attention-pattern classification, zero-ablation); their goal is human understanding of model computation, ours is geometry reuse --- distinct goals, shared toolkit. The mechanism claim of this paper goes further than aggregate "frozen transformers help": specific named attention heads are exapted from language to non-language computation, identifiable by independent measurement in both domains.

---

## 2. Setup

**Model.** Gemma 4 31B \citep{gemmateam2026gemma4}, publicly released under Apache 2.0. 60 transformer layers, hidden 5376, 32 attention heads, head\_dim 168 (sliding) / 256 (global). Global attention on L\{5, 11, 17, 23, 29, 35, 41, 47, 53, 59\}, sliding-window (window 1024) elsewhere. We freeze L24--L29 (sliding band ending at one global-attention layer) for canonical experiments; L25--L27 for the 113K-trainable minimal model. Frozen parameters bf16, zero gradient. The choice of substrate is motivated by Gemma 4 31B's position on the small-scale LMArena Text Elo Pareto frontier; full motivation, the per-experiment compute argument, and the cross-model replication path are in App A.

**Trainable interface.** (i) Linear encoder $\rightarrow$ 5376-d. (ii) Per-channel input-statistics matcher aligned to Gemma's English-prose activation statistics (calibrated once, frozen). (iii) Linear output decoder. Ablation variants: FiLM adapter (~5M), NTM memory (~500K), 60M-param transformer adapter (interface-scaling test). None necessary for working tasks (App G).

**Tasks.** *Supervised:* copy, associative recall, 1D CA Rule 90/110, binary addition, multi-task, Dyck-2, 2D GoL (raster + Hilbert). *Continuous-valued:* NARMA-10, NARMA-30, Mackey-Glass $\tau{=}17$, Lorenz-z. *Behavior cloning:* Atari Pong (RAM), Sokoban (Boxoban), MiniGrid MultiRoom-N4-S5. *Offline RL --- D4RL:* halfcheetah-medium-v2, hopper-medium-v2, walker2d-medium-v2 \citep{fu2024d4rl}. *Offline goal-conditioned RL --- OGBench \citep{park2025ogbench}:* cube-double-play-singletask-task1-v0, scene-play-singletask-task1-v0. **Every input modality across these task suites is non-text** --- bit strings, state-action vectors, joint kinematics, image grids; the pretrained substrate has only ever processed text tokens. The trainable interface is responsible for mapping each modality into the substrate's 5376-d input space. All supervised + BC: AdamW, lr=3e-4, 50k steps, batch 32, grad-clip 10. OGBench/D4RL hyperparameters task-specific (§3). No per-task hyperparameter tuning on headline numbers within a task class.

**Baselines.** LSTM-NTM-small (LSTM 256 + NTM, ~558K historical); LSTM-matched (LSTM 864 param-matched, ~6.1M); LSTM-big (LSTM ~6.07M, GoL); Identity (identity backbone, ~6.1M); FrozenGemma-L24-29-random (random Gemma slice, ~6.1M --- `attention_scaling=1.0` confound); **FrozenRandom-GPT2** (6-layer transformer, 5376 hidden, 32 heads, correct $1/\sqrt{d_k}$, GPT-2 init, random frozen, $n=2$ seeds); ESN (5376-dim reservoir, $\rho{=}0.95$); Trained-Transformer (from-scratch trained transformer; configurations: 4L $\times$ 768 ~30M for Pong BC; 2L $\times$ 512, ~6.36M for CA R90 control in App B).

**Frozen substrate per experiment.** Not every experiment uses Gemma 4 31B. The frozen-parameter footprint varies across ablation families and within the Gemma family by layer count.

| Backbone class | Experiments | Frozen substrate | Frozen params |
|:---|:---|:---|---:|
| Zero frozen | LSTM-NTM-small, LSTM-matched, LSTM-big, Identity, GRU | none | 0 |
| Zero frozen, from-scratch trained transformer | Trained-Transformer (CA R90 App B, 6.36M); Trained-Transformer (Pong BC, 30M) | none (fully trainable) | 0 |
| Zero frozen, classical reservoir | ESN (5376-dim) | random recurrent reservoir | 0 (not counted as frozen) |
| Zero frozen, distillation student | App E 5.27M student (DS-PROC, DS-CKA, DS-MSE) | none (teacher Gemma frozen during distill) | 0 (student); 2.93B (teacher) |
| Random frozen transformer (architecture-alone) | FrozenRandom-GPT2 (6L $\times$ 5376 hidden, GPT-2 init, std 0.02) | random transformer, 6 layers | ~2.08B |
| Random frozen Gemma slice (scaling-pathology control) | FrozenGemma-L24-29-random | Gemma 4 31B architecture, 6 layers | ~2.93B (random) |
| Frozen Gemma slice --- full canonical | FrozenGemma-L24-29, FrozenGemma-L24-29-thin, FrozenGemma-L36-41, FrozenGemma-L0-5, FrozenGemma-L54-59, Gemma-DT (§3.3), AGCN/LIMe/KV-cache/HR (App G), multi-task (App J) | Gemma 4 31B, 6 layers | ~2.93B |
| Frozen Gemma slice --- reduced | FrozenGemma-L25-27-thin (L25--L27) | Gemma 4 31B, 3 layers | ~1.46B |
| Frozen Gemma slice --- single layer | FrozenGemma-L27-thin (L27 only); App F 1L\_24/26/27 | Gemma 4 31B, 1 layer | ~488M |

The 2.93B figure is the canonical L24--L29 slice cited throughout. The original NTM baseline (LSTM-NTM-small) and the parameter-matched LSTM baseline (LSTM-matched) use no Gemma at all --- these are the "zero frozen" comparisons against which the borrowed-geometry effect is measured.

**Baseline discipline.** Numbers are best-checkpoint (App H rationale).

---

## 3. Cross-modality transfer

Three transfer modalities, all using the same frozen Gemma 4 31B substrate trained exclusively on text tokens. Input modalities tested here: continuous goal-conditioned manipulation state-action vectors (OGBench), Decision-Transformer-style $(R, s, a)$ token sequences over D4RL locomotion (Walker2d). The trainable interface maps each modality into the substrate's input space; downstream task-specific heads (V/Q/$\pi$ for IQL, sequence-model wrapping for DT) consume the substrate's output representations and produce actions or values. **The substrate has not been trained on any of these input distributions.**

### 3.1 OGBench scene-play-task1 — published-SOTA win at $n=3$

GemmaIQL: V/Q/$\pi$ heads over a shared frozen Gemma slice (single layer L24, 488M frozen). Reward / observation / action come from OGBench scene-play-singletask-task1-v0 \citep{park2025ogbench}. lr=1e-4, batch=1024, 100K iters, $n=3$ seeds (42, 1337, 2024). Last-3-eval-mean per OGBench paper Table 2 protocol. NC1 control: same architecture, random-init Gemma weights (matched depth and shape, no pretraining).

| Substrate | $n$ | Last-3-mean | GCIQL per-task (Park 2024 Table 18) | $\Delta$ |
|---|---:|---:|---:|---:|
| **Pretrained Gemma L24** | 3 | **97.33\% ± 0.74** | 93\% | **+4.33** |
| Random Gemma L24 (NC1) | 3 | 86.89\% ± 8.70 | 93\% | $-6.11$ |

**Headline.** Frozen text-pretrained Gemma + IQL beats published GCIQL on scene-play-task1 by $+4.33$pt at $n=3$ with std 0.74 --- all three seeds independently above 96\%. The substrate has only ever processed text tokens; the $+4.33$ gap is the borrowed-geometry contribution above what the same architecture without pretrained weights achieves. Running episodes confirm real task-solving (ep\_len 92--170 of 1000-step max). NC1 random-Gemma reaches 87\%, suggesting scene-play is a regime where IQL + sufficient capacity does most of the work; pretrained advantage is $+10.44$ over random architecture and $+4.33$ over published GCIQL.

![OGBench substrate effect — pretrained vs random Gemma, both tasks](figures/fig15_ogbench_summary.pdf){width=100%}

**Figure 13. OGBench substrate isolation (last-3-mean, $n=3$ seeds).** *Right: cube-double-play-task1 --- the cleanest substrate-vs-architecture isolation in the paper. Pretrained Gemma L26 (60.22\%) and L24 (42.44\%) substantially exceed NC1 random-Gemma (0.89\%) at matched architecture and matched depth --- substrate isolation $+59$pt at L26 / $+41$pt at L24. The borrowed-geometry pipeline contributes the difference between near-zero and 60\% on a task where IQL with random-init Gemma cannot learn at all; absolute performance loses to GCIQL (74\%). Left: scene-play-task1. Pretrained Gemma L24 (red) reaches 97.33\% mean ± 0.74 std, $+4.33$pt over published GCIQL (93\%, green dashed reference). NC1 random-Gemma (gray) reaches 86.89\% --- within 10pt, confirming scene-task1 is solvable by IQL + capacity. Same substrate, different layer recruitment per task.*

### 3.2 OGBench cube-double-play-task1 — substrate isolation

Same setup as §3.1, different task (cube-double-play-singletask-task1-v0). Both layers L24 and L26 tested.

| Substrate | $n$ | Last-3-mean | GCIQL per-task (Park 2024 Table 19) | $\Delta$ |
|---|---:|---:|---:|---:|
| Pretrained Gemma L24 | 3 | 42.44\% ± 5.36 | 74\% | $-31.56$ |
| Pretrained Gemma L26 | 3 | 60.22\% ± 45.87 | 74\% | $-13.78$ |
| **Random Gemma L26 (NC1)** | **3** | **0.89\%** | **74\%** | $-73.11$ |

**Substrate isolation: $+59$pt at L26, $+41$pt at L24.** Random-init Gemma slice fails entirely on cube-double-play-task1 ($\sim 1\%$ across $n=3$ / 30 evals); pretrained Gemma at the same depth and shape reaches 42--60\%. Architecture without pretraining cannot learn this task; pretraining contributes the difference between 1\% and 60\%. This is the cleanest substrate-specific transfer measurement in the paper.

![Cube-double-play-task1 substrate isolation — pretrained vs random-init Gemma training curves](figures/fig13b_ogbench_substrate_cube.pdf){width=85%}

**Figure 13b. Cube-task1 substrate isolation training curves ($n=3$ seeds each).** *Pretrained Gemma L26 (purple, $n=3$ mean ± std) climbs to ~65\% over 100K iters; pretrained L24 (red) reaches ~45\%; NC1 random Gemma (gray) stays flat near zero throughout. The $+59$pt L26-vs-NC1 gap is annotated. GCIQL=74\% reference (green dashed) shown for absolute-performance context.*

**Absolute performance loses to GCIQL** ($-13.78$pt at L26 mean, $-31.56$pt at L24). The borrowed-geometry pipeline does not beat published SOTA on cube-task1 absolutely. The substrate-vs-random gap is the load-bearing finding.

**Layer-task interaction.** L26 wins on cube ($n=3$ mean 60.22, max 96\% at s42); L24 wins on scene-task1 (§3.1) and Walker2d (§3.3). L26 is in the §4.3 named-head triple (L26.28); L24 is not. Cube-task1 is the only transfer task in this paper that recruits the supervised-task-ablation-identified named heads (§4.5).

![Cube-double-play-task1 layer ablation across L24–L29 (Gemma 4 31B)](figures/fig14_ogbench_layers.pdf){width=85%}

**Figure 14. OGBench cube-double-play-task1 layer ablation.** *Per-layer success rate (single-layer frozen substrate, IQL heads). Red bars: best-ckpt mean across seeds ($n=3$ for L24 + L26; $n=1$ for the rest). Blue bars: last-3-mean (paper protocol). GCIQL per-task baseline (74\%) shown as green dashed line. **L26** (the §4.3 named-head-triple layer containing L26.28) is the cube-task1 winner --- $n=3$ last-3-mean 60.22\% with high seed variance (s42=96, s1337=88, s2024=24); s42 alone reaches 96\% peak, exceeding GCIQL. L24 (edge-of-slice, $n=3$ mean 42.44\%) is the secondary peak. L25 / L27 / L28 / L29 cluster lower (0--24\% last-3-mean). Same substrate, different layer recruitment per task.*

**L26 seed-fragility.** The $n=3$ L26 mean of 60.22\% has std 45.87 because s2024 collapses while s42 + s1337 reach 88--96\%. Fig 14b shows the per-seed training curves directly: s42 climbs above GCIQL early; s1337 reaches GCIQL at iter 80K; s2024 peaks at 24\% at iter 70K and then collapses to 0\%. The substrate-isolation claim ($+59$pt L26 vs NC1) holds because NC1 stays at zero across all three seeds, but the absolute L26 result is bimodal (2/3 strong, 1/3 collapse). $n \geq 5$ replication on cube-task1 is the right stress-test.

![L26 cube-task1 individual seed training curves](figures/fig14b_ogbench_l26_seeds.pdf){width=85%}

**Figure 14b. L26 cube-task1 individual seed-variance curves.** *Per-seed success rate over 100K iters. s42 (red, best-ckpt 96\%) climbs above GCIQL=74\% (green dashed) by iter 50K and stabilizes. s1337 (purple, best-ckpt 88\%) climbs steadily past GCIQL by iter 80K. s2024 (olive) peaks at 24\% at iter 70K and collapses to 0\% by iter 99K --- one bad seed accounting for the $n=3$ std of 45.87. L24 s42 (gray dotted) shown for reference.*

### 3.3 D4RL Walker2d-medium-v2 — DT-parity at $n=3$ + frozen-substrate compression

Setup: Gemma-DT replaces Decision Transformer's \citep{chen2021decision} 3-layer GPT-2 body with frozen Gemma L24--L29. Trainable interface: per-modality linear embeddings (reward / state / action), position embedding, action head, LayerNorm + input-statistics matcher. Walker2d trainable: 521,478. DT reference: ~1.2M. Frozen: 2.93B.

Best-checkpoint normalized score across three seeds (full-episode rollouts, 10 episodes per eval):

| Seed | Peak iter | Best-ckpt norm score |
|---:|---:|---:|
| s42 | 20k | 75.8 |
| s1337 | 80k | 75.6 |
| s2024 | 60k | 77.1 |
| **mean ± std** | --- | **76.2 ± 0.8** |

All three seeds independently exceed Chen 2021 DT (74.0, ~1.2M trainable) at 521K trainable parameters --- roughly $0.43\times$ DT's trainable count. Also exceeds BC (63.9), approaches CQL (72.5; \citet{kumar2020cql}) and IQL (78.3; \citet{kostrikov2022iql}). Per-seed peak iterations are dispersed across the [20k, 80k] training budget; we do not claim sample-efficiency on Walker2d.

**Frozen-substrate compression.** A layer-drop sweep at $n=3$ shows that **dropping L24 (5L slice L25--L29, 2.45B frozen, $1.2\times$ reduction) robustly beats the 6L baseline by $+1.66$pt across all three seeds with tighter std** (mean 77.84, std 0.62 vs baseline 76.18, std 0.79). Compression to 488M (6$\times$) is achievable bimodally at favorable seeds (1L\_24 best 79.05). The Walker2d transfer signal does not localize to the §4.3 named heads --- L24 (edge-of-slice control, outside the named triple) is the most robust single-layer slice while 1L\_27 (the §4.3 universal-head layer on supervised tasks) collapses on one of three seeds. Whether L24 contains an analogous head-ablatable crystallization detectable by a different protocol is untested (§4.5). App F covers the full layer-drop table and a follow-up student distillation.

![Walker2d-medium-v2 — $n=3$](figures/fig6_walker2d.pdf){width=85%}

**Figure 6. Walker2d $n=3$ result.** *Gemma-DT D4RL normalized score: per-seed best-checkpoint trajectories (s42, s1337, s2024). All three seeds reach DT-parity; peak iterations are dispersed across the training budget. Reference lines: BC (63.9), DT 1.2M (74.0), IQL (78.3). Trainable parameters: 521K (vs DT 1.2M).*

### 3.4 Limitations and methodology

OGBench results are on singletask-task1 only; multi-goal variants are not run. Cube-task1 absolute performance loses 14--32pt to GCIQL; substrate-isolation $+59$pt over random Gemma is the load-bearing finding. Walker2d is the only D4RL task transferring (HalfCheetah / Hopper fail, App D). Strict matched-param random-init DT-architecture (FullTrainDT) on Walker2d substantially closed by the §3.3 compression $n=3$ NCs (random-Gemma 5L = 63.09 vs pretrained 78.19). Best-checkpoint protocol mandatory: training loss $\approx 0.04$ decoupled from eval scores 0--77 across seeds; `final.pt` varied 0.1--61.9 across same-configuration seeds; per-iter checkpointing + online-eval history required (App H).

---

## 4. Mechanism — named heads under dual measurement

### 4.1 Associative recall — pretraining is load-bearing

We start with the cleanest pretraining-load-bearing case in the paper: associative recall, a non-language token-matching task. Wrap the frozen L24--L29 slice in a 113K-parameter linear interface (no NTM); train to 50k steps under the protocol; reach L30 best-checkpoint per-bit error 0.0505 ($n=2$). A 6.36M-parameter from-scratch pre-LN transformer at matched capacity (Trained-Transformer: 2 layers, $d=512$, 8 heads, FFN 2048, GELU, standard $1/\sqrt{d_k}$ attention, causal mask, two seeds, LR sweep $\{1\mathrm{e}{-4}, 3\mathrm{e}{-4}\}$) cannot solve AR at all under the protocol --- best L30 = 0.4395 ($n=2$ mean), indistinguishable from frozen-architecture random-weight baselines (random per-bit error = 0.5). Trained-Transformer learns L4 (best 0.052) but stays at random for L8 onward. **Frozen text-pretrained Gemma wins AR by $8.7\times$ over matched-capacity from-scratch trained transformer; pretraining is load-bearing, not capacity, not architecture.** Per-task closures on copy / Dyck-2 / CA mid-band, where Trained-Transformer matches or beats the frozen pipeline, are detailed in App B; AR is the one supervised case where the frozen-Gemma transfer-helps result survives matched-capacity Trained-Transformer.

### 4.2 FrozenRandom-GPT2 — architecture alone is not enough

A frozen 6-layer transformer matching Gemma's slice width (5376), head partition, and --- critically --- **standard $1/\sqrt{d_k}$ attention scaling**, with random GPT-2 initialization. Two independent seeds.

| Task | FrozenRandom-GPT2 s42 L30 | FrozenRandom-GPT2 s1337 L30 | FrozenGemma-L24-29 mean L30 |
|---|---:|---:|---:|
| Copy | 0.283 | 0.308 | **0.181** ($n=6$) |
| Addition | 0.380 | 0.379 | **0.209** ($n=3$) |
| CA Rule 90 | 0.474 (BCE stuck at 0.693) | 0.493 | 0.252 ($n=2$) |

On CA R90, training loss never leaves BCE-random for the full 50k steps --- a clean no-learning signature. On copy and addition, FrozenRandom-GPT2 produces nonzero performance but plateaus substantially above both Gemma and the parameter-matched LSTM. This closes the architecture-alone confound \citet{naikgupta2021} identified in the FPT lineage.

![FrozenRandom-GPT2 training loss stays at random chance on all three tasks; FrozenGemma-L24-29 and LSTM-NTM-small learn](figures/fig3_frt.pdf){width=100%}

**Figure 3. FrozenRandom-GPT2 architecture-alone control.** *Training-loss trajectories (EMA-smoothed) on CA Rule 90, copy, and addition. FrozenRandom-GPT2 (gray) --- a frozen random transformer with standard $1/\sqrt{d_k}$ attention scaling --- never escapes the random-chance BCE band on CA R90 (0.693). On copy and addition, FrozenRandom-GPT2 produces some learning but plateaus well above Gemma (red), the parameter-matched LSTM (blue), and the trained matched-capacity transformer (Trained-Transformer, green; CA R90 + copy only). Six FrozenGemma-L24-29 / LSTM-NTM-small / FrozenRandom-GPT2 data points across three tasks $\times$ two seeds.*

The full capacity / LR / adapter-removal control suite (LSTM-matched, full CA R90 control table, LR robustness, adapter capacity, full Trained-Transformer per-task detail) is in App B.

### 4.3 The dual-measurement protocol

The §4.1 AR result establishes that pretraining is load-bearing on at least one supervised task. The natural next question: *what specifically does pretraining contribute to the frozen weights*? We answer this by naming individual attention heads via a dual-measurement protocol.

**Protocol 1 --- text-activation probing.** For 95 diverse English sentences, we compute each head's attention pattern and score it on eight dimensions; the three load-bearing (account for 90\% of single-function classifications) are *TxtCopy* (attention to tokens that match current token's lemma/type), *Induction* (attention to tokens following a previous occurrence of current token), *PrevToken* (attention to the immediately preceding token). Each per-head score is divided by the slice-wide mean; ratios above $1.5\times$ indicate a single-function head. Top copying heads in the L24--L29 slice:

| Head | TxtCopy | Ratio to slice baseline |
|---|---:|---:|
| L24.17 | 0.557 | 3.9$\times$ (slice max) |
| L26.8 | 0.545 | 3.8$\times$ |
| L25.29 | 0.528 | 3.7$\times$ |
| **L26.28** | 0.524 | **3.7$\times$** (4th of 192) |
| L27.28 | 0.365 | 2.6$\times$ |
| L27.3 | 0.244 | 1.7$\times$ |
| L27.2 | 0.239 | 1.7$\times$ |

**Protocol 2 --- task ablation.** For each working supervised task, we wrap the frozen slice in a minimal interface (113K--6.1M trainable) and train to 50k steps. For each of the 192 attention heads $h$, we measure the ablation impact $\Delta_h(\ell) = \mathrm{err}(f_{[h\leftarrow 0]}; \ell) - \mathrm{err}(f; \ell)$, where $f$ is the trained model, $f_{[h\leftarrow 0]}$ zeroes head $h$'s output-projection column, and $\mathrm{err}(\cdot;\ell)$ is best-checkpoint per-bit error at length $\ell$. A head is *critical* for task $t$ at length $\ell$ if $\Delta_h(\ell) > 0.03$. Per-task \#1 and \#2 critical heads:

| Task | \#1 head | \#1 $\Delta$ | \#2 head | \#2 $\Delta$ |
|---|---|---:|---|---:|
| Copy (L30) | L27.28 | $+0.244$ | **L26.28** | **$+0.221$** |
| Associative recall (L30) | L27.2 | $+0.097$ | --- | --- |
| Binary addition (L30) | L27.28 | $+0.215$ | L27.3 | $+0.172$ |
| 1D CA Rule 90 (L20) | L27.3 | $+0.221$ | L28.2 | $+0.122$ |

**The cross-measurement table --- the central mechanism result.**

| Head | Text probe (English) | Task ablation (non-language) | Function |
|---|---|---|---|
| **L26.28** | TxtCopy = 0.524 ($3.7\times$) | \#2 critical for binary copy, $\Delta = +0.221$ | Token copying |
| **L27.28** | TxtCopy = 0.365 ($2.6\times$) | \#1 copy ($+0.244$), \#1 addition ($+0.215$) | Token copying |
| L27.2 | TxtCopy = 0.239 ($1.7\times$) | \#1 AR ($+0.097$) | Token matching |
| L27.3 | TxtCopy = 0.244 ($1.7\times$) | \#1 CA R90 ($+0.221$) | Token matching |

Same individual heads, named by two independent measurement protocols on two different input distributions, doing the same kind of computation in two different domains. AR's load-bearing head L27.2 (§4.1) scores $1.7\times$ slice baseline for English token-matching by the independent text probe --- the same head on two unrelated input distributions, same primitive.

![Exaptation scatter — named heads appear in the upper-right quadrant](figures/fig1_exaptation.pdf){width=100%}

**Figure 1. Computational exaptation.** *Each point is one (layer, head) $\times$ (task) critical ablation. X-axis: head's TxtCopy probe score on 95 English sentences, as a ratio to the L24--L29 slice mean. Y-axis: head's task-ablation impact $\Delta$ (per-bit error increase when the head is zeroed) on one of four non-language tasks. Stars mark the four named heads. L26.28 scores $3.7\times$ slice baseline on English text (4th of 192 heads) and ranks \#2 critical for binary copy at $\Delta = +0.221$. L27.28 scores $2.6\times$ on text and ranks \#1 critical on both copy and addition. Two independent measurements, two different input distributions, same heads.*

### 4.4 Base-rate honesty

The four \#1 ablation-critical heads involve only **three distinct heads** (L27.28 is \#1 for both copy and addition). Under naive independence with TxtCopy modal at 41\% of critical pairs, three-of-three classifying as TxtCopy is base-rate $\approx 6.9\%$ --- distinguishable from random, not overwhelming. The sharp single-head cases (L27.28 at $2.6\times$, L26.28 at $3.7\times$) carry the load-bearing claim; cross-model replication (§7) would test it directly. The 47\%/52\% split between single-function and superposed critical pairs across the full 141-pair sweep, and the finding that TxtCopy / Induction / PrevToken account for 90\% of single-function classifications, are detailed in App C.

### 4.5 Coverage of the dual-measurement protocol

The §4.3 protocol classifies a head as exapted only when (i) per-bit-error metrics support clean single-token-effect ablation on the target task, and (ii) the same head's English text-attention pattern crystallizes a single language-modeling primitive (TxtCopy, induction, prev-token). It is well-defined on the four supervised tasks. The §3 cross-modality wins recruit layers the protocol does not classify: single-layer L24 holds Walker2d parity (§3.3) while 1L\_27 (the §4.3 universal-head layer) collapses on one of three seeds; L24 also carries OGBench scene-task1 (§3.1); cube-task1 (§3.2) recruits L26, partially aligning with the named triple. Whether L24 contains an analogous head-ablatable crystallization detectable by a different protocol --- e.g., zero-out on the Gemma-DT body running on $(R, s, a)$ sequences with Walker2d return as the ablation target --- is the immediate next experiment. We do not claim the §4.3 mechanism explains the §3.1 / §3.3 results.

---

## 5. Coverage boundary

### 5.1 The Dyck-2 plateau — frozen-LM-mid-band-specific, not architectural

Pre-registered. Prediction B (frozen-Gemma does not help) confirmed before any Dyck-2 run.

| Method | Trainable | Best-ckpt L30 | $n$ |
|---|---:|---:|---:|
| LSTM-NTM-small (LSTM+NTM) | 558K | 0.0037 | 2 |
| FrozenGemma-L24-29-thin (Gemma+linear residual) | 113K | 0.0271 | 2 |
| FrozenGemma-L24-29 (Gemma+FiLM+NTM) | 6.1M | 0.0241 | 1 |
| FrozenGemma-thin (L24-29 / L24-35 / L20-37) | 113K | 0.032 / 0.032 / 0.036 | 2 each |
| Scale-interface (60M adapter) | 60M | 0.0265 | 1 |
| HR (per-head routing) | 113K + gates | 0.029 | 1 |
| LIMe (K/V cross-attention) | 2.9M | 0.032 | 2 |
| Recurrent depth K=2 / 4 / 8 | 113K | 0.027 / 0.033 / 0.032 | 1 each |
| **Trained-Transformer (matched-capacity from-scratch transformer; App B)** | **6.36M** | **0.0011** | **2** |

Five independent extraction surfaces on the frozen substrate, plus three frozen-stack depths (6L / 12L / 18L), all plateau at L30 $\in [0.024, 0.036]$. A 0.56M LSTM reaches 0.0036 ($\sim 7\times$ lower); a 6.36M from-scratch trained transformer reaches 0.0011 ($\sim 25\times$ lower than the best frozen run, $33\times$ lower than the deepest 18L frozen stack at one-third the compute). The plateau is real *for frozen-language-pretrained mid-band weights*, but it is not architectural. Two candidate accounts the data does not yet distinguish: (1) *coincidence* --- Dyck-2 is intrinsically easy for matched-capacity sequence models, and frozen Gemma is the outlier because pretrained mid-band weights happen to lie elsewhere; (2) *anti-prior* --- natural-language pretraining shapes mid-band weights toward implicit-hierarchy (constituents, agreement) but away from balanced-bracket / explicit-stack structure, actively blocking the Dyck-2 solution path. Singular Learning Theory (App K) gives the latter a possible formalization. Distinguishing requires an *un-pretrained* Gemma-architecture transformer at matched depth or a controlled fine-tune of frozen Gemma on Dyck-2; neither was run.

![Dyck-2 plateau — frozen-LM-specific, not architectural](figures/fig4_dyck.pdf){width=85%}

**Figure 4. Dyck-2 plateau on frozen Gemma; cracked by matched-capacity trained transformer.** *Dyck-2 L30 best-checkpoint per-bit error across 12 methods. All five extraction surfaces on frozen Gemma plus three frozen-stack depths cluster in the 0.024--0.036 band. LSTM 256 (0.56M) and matched-capacity Trained-Transformer (6.36M) both reach the band's lower edge or below. The frozen-Gemma plateau is robust across surface and depth but is not an architectural ceiling.*

### 5.2 Unified boundary statement

The frozen geometry supports token-matching primitives and pattern-completion with bounded length-OOD radius. It does not support (a) unbounded state accumulation (Dyck), (b) 2D relational computation (GoL), (c) smooth continuous regression (reservoir, precise addition, HalfCheetah precision), (d) environment-OOD generalization (MiniGrid, Sokoban rollout), (e) stable recovery under compounding error (Hopper). The boundary runs along a **pattern-completion vs precision-regression** axis, not along discrete/continuous. Walker2d (§3.3) and OGBench scene-play-task1 (§3.1) sit on the pattern-completion side and produce DT-parity / SOTA-beating results. OGBench cube-double-play-task1 (§3.2) is more demanding; the borrowed-geometry pipeline does not beat published GCIQL absolutely, but pretrained-vs-random-Gemma isolation is $+59$pt. Per-boundary detail (GoL 4-surface plateau, NARMA / Mackey-Glass / Lorenz, HalfCheetah / Hopper, addition reclassified, Sokoban / MiniGrid / Pong memorization ceilings) in App D.

![Task coverage along pattern-completion vs precision-regression axis](figures/fig11_axis.pdf){width=100%}

**Figure 11. Coverage map.** *Every task placed along the pattern-completion vs precision-regression axis. Green = positive, red = negative, yellow = memorization-without-generalization, gray = null / data-bound ceiling, teal = positive at $n=1$. All positives lie on the pattern-completion side; all negatives on the precision-regression side.*

---

## 6. Related work

**Frozen Pretrained Transformers \citep{lu2022frozen}** --- frozen GPT-2 matching fine-tuning on non-language classification. \citet{naikgupta2021} refuted the strong claim via LR sweeps. Our contribution differs on four axes: generation (not classification), length internalization as primary metric, head-level mechanism analysis, and FrozenRandom-GPT2 architecture control with correct $1/\sqrt{d_k}$ scaling (§4.2), closing the confound \citet{naikgupta2021} identified. Matched-capacity Trained-Transformer (App B) closes the further trained-transformer confound on four sub-cases.

**Mechanistic interpretability circuits work \citep{elhage2021mathematical, olsson2022induction}** uses the same toolkit (head probing, attention-pattern classification, zero-ablation). Their goal is human understanding of model computation --- for transparency, alignment, and safety. We use the same primitives toward *reuse*: borrowing the geometry, frozen, for non-language tasks. The named-head finding (§4.3) extends mechanistic interpretability's catalogue by showing the same heads, identified by text-probing, are independently picked out by non-language-task ablation.

**Decision Transformer \citep{chen2021decision}** --- sequence modeling for offline RL. §3.3 substitutes frozen Gemma for DT's 3-layer GPT-2 body, replicating Walker2d performance ($76.2 \pm 0.8$, $n=3$) at $0.43\times$ DT's trainable parameters.

**Reservoir computing (\citet{jaeger2001echo}, \citet{maass2002liquid}).** Our setup (frozen substrate + thin trainable interface) generalizes the reservoir paradigm to a learned high-dimensional substrate. App D shows frozen text-pretrained transformers do not outperform classical ESNs on continuous-valued reservoir tasks; the borrowed-geometry result is specific to discrete-token, pattern-completion-shaped tasks.

**Platonic Representation Hypothesis \citep{huh2024platonic}.** PRH proposes that neural network representations converge toward a shared statistical model of reality --- formally the pointwise mutual information kernel $K_{\mathrm{PMI}}(z_a, z_b) = \log[P(z_a \mid z_b)/P(z_a)]$ over a shared reality $Z$ --- under three selective pressures (multitask scaling, capacity, simplicity bias) and is empirically demonstrated via mutual $k$-NN kernel-alignment between vision and language models. PRH is a claim about representation alignment; our work is the natural extension to *computational reuse*: if the converged substrate genuinely encodes a shared model of reality, frozen weights should be transferable across tasks the substrate was never trained on. The §3 cross-modality results are consistent with PRH-style convergence at the substrate level; the §4.3 / §4.5 layer-recruitment differences across protocols suggest the converged geometry has multiple facets exposed by different downstream measurements.

---

## 7. Limits and discussion

**Single-model.** Only Gemma 4 31B tested. As of April 2026 Gemma 4 31B is the only model on the small-scale Pareto frontier; other frontier-Elo open-weight substrates (glm-5 745B, kimi-k2.5-thinking ~1T, qwen3.5-397b-a17b) sit at $10$--$50\times$ the parameter count, infeasible at independent-research compute. Replication on Qwen 3 32B (~50 Elo below Gemma 4 31B-thinking) would test a weaker prediction: under PRH simplicity bias, a less-compressed substrate predicts noisier crystallized-facet recovery; a null result on Qwen 3 32B would localize the §4.3 finding to compressed-frontier substrates rather than text-pretraining broadly. Replication path App A.

**$n=1$ on key recent results.** D1 Walker2d standalone-student distillation reaches 79.97 norm at zero Gemma at inference at $n=1$ s42 ($n=3$ in flight; substrate-isolation NC table is $n=3$ for E0\_5L pretrained vs NC4 random); DS-PROC multi-hint AR at s1337 (App E); AGCN copy improvement single-seed; multi-task routing single-seed (App J).

**D4RL coverage.** Walker2d-medium only; HalfCheetah and Hopper do not transfer (App D); AntMaze, FrankaKitchen, Adroit untested. **OGBench:** singletask-task1 only; multi-goal variants pre-registered. **Compute-bound:** steering vectors, prefix-tuning, text-K/V retrieval memory, multi-hop AR queued; distill-embed App E reports training-set probe only, MTEB pre-registered.

**Task-selection lineage.** The four supervised tasks (copy, AR, CA R90, addition) inherit from the NTM lineage \citep{graves2014ntm} which overlaps text-copying / induction / prev-token primitives. Dyck-2 (NTM-adjacent, frozen Gemma does not help) confirms differential outcomes within the lineage; Walker2d (§3.3), OGBench (§3.1, §3.2), and reservoir benchmarks (App D) are outside the lineage.

**Future work.** Cross-modality scarce-data transfer to AntMaze, FrankaKitchen, real-robot benchmarks, and OGBench multi-goal. **Cross-task standalone student** --- one $\leq 100$M D1-style student distilled from Gemma evaluated jointly across the supervised suite + Walker2d + OGBench (App E + App F). **Coverage of measurement protocols** --- steering vectors, prefix-tuning, text-K/V retrieval memory, head-ablation on the Gemma-DT body running on (R, s, a) sequences expose facets of the geometry the §4.3 protocol does not see; a positive result on Dyck-2 or GoL from an unexplored surface would shift §5 from "structural substrate limit" to "extraction-choice artifact." **Cross-model replication** when a second small-and-strong frontier-Elo open-weight substrate emerges.

We beat a published manipulation-task SOTA at $n=3$, isolate $+59$pt of pretrained-vs-random contribution on a harder manipulation task, reach DT-parity that compresses to a 5L $1.2\times$-reduced frozen substrate, and identify four named heads recruited from English language modeling for non-language token-prediction tasks --- all on the same set of frozen weights.

---

## Appendix

Body sections defer detail to the appendices below.

### Appendix A — Why Gemma 4 31B + cross-model replication path

**Three reasons for the substrate choice.** *Pareto-frontier at small scale:* as of April 2026, Gemma 4 31B-thinking reaches LMArena Text Elo within ~10 points of 600B--1000B+ open-weight frontier models (qwen3.5-397b-a17b, glm-5, kimi-k2.5-thinking) at roughly $10\times$ fewer parameters --- the smallest model on the current performance-vs-size Pareto frontier. Other ~30B-class open models (qwen3.5-27b, ~50 Elo lower) sit substantially below. *Independent-research tractability:* the 192-head $\times$ 4-task ablation sweep (§4.3, App C), the per-head zero-out protocol, and the 141-pair text-probe regression are tractable at 31B and roughly an order of magnitude more expensive at 400--1000B+ scale. *Compressed-geometry prediction:* a model achieving frontier-Elo at 30B vs ~1T parameters stores its language-modeling competence in a more compressed representational geometry, with less margin for high-dimensional memorization-style fillers; the simplicity-bias prediction of PRH \citep{huh2024platonic} suggests this should give cleaner recovery of the heads §4.3 identifies.

![Model-performance vs total-parameter-count, LMArena Text Elo](figures/fig12_pareto.pdf){width=70%}

**Figure 12. Gemma 4 31B occupies a Pareto frontier in performance vs scale.** *LMArena Text Elo (April 2026) vs total parameter count (log scale) for ten open-weight LLMs spanning ~30B to ~1T parameters. Gemma 4 31B-thinking and Gemma 4 26B-A4B-thinking (red) reach within ~10 Elo of the strongest 600B--1000B+ models (glm-5 745B, kimi-k2.5-thinking ~1T, qwen3.5-397b-a17b) at roughly an order of magnitude fewer parameters. Pareto-frontier region shaded blue. Source: LMArena Text leaderboard (\url{https://arena.ai/leaderboard/text}), accessed 2026-04-26; parameter counts from official model cards. Active-parameter counts for MoE models are smaller than the totals shown.*

**Cross-model replication path.** Gemma 4 31B is the only model on the small-scale Pareto frontier as of April 2026; other frontier-Elo open-weight substrates (glm-5 745B, kimi-k2.5-thinking ~1T, qwen3.5-397b-a17b) sit at $10$--$50\times$ the parameter count, with per-forward-pass cost an order of magnitude higher. Sub-Pareto ~30B alternatives (Qwen 3 32B, Llama 3 family at this scale) sit ~50 Elo lower; under PRH simplicity bias \citep{huh2024platonic}, a less-compressed substrate predicts noisier crystallized-facet recovery, so a null result there would not falsify §4.3. Two contingent replication paths: (a) when a second small-and-strong frontier-Elo open-weight substrate emerges (e.g., a Gemma-5-32B-class release), repeat the 141-pair sweep at matched compute; (b) on demand of frontier-scale compute (multi-H100 cluster), repeat at glm-5 / kimi-k2.5 / qwen3.5-397b scale.

### Appendix B — Supervised-task controls (full §4 detail)

**B.1 LSTM-matched.** A parameter-matched LSTM at 6.1M (hidden 864) closes in-distribution gaps on copy, AR, CA R90 --- but loses $492\times$ to FrozenGemma-L24-29 at the training-edge length L20 on CA R90 ($n=2$ mean ratio), $1.38\times$ on copy ($n=6$).

**B.2 Full CA R90 control table.**

| Control | Backbone | Trainable | L10 | L20 | L30 |
|:---|:---|---:|---:|---:|---:|
| **FrozenGemma-L24-29** | Pretrained Gemma L24--L29 | 6.1M | **0.000** | **0.0002** | **0.257** |
| LSTM-matched | LSTM 864 (param-matched) | 6.1M | 0.0003 | 0.066 | 0.287 |
| LSTM-NTM-small | LSTM 256 (Graves) | 0.56M | 0.241 | 0.335 | 0.403 |
| FrozenGemma-L24-29-random | Random Gemma (scaling confound) | 6.1M | 0.278 | 0.362 | 0.481 |
| FrozenRandom-GPT2 s42 | Frozen random transformer, $1/\sqrt{d_k}$ | 6.1M | 0.422 | 0.459 | 0.474 |
| FrozenRandom-GPT2 s1337 | (replication) | 6.1M | 0.462 | 0.486 | 0.493 |
| Identity | Identity pass-through + LN | 6.1M | 0.484 | 0.496 | 0.496 |

Random-chance per-bit error = 0.500. *FrozenGemma-L24-29-random caveat:* Gemma's attention uses `attention_scaling = 1.0` instead of standard $1/\sqrt{d_k}$; at random init this produces near-one-hot attention distributions --- a pathology of Gemma's specific choice, not a general transformer property. FrozenGemma-L24-29-random is therefore structurally unfalsifiable as an architecture-alone control; FrozenRandom-GPT2 (standard scaling) is the clean control.

![CA Rule 90 length generalization — narrow-band advantage](figures/fig2_ca_narrow_band.pdf){width=100%}

**Figure 2. Length-OOD profile on CA Rule 90.** *Left: best-checkpoint per-bit error vs. sequence length for seven controls, trained on lengths 3--20 inclusive. Green band marks the training-edge length L20. **Trained-Transformer** is a matched-capacity from-scratch trained transformer (6.36M, $1/\sqrt{d_k}$ scaling, $n=2$ seeds, run at its best lr=1e-4); other controls at canonical lr=3e-4. Right: per-bit error ratio of each alternative to FrozenGemma-L24-29. Training-edge (L20) advantage survives both controls --- FrozenGemma-L24-29 beats LSTM-matched by $492\times$ ($n=2$ mean) and matched-capacity Trained-Transformer by $148\times$ at L20. At L30 the picture flips: Trained-Transformer beats FrozenGemma-L24-29 by $1.54\times$.*

**B.3 LR robustness.** Advantage widens at lower LR ($1.88\times$ at lr=1e-4 vs $1.56\times$ at canonical lr=3e-4) and persists at LSTM-NTM-small's best LR (lr=1e-3, L30=0.348 vs FrozenGemma-L24-29 at lr=3e-4 0.252; $1.38\times$). Not a hyperparameter artifact. Full table + Figure 9 deferred to repository.

**B.4 Adapter capacity is not load-bearing.**

| Configuration | Trainable | Copy L30 | AR L30 |
|---|---:|---:|---:|
| FrozenGemma-L24-29 (Gemma + FiLM + NTM N=128, canonical) | 6.1M | 0.156 | 0.052 |
| FrozenGemma-L24-29 NTM N=4 / N=1 (capacity-ablated) | 6.1M | 0.147 / --- | 0.050 / 0.050 |
| FrozenGemma-L24-29-thin (Gemma + linear decoder, no NTM) | ~500K | 0.193 | 0.048 |
| FrozenGemma-L25-27-thin (3 Gemma layers + linear, no NTM) | ~113K | 0.225 | 0.057 |

NTM memory-slot count (N=1 / 4 / 128) does not affect L30 on AR or copy; per-timestep attention converges to 1--2 active slots regardless of N (at N=4 read/write distributions become uniform [0.25, 0.25, 0.25, 0.25] with no performance loss; at N=128 attention concentrates on one or two fixed slots). A 113K-parameter linear interface around three Gemma layers reproduces the 6.1M NTM-pipeline behavior. Scaling the adapter up (60M transformer adapter) does not help; scaling it down does not hurt. **The adapter-capacity result is what converts the borrowed-geometry claim from a feature-reuse statement (Naik--Gupta's reading of FPT \citep{naikgupta2021}) into a computation-reuse statement:** without B.4, one could read §4.3 as "pretrained features plus a capable trainable head solves non-language tasks"; with B.4, the trainable interface is thin and the frozen substrate is where the work happens.

**B.5 Matched-capacity Trained-Transformer per-task detail.** Trained-Transformer: 6.36M-parameter from-scratch pre-LN transformer (2 layers, $d=512$, 8 heads, FFN 2048, GELU, standard $1/\sqrt{d_k}$ attention, causal mask) wrapped in NTM(N=128, M=20) + linear decoder. AdamW, weight\_decay 0.01, warmup 500, grad-clip 10, batch 32, 50k steps. Two seeds (42, 1337), LR sweep $\{1\mathrm{e}{-4}, 3\mathrm{e}{-4}\}$.

| Task | Best frozen-Gemma | Trained-Transformer best (lr=1e-4, $n=2$) | Verdict |
|---|---:|---:|---|
| **AR L30** | **FrozenGemma-L24-29 0.051** | 0.432 | **FrozenGemma-L24-29 wins $8.7\times$** (§4.1) |
| **CA R90 L20** | FrozenGemma-L24-29 0.0001 | 0.0217 | **FrozenGemma-L24-29 wins $217\times$** |
| CA R90 L30 | FrozenGemma-L24-29 0.257 | 0.164 | Trained-Transformer wins $1.57\times$ |
| Copy L30 | FrozenGemma-L24-29-thin 0.193 | 0.068 | Trained-Transformer wins $2.85\times$ |
| Dyck-2 L30 | FrozenGemma-L24-29-thin 0.027 | 0.0011 | Trained-Transformer wins $25\times$ |
| CA R110 L30 | FrozenGemma-L24-29 0.169 | 0.071 | Trained-Transformer wins $2.4\times$ |

*Copy:* Trained-Transformer wins $2.85\times$ at matched capacity; the §4.3 head-identification finding survives unchanged --- those are facts about the frozen network --- but the transfer-helps consequence does not generalize past matched-capacity LSTMs to matched-capacity trained transformers. *Dyck-2:* Trained-Transformer cracks the §5.1 plateau at $25\times$ lower L30; the plateau is frozen-LM-mid-band-specific, not architectural. *CA R90 narrow-band L20 holds; mid-band L30 flips:* at canonical lr=3e-4, Trained-Transformer s1337 diverges (gradient norm 49--87, clipped at 10) and Trained-Transformer s42 stays at FrozenRandom-GPT2 plateau --- at the paper-default LR, even a fully-trainable matched-capacity transformer fails CA R90. R110 outlier: at lr=3e-4 Trained-Transformer beats FrozenGemma-L24-29 on R110 at L30 (0.071 vs 0.169); we do not extend the paper-level claim to R110. Best-checkpoint protocol applied uniformly; Trained-Transformer training is oscillatory and looks substantially worse under final-step.

**B.6 Per-length CA R90 detail.**

| Length | FrozenGemma-L24-29 ($n=2$) | LSTM-matched ($n=1$) | Trained-Transformer @ lr=3e-4 ($n=2$) | Trained-Transformer @ lr=1e-4 ($n=2$) |
|---:|---:|---:|---:|---:|
| L10 | 0.0000 | 0.0003 | 0.4141 | 0.0030 |
| **L20** | **0.0001** | 0.0661 | 0.4580 | **0.0217** |
| L30 | 0.2566 | 0.2869 | 0.4719 | **0.1638** |
| L40 | 0.3470 | 0.3519 | 0.4779 | 0.2826 |
| L60 | 0.4194 | 0.4098 | 0.4858 | 0.4329 |

**B.7 Sample efficiency (vs LSTM).** Step at which per-length error first crosses below 0.01: copy (L10) FrozenGemma-L24-29 ~4k ($n=3$) vs LSTM-NTM-small ~13k ($\sim 3\times$); AR (L4) FrozenGemma-L24-29 ~2k ($n=2$) vs LSTM-NTM-small does not cross 0.01 within 50k (final 0.060); CA R90 (L10) ~$2\times$. Vs Trained-Transformer the picture is mixed (copy / Dyck-2 closed; AR strengthens). Sokoban-style memorization caveat (App D.6) applies where rollout was not run.

**B.8 Length-internalization.** FrozenGemma fully internalizes the training-length distribution at 50k steps (best-checkpoint L20 0.0001) where matched-capacity Trained-Transformer reaches 0.0217 and matched-capacity LSTM 0.0661; OOD radius past the training boundary is short ($\sim 1.12\times$ at L30, tied by L40). The headline is *training-distribution internalization at fixed compute*, not unbounded length-OOD generalization.

**B.9 Copy seed replication ($n=6$).** FrozenGemma-L24-29 copy mean L30 = 0.181, population std = 0.037, $n=6$ seeds (42, 99, 101, 202, 303, 1337); LSTM-NTM-small copy mean L30 = 0.249, population std = 0.0005, $n=2$. Ratio $1.38\times$. Std-based CIs non-overlapping.

![Copy $n=6$ seed replication — non-overlapping CIs](figures/fig8_copy_seeds.pdf){width=65%}

**Figure 8. Copy seed replication.** *Per-seed L30 best-checkpoint per-bit error. Horizontal bars = per-group mean; vertical lines = ±1 population std. FrozenGemma-L24-29 ($n=6$) at 0.181 ± 0.037; LSTM-NTM-small ($n=2$) at 0.249 ± 0.0005. Ratio $1.38\times$. CIs non-overlapping.*

### Appendix C — Generalization (full 141-pair sweep, SVD, depth/recurrence)

**C.1 141-pair sweep --- sparse task-specific criticality.**

| Task | Heads with $\Delta > 0.05$ | Fraction of 192 slice heads |
|---|---:|---:|
| AR (L30) | 1 | 0.5\% |
| CA R90 (L20) | 28 | 14.6\% |
| Copy (L30) | 42 | 21.9\% |
| Addition (L30) | 70 | 36.5\% |

AR is extreme --- one head carries the task. Across four tasks, 141 (task, head) critical pairs total.

![Head-ablation criticality across 192 heads × 4 tasks](figures/fig7_head_heatmap.pdf){width=100%}

**Figure 7. Sparse, task-specific criticality.** *Head-ablation impact $\Delta$ per task, normalized by task-maximum. Each panel is 6 layers $\times$ 32 heads = 192 heads. Different tasks select different dominant heads on the same physical layer L27 --- L27.28 for copy and addition, L27.2 for AR, L27.3 for CA R90.*

**C.2 47\% of critical pairs have a single dominant language function.** Of 141 critical pairs at threshold, 67 (47.5\%) classify as single-function above $1.5\times$ slice baseline; the remaining 52\% are above baseline on multiple primitives but lack a single clean classification. TxtCopy (24 pairs), Induction (22 pairs), PrevToken (15 pairs) account for 90\% of single-function classifications --- these are the primitives pretraining most strongly localizes.

**C.3 L27 as task-routing layer.** L27 hosts different dominant heads for different tasks: L27.28 for copy/addition, L27.2 for AR, L27.3 for CA. Same physical layer, different heads for different computational primitives.

**C.4 Full-rank geometry.** Per-head SVD on Q/K/V/O/MLP weight matrices in L24--L29: ~50\% of singular values needed for 90\% spectral energy. Truncating output projections to top 256 (~5\% of full rank) collapses task performance to random chance across all four working tasks.

**C.5 Geometry properties.** Layer-shuffle within the slice is less destructive than weight-row-shuffle within individual matrices --- the geometry is encoded in row arrangement, not layer arrangement. 6L $\to$ 12L $\to$ 18L frozen-stack depth does not break §5 boundaries (Dyck-2 / GoL). Recurrent depth K=8 destroys copy (L30 = 0.434 vs K=1 L30 $\approx 0.18$). Memorization-without-generalization is a separate capacity property distinct from the §4.3 crystallized facet (App D.5).

### Appendix D — Coverage boundaries beyond Dyck-2

**D.1 GoL ceiling (4-surface).** 2D Game of Life, Hilbert and raster encodings: LSTM-big 0.050, FrozenGemma-L24-29 0.213, HR per-head 0.261, LIMe K/V 0.322, AGCN 0.286 (best L8 Hilbert, $n=1$ each). AGCN gives direct access to the substrate's 192 attention-score matrices as graph adjacencies and still fails. The geometry's 1D text-sequential primitives do not compose into 2D spatial neighborhood computation.

**D.2 Continuous time series.** NARMA-10 L2000 NRMSE: LSTM 0.34, ESN 0.85, FrozenGemma-L24-29 0.87. MG-17 L2000: LSTM 0.003, ESN 0.051, FrozenGemma-L24-29 0.122. Lorenz-z (LSTM and ESN only): LSTM 0.018, ESN 0.034. The borrowed discrete-token geometry does not support smooth continuous regression.

**D.3 D4RL HalfCheetah / Hopper.** HalfCheetah-medium-v2: Gemma-DT 37.7 vs DT 42.6 / BC 42.6 / IQL 47.4. Hopper-medium-v2: Gemma-DT peak 47.7 at iter 30k followed by collapse at iter 40k+; DT 67.6, BC 52.9, IQL 66.3. The geometry does not provide the fine-continuous-control precision HalfCheetah demands or the compounding-error recovery Hopper demands.

**D.4 Addition carries.** Best-checkpoint $n=3$: LSTM-NTM-small mean L30 = 0.195 vs FrozenGemma-L24-29 mean L30 = 0.209 --- LSTM beats by 7\%. Earlier "geometry wins addition" claim was a final-step artifact at smaller $n$. The §4.3 crystallized facet still applies (L27.28 is \#1 critical head) but decoding precision at OOD fails: the named heads identify position and suggest carry values; the decoder cannot compose this into zero-error multi-bit propagation.

**D.5 Memorization ceilings.** *Sokoban-Boxoban BC*: action accuracy FrozenGemma-L24-29-thin 60\% vs LSTM-NTM-small 30\% ($4\times$ speedup); held-out solve rate 0\% across all architectures. *MiniGrid MultiRoom-N4-S5*: 10-envs, LSTM-NTM-small 27.4\% vs FrozenGemma-L24-29 26.0\%. *Pong-RAM BC*: ~74\% action-accuracy ceiling across LSTM-NTM-small (6.2M), FrozenGemma-L24-29-thin (742K), Trained-Transformer (30M).

### Appendix E — Distillation predicts circuit layout

**E.1 Setup.** Student: 4-layer pre-LN decoder transformer, hidden=256, 5.27M trainable. Teacher: FrozenGemma-L24-29-thin pipeline (113K trainable around frozen slice). Joint task + auxiliary alignment loss, three aux variants: DS-MSE (learnable $5376{\times}256$ up-projection + L2), DS-CKA (unbiased HSIC CKA on Gaussian-projected teacher), DS-PROC (orthogonal Procrustes residual via fp64 SVD per batch). Hint pairing: *single* = student final $\leftrightarrow$ Gemma L29; *multi* = student L1$\leftrightarrow$G24, L2$\leftrightarrow$G26, L3$\leftrightarrow$G28, L4$\leftrightarrow$G29. Three-phase schedule: warmup aux-only $\to$ joint $\to$ fine-tune with $\lambda_{\text{aux}} = 0.1$.

**E.2 Associative recall --- distributed circuit requires multi-hint.**

| Condition | L4 | L8 | L12 | L20 | L30 |
|---|---:|---:|---:|---:|---:|
| Student-only | 0.068 | 0.246 | 0.334 | 0.377 | 0.408 |
| DS-CKA single-hint | 0.356 | 0.397 | 0.405 | 0.415 | 0.443 (harms) |
| DS-PROC single-hint | 0.007 | 0.063 | 0.124 | 0.255 | 0.331 |
| DS-MSE single-hint | 0.0005 | 0.013 | 0.023 | 0.036 | 0.094 |
| DS-CKA multi-hint | 0.002 | 0.009 | 0.019 | 0.040 | 0.106 |
| **DS-PROC multi-hint (s42)** | **0.002** | **0.008** | **0.015** | **0.029** | **0.051** |
| DS-PROC multi-hint (s1337) | 0.002 | 0.009 | 0.037 | 0.079 | 0.144 |
| FrozenGemma-L25-27-thin reference | 0.0015 | 0.0073 | 0.0127 | 0.0195 | 0.0415 |

DS-PROC multi-hint at s42 closes AR to within 24\% of Gemma online (L30 0.0513 vs 0.0415, ratio $1.24\times$) at zero Gemma forward at inference. DS-CKA single-hint actively harms; DS-MSE single-hint works via learnable up-projection that recovers the distributed signal. **Circuit-layout-predicts-strategy:** §4.3 shows AR's critical head is L27.2 (single head at low $\Delta = +0.097$); App C shows AR's critical heads spread across L26 / L27 / L29 --- a distributed subset of the geometry. Multi-hint required.

![Associative recall — distillation results](figures/fig5_distill.pdf){width=85%}

**Figure 5. Distillation circuit-prediction.** *AR per-bit error vs. length. DS-PROC multi-hint at s42 closes to within 24\% of online Gemma (1.24$\times$ ratio at L30) at zero Gemma inference cost.*

**E.3 Other tasks --- circuit-layout prediction extends.** Copy (localized at L27.28): DS-PROC single-hint L30 = 0.030 ($1.2\times$ over Student-only); multi-hint does not improve. CA R90: DS-PROC multi-hint L30 = 0.138 vs Student-only 0.171 ($-19\%$); partial. Addition: DS-PROC L30 = 0.067 vs Student-only 0.085 ($-21\%$); partial at OOD boundary. Two supporting findings: (i) aux-loss topology is load-bearing --- once aux loss pulls student into a bad basin, task gradients alone cannot escape; (ii) the 256-d student holds a *task-adapted projection* of the teacher's task-relevant subspace, not a compressed-Gemma geometry.

**E.4 Distill-embed contrastive.** A 27.5M-parameter bidirectional student encoder trained on MS-MARCO BM25-50 triples with DS-PROC multi-hint auxiliary alignment reaches training-set probe InfoNCE 0.087 vs batch-softmax baseline 0.189 ($2.2\times$ lower at matched compute). The "dev" probe shares `dev_path == train_path` so the comparison is training-loss-shape, not generalization; MTEB transfer is unmeasured. Cited as training-dynamics evidence that the E.2 multi-hint pattern reproduces under a contrastive retrieval objective; not a retrieval claim. Held-out re-eval + MTEB pre-registered.

### Appendix F — Walker2d compression full table + standalone-student distillation

**F.1 Layer-drop sweep ($n=3$, full table).**

| Frozen slice | Frozen params | Reduction | $n$ | Mean | Std | Spread | $\Delta$ vs 6L |
|---|---:|---:|---:|---:|---:|---|---:|
| 6L L24--L29 (baseline) | 2.93B | $1\times$ | 3 | 76.18 | 0.79 | 75.63--77.10 | --- |
| **5L L25--L29 (drop L24)** | 2.45B | $1.2\times$ | 3 | **77.84** | **0.62** | 77.13--78.28 | **+1.66** |
| 3L L26--L28 (named-head core) | 1.46B | $2\times$ | 3 | 74.52 | 2.31 | 72.78--77.15 | $-1.66$ |
| 2L L26--L27 | 977M | $3\times$ | 3 | 75.58 | 3.16 | 71.93--77.63 | $-0.60$ |
| 1L L27 (§4.3 universal-head layer) | 488M | $6\times$ | 3 | 65.89 | 18.30 | 44.72--76.78 | $-10.29$ |
| 1L L26 | 488M | $6\times$ | 3 | 65.88 | 15.86 | 47.73--76.49 | $-10.30$ |
| 1L L24 (edge-of-slice control) | 488M | $6\times$ | 3 | 73.81 | 8.04 | 64.57--79.05 | $-2.37$ |

Single-layer rows are bimodal (2/3 robust, 1/3 collapse-early). The robust $1.2\times$ compression headline (5L) is the load-bearing claim. Pre-registered as H0c FAIL: L24 (edge-of-slice control, outside the §4.3 named-head triple) is the most robust single-layer slice; 1L\_27 (the §4.3 universal-head layer) and 1L\_26 collapse at one of three seeds.

**F.2 Standalone-student distillation ($n=1$ in flight).** Student: 4-layer pre-LN transformer, hidden=256, 28M trainable. Teacher: pretrained 5L slice from F.1. Aux loss: orthogonal Procrustes on hidden states between matched student/teacher layer pairs (multi-hint), aux\_$\alpha=1.0$, cosine LR decay, 100K iterations. Best-checkpoint protocol per App H.

| Run | Best norm | Trainable | Frozen at inference | Role |
|---|---:|---:|---|---|
| **D1 distill, cosine, $\alpha{=}1.0$** | **79.97** | 28M | **0** | **Standalone student, beats teacher** |
| E0\_5L cosine (teacher) | 78.19 | 521K | 2.45B | Pretrained 5L baseline |
| Pretrained 6L (cosine) | 74.53 | 521K | 2.93B | 6L baseline |
| NC4\_5L random Gemma cosine | 63.09 | 521K | 2.45B (random) | Architecture-alone control |
| NC1 random teacher distill | 0.06 | 28M | 0 | Distill from random teacher fails |
| NC2 student-only (no teacher) | 0.04 | 28M | 0 | From-scratch student fails |

A 28M-trainable standalone student, distilled from the pretrained 5L Gemma slice, reaches normalized score 79.97 on walker2d-medium-v2 --- beating the in-substrate teacher (78.19) by $+1.78$pt at zero Gemma at inference (**$n=1$ s42; $n=3$ replication in flight**). The substrate-isolation result (pretrained 78.19 vs random 63.09 = $+15.10$pt) is at $n=3$. Three negative controls: NC4 random-Gemma 5L = 63.09; NC1 random-teacher distill = 0.06; NC2 student-only = 0.04. Inference compute: full 6L slice ~$2{,}400\times$ DT FLOPs; 5L ~$2{,}000\times$; 1L L24 floor ~$400\times$; D1 distill --- 0$\times$ Gemma.

### Appendix G — Extraction surfaces

| Surface | Reads | Key finding |
|---|---|---|
| **Residual** (FrozenGemma-L24-29-thin, canonical) | Post-L29 residual | Baseline; wins on working tasks |
| **Per-head** (HR) | 192 per-head outputs + gate | No working-task improvement; task-specific gate patterns localize roughly to §4.3 named heads on copy / addition (gate-on heads $\subseteq$ ablation-critical heads at $\Delta > 0.10$) |
| **Multi-layer K/V** (LIMe) | K/V from each of 6 layers | Dyck-2 plateau holds; on Dyck-2 the L29 K/V dominates the learned mixture (gate weight $> 0.7$ at convergence) |
| **Attention adjacency** (AGCN) | 192 attention-score matrices as graph + GCN over input embeddings | GoL plateau holds; copy L30 = 0.177 ($n=1$) vs FrozenGemma-L24-29-thin 0.193; only non-residual to beat the canonical thin baseline |
| **Recurrent depth** | Cycle slice K times | Dyck plateau holds; copy destroyed at K=8 (L30 = 0.434 vs K=1 $\approx 0.18$); fixed weights iterated compute a fixed-point function, not a universal computer |

KV-cache-memory (K/V cache as memory) tested: $4\times$ simpler than canonical, matches FrozenGemma-L24-29 on AR ($n=1$), does not exceed.

**Body-replacement as a sixth extraction style.** §3 Gemma-DT substitutes frozen Gemma L24--L29 for Decision Transformer's GPT-2 body, wrapping the substrate in a sequence model over $(R, s, a)$ tokens. Categorically different from the five read-out surfaces above: it embeds the substrate as the body of an outer sequence model rather than tapping signals out of it. The Walker2d $n=3$ result suggests body-replacement is a viable surface on pattern-completion-compatible control tasks; the coverage map (which offline-RL tasks, which sequence formulations) is not charted here.

**Adapter-capacity ablation detail (full B.4).** *Memory-slot sweep:* under random mem-bias initialization, N=1, N=4, N=128 reach indistinguishable best-checkpoint L30 on AR (0.050, 0.050, 0.052) and on copy. *Addressing collapse:* per-timestep inspection of trained NTM attention shows convergence to 1--2 active slots regardless of N. *Removal:* the FrozenGemma-L24-29-thin configuration replaces NTM with a linear decoder; FrozenGemma-L25-27-thin further reduces the slice to 3 layers and the trainable count to ~113K, matching the full NTM configuration on AR and copy. The adapter-capacity result is what converts the borrowed-geometry claim from a feature-reuse statement into a computation-reuse statement.

### Appendix H — Best-checkpoint protocol rationale

Training loss is decoupled from eval return on offline RL: on Walker2d, loss $\approx 0.04$ across all three seeds while eval scores diverged from 0 to 77 under identical configuration; `final.pt` varied 0.1--61.9 across same-config seeds. Per-iter checkpointing + online-eval history is therefore mandatory for ceiling recovery. $n=1$ in offline RL is structurally unreliable under this regime. Best-checkpoint protocol is applied uniformly across body and appendix; numbers throughout are best-checkpoint.

### Appendix I — Reproducibility

Code, configs, raw `metrics.json` traces, and per-seed checkpoints at the project repository. Compute totals: ~9 L40S GPU-hours (CA R90 controls) + ~6 H100 GPU-hours (Walker2d distillation) + ~24 H100-hours (OGBench).

### Appendix J — Multi-task shared adapter ($n=1$ observation)

A single trained interface with 128-param task-ID embedding routes across four tasks. At matched-exposure budget (12.5k effective per-task), 3/5 task-length pairs show positive transfer through the shared interface, 1 ties, 1 favors per-task. $n=1$ seed; cannot support body-text primitive-sharing claim per the one-seed rule. Reported as observation; upgrade requires $n \geq 3$ replication.

| Task / metric | Per-task FrozenGemma-L24-29 (12.5k best) | Multi-task (50k total best) | Verdict |
|---|---:|---:|---|
| Copy L30 | 0.188 | 0.225 | per-task $1.2\times$ |
| AR L30 | 0.051 | 0.051 | tied |
| CA R90 L20 | 0.133 | 0.076 | multi-task $1.7\times$ |
| CA R90 L30 | 0.325 | 0.234 | multi-task $1.4\times$ |
| Addition L30 | 0.361 | 0.254 | multi-task $1.4\times$ |

### Appendix K — Cross-disciplinary framings

The deep-and-cheap-learning argument \citep{lin2017why} grounds the borrowed-geometry program in a physics motivation: natural-world functions are low-order, symmetric, and hierarchical; deep nets approximate them efficiently because the structure of the data permits compositional decomposition. We borrow *exaptation* from evolutionary biology \citep{gouldvrba1982} as a label for a head shaped by one selective pressure (text-copying in language modeling) being recruited, frozen, for an analogous computation in a non-language domain (binary copy ablation) --- the structural analogue of feathers exapted from thermoregulation to flight. Singular Learning Theory \citep{mehtaschwab2014} provides a possible formalization of the §5.1 *anti-prior* account: the loss-landscape singularities induced by language pretraining may be incompatible with the basin a trained transformer finds for Dyck-2. Distributed representations \citep{rumelhart1986pdp} and lottery-ticket subnetworks \citep{frankle2019lottery}: the former is the diffuse-substrate property visible in §C.4 (high effective rank), the latter is structurally adjacent to borrowed geometry --- specific subnetworks at init carry trained-network function; once trained, the geometry is reusable across tasks. Cognitive analogy-transfer literature studies the structural alignment problem of mapping primitives from a source domain to a target domain --- a conceptual cousin of the borrowed-geometry program at the symbolic level.

### Appendix L — Cross-modality control (vintage caveat)

Frozen DINOv2-base L4--L9 (86M, 6 layers, hidden 768; \citet{oquab2024dinov2}) substituted as backbone in the FrozenGemma-L24-29 wrapper, causal mask applied, otherwise identical training. Fails every task in the suite: copy L30 = 0.34, CA R90 L10 = 0.27 (indistinguishable from LSTM), addition and AR similarly negative. Two structural caveats limit the conclusion that can be drawn from this. **Vintage**: DINOv2 was current at experiment-time (mid-2024) but has since been superseded by DINOv3, V-JEPA 2, AIMv2, and SigLIP-2; we did not back-test under our protocol with newer vision SSL transformers. **Scale**: even DINOv3-giant ($\sim 7$B) is roughly an order of magnitude smaller than Gemma 4 31B's pretraining compute. A scale-matched cross-modality control is currently impossible because no vision foundation model exists at compute parity with frontier text LLMs --- a structural property of the cross-modality literature, not of our experiment. The result therefore reads only as: a 2024-vintage 86M-parameter vision SSL transformer fails our task suite. The strictly stronger claim "no vision pretraining transfers" requires a frontier-scale vision substrate that does not yet exist.

---

## Acknowledgments

Independent research project, self-funded compute. AI coding and research agents (Claude, OpenAI models) were used for literature review, experiment iteration, code generation, and draft review; all empirical results and claims were run, verified, and written by the author. Code and logs are public at the project repository.
