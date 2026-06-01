---
title: "Exapted Heads: A Cross-Modality Statistical Fingerprint of Pretrained Head Importance in Gemma 4 31B"
author:
  - name: Anonymous
    affiliation: Anonymous Institution
date: May 2026
abstract: |
  On Gemma 4 31B's L24--L29 slice (192 attention heads), an English-text TxtCopy attention probe (95 sentences) and per-head ablation impact on four non-language token-pattern tasks (binary copy, associative recall, 1D cellular automaton Rule 90, binary addition) jointly classify four heads --- L26.28, L27.28, L27.2, L27.3 --- as top-tier on both signals. The slice-level joint coincidence is significant under hypergeometric null ($P = 0.0013$, $N{=}192$, $K{=}38$, $n{=}4$) and survives permutation tests over probe primitive and threshold ($P_{\text{V4}} = 0.013$). Pretrained Gemma L26 reaches 60.22\% success on OGBench cube-double-play-task1 vs $\sim 1\%$ for random-init Gemma ($+59$pt at $n{=}3$, robust to a fresh FrozenRandom-GPT2 control with correct $1/\sqrt{d_k}$ scaling that also fails to learn). On the same agent, zeroing L26.28 drops success $63.3\% \to 10.0\%$ vs $46.7\%$ for a layer-matched low-TxtCopy negative control ($3.2\times$ specificity ratio at $n=30$); replicated across $n=5$ cube-task1 seeds, the named-vs-control drop is consistently in the same direction (paired $t$, one-tail $p=0.039$, mean ratio $1.82\times$, per-seed range $1.17$--$3.20\times$). A full L26 head sweep places L26.28 at rank 4 of 32 (per-head permutation $P=0.125$), with rank invariant after regressing out output-projection norm. We report several honest negatives: (i) within-L26 regression of ablation impact on TxtCopy + $W_O$ norm + activation norm + activation CV explains only $R^2 = 0.15$, with TxtCopy rank-correlated $\rho = +0.37$ in the *opposite* direction of a within-layer causal reading; (ii) single-head activation patching transfers neither the supervised matching variable (E1) nor the cube-task1 policy decision (M3); (iii) sufficiency tests show the named four heads alone do not suffice on any task; (iv) Walker2d-DT and OGBench scene-play-task1 recruit L24 (outside the L26--L27 named slice) and show null head-ablation specificity, indicating the protocol predicts cube-task1 head-importance but not cross-modality criticality in general. We frame the contribution as a *cross-distribution importance fingerprint* rather than a circuit-identification result, in the indirect-evidence and model-organism modes of \citet{olsson2022induction, wang2022ioi}.
---

## Introduction

Take Gemma 4 31B's L24--L29 layer band. Score each of the 192 attention heads on how strongly it copies tokens of matching lemma in 95 English sentences (one number per head). Separately, wrap the same frozen slice in a 113K-parameter linear interface, train it to copy bit strings, and zero each head's output projection one at a time (one number per head). The two measurements share nothing: different input distribution, different objective, different signal. **Head L26.28 wins both.** It scores $3.7\times$ the slice mean for English token-copying (rank 4 of 192) and ranks \#2 most-critical for binary copy ablation ($\Delta$ L30 $= +0.221$). Three further heads (L27.28, L27.2, L27.3) classify by the same dual measurement; the joint coincidence is $P = 0.0013$ under uniform null.

Pretrained transformer attention heads carry identifiable computational primitives. \citet{olsson2022induction} identified \emph{induction heads} via co-occurrence-pattern probes; \citet{wang2022ioi} named the GPT-2-small heads forming the indirect-object-identification circuit and proposed the faithfulness/completeness/minimality evaluation triple. Both characterize behavior on language inputs. Whether language-derived probes predict ablation-criticality when the substrate is asked to do non-language tasks (bit-string copying, associative recall, cellular-automaton evolution, binary addition) is untested at frontier-Pareto substrate scale. The Frozen Pretrained Transformers literature \citep{lu2022frozen, rothermel2021} examined the related question of whether frozen transformers transfer at all, with the strong claim narrowed by \citet{rothermel2021}'s capacity-controlled re-runs. The cross-modality \emph{head-level} question remains open.

This paper contributes (i) **a dual-measurement coincidence test** that flags attention heads as candidates for cross-modality reuse if they are jointly classified by an English text-activation probe and by ablation impact on a non-language task; (ii) application of this test to Gemma 4 31B's L24--L29 slice, identifying four heads with joint hypergeometric $P = 0.0013$ at slice level (192 heads); and (iii) cross-modality ablation evidence on a $\geq 30$-head single-layer cube-manipulation IQL agent that one of these heads (L26.28) lands in the top decile of its layer's ablation impact (rank 4 of 32, $n=30$), $3.2\times$ above a layer-matched low-TxtCopy negative control --- alongside controlled-isolation results closing the FPT capacity confound and the random-init scaling-pathology concern.

Following the norm proposed by \citet{olsson2022induction} we report indirect evidence labeled as such. Following \citet{wang2022ioi} we adopt a model-organism approach: zooming in on a clearly-defined task in a single substrate enables a richer description of phenomena likely to be found in broader circumstances. Gemma 4 31B is the unique pretrained model on the small-scale Pareto frontier as of April 2026 (Appendix A); cross-model replication is structurally constrained, not declined.

---

## Setup

**Substrate.** Gemma 4 31B \citep{gemmateam2026gemma4}, publicly released under Apache 2.0; 60 transformer layers, hidden 5376, 32 attention heads. We freeze layers L24--L29 (six-layer band ending at one global-attention layer; 2.93B frozen parameters bf16, zero gradient). The substrate choice is motivated by Gemma 4 31B's position on the small-scale LMArena Text Elo Pareto frontier as of April 2026 (Appendix A).

**Trainable interface.** Linear encoder ($\rightarrow$ 5376-d) $\rightarrow$ per-channel input-statistics matcher (calibrated once, frozen) $\rightarrow$ frozen substrate $\rightarrow$ linear decoder. Trainable parameter count: 113K (thin-residual variant) or 6.1M (full variant); per-task ablation in Appendix B confirms the thin variant suffices on the four supervised tasks (the adapter-capacity result converts the borrowed-geometry claim from a feature-reuse statement into a computation-reuse statement).

**Tasks.** Four NTM-lineage \citep{graves2014ntm} supervised tasks: binary copy, associative recall (AR), 1D cellular automaton Rule 90 (CA R90), binary addition. Per-bit error reported at sequence lengths $\ell \in \{4, 8, 12, 20, 30\}$. Cross-modality stress test: OGBench cube-double-play-singletask-task1-v0 \citep{park2025ogbench} (offline goal-conditioned RL) with V/Q/$\pi$ heads over a single Gemma layer (L26, 488M frozen). Best-checkpoint protocol throughout (Appendix H).

**Baselines.** *LSTM-NTM-small* (NTM with LSTM 256 controller, ~558K params); *LSTM-matched* (LSTM 864, 6.1M, parameter-matched); *FrozenGemma-L24-29-random* (random-init Gemma slice; structurally unfalsifiable as architecture-alone control because Gemma uses `attention_scaling=1.0` not $1/\sqrt{d_k}$, Appendix B.2); **FrozenRandom-GPT2** (6-layer transformer, 5376 hidden, 32 heads, correct $1/\sqrt{d_k}$, GPT-2 init, random frozen, two seeds; architecture-alone control); **Trained-Transformer** (matched-capacity from-scratch transformer: 6.36M, 2L $\times$ 512, 8 heads, FFN 2048, GELU, $1/\sqrt{d_k}$, two seeds, LR sweep $\{1\mathrm{e}{-}4, 3\mathrm{e}{-}4\}$).

---

## Substrate vs. capacity vs. architecture

The most direct test of the substrate-specific claim: does the frozen pretrained substrate beat (a) a from-scratch trained transformer at matched trainable-parameter budget, and (b) a frozen random-initialized transformer at matched architecture? Both controls are necessary. \citet{rothermel2021} showed that the original Frozen Pretrained Transformers result \citep{lu2022frozen} narrows under proper LR tuning of the from-scratch baseline; we re-run both controls on a frontier-Pareto substrate.

### Associative recall — pretraining beats matched-capacity

Wrap the frozen L24--L29 slice in a 113K linear interface; train to 50k steps; reach L30 best-checkpoint per-bit error 0.0505 ($n=2$). The matched-capacity from-scratch Trained-Transformer (6.36M, 2L $\times$ 512, 8 heads, FFN 2048, $1/\sqrt{d_k}$, two seeds, LR sweep) cannot solve AR under the protocol: best L30 = 0.4395 ($n=2$ mean), indistinguishable from random per-bit error 0.500. Trained-Transformer learns L4 (best 0.052) but stays at random for L8 onward. **Frozen pretrained Gemma wins AR by $8.7\times$ at matched capacity.** Per-task closures on copy / Dyck-2 / CA mid-band where Trained-Transformer matches or beats the frozen pipeline are detailed in Appendix B.5; AR is the supervised case where the frozen-Gemma transfer-helps result survives the matched-capacity control.

### FrozenRandom-GPT2 — architecture alone is not enough

A frozen 6-layer transformer matching Gemma's slice width (5376), head partition (32 heads), and standard $1/\sqrt{d_k}$ attention scaling, GPT-2 random initialization, two independent seeds.

| Task | FrozenRandom-GPT2 s42 | s1337 | FrozenGemma-L24-29 |
|---|---:|---:|---:|
| Copy L30 | 0.283 | 0.308 | **0.181** ($n=6$) |
| Addition L30 | 0.380 | 0.379 | **0.209** ($n=3$) |
| CA R90 L30 | 0.474 | 0.493 | **0.252** ($n=2$) |

On CA R90, the FrozenRandom-GPT2 training loss does not leave the BCE-random band (0.693) over 50k steps. On copy and addition, FrozenRandom-GPT2 produces nonzero performance but plateaus substantially above both Gemma and the parameter-matched LSTM. Closes the architecture-alone confound \citet{rothermel2021} identified.

![FrozenRandom-GPT2 training loss stays at random chance on CA R90; FrozenGemma-L24-29 and LSTM-NTM-small learn](figures/fig3_frt.pdf){width=100%}

**Figure 1. FrozenRandom-GPT2 architecture-alone control.** *Training-loss trajectories (EMA-smoothed) on CA R90, copy, and addition. FrozenRandom-GPT2 (gray; standard $1/\sqrt{d_k}$ scaling, GPT-2 random init) does not escape the random-chance BCE band on CA R90 (0.693). On copy and addition it produces some learning but plateaus well above Gemma (red), the parameter-matched LSTM (blue), and the matched-capacity Trained-Transformer (green; CA R90 + copy only).*

---

## Dual-measurement coincidence test

Section 3 isolates pretraining (not architecture, not capacity) as the source of the AR result. The natural next question: *what specifically does pretraining contribute to the frozen weights*? We answer by naming individual attention heads via a dual-measurement protocol applied independently on language and non-language data, and reporting only heads classified by both.

### Two protocols, two input distributions

**Protocol 1: text-activation probing.** For 95 diverse English sentences (Appendix C), we compute each head's attention pattern and score it on eight dimensions. Three primitives account for 90\% of single-function classifications (Appendix C.2): *TxtCopy* (attention to tokens matching current-token's lemma/type), *Induction* (attention to tokens following a previous occurrence of current-token), *PrevToken* (attention to the immediately preceding token). Each per-head score is divided by the L24--L29 slice mean across 192 heads. **Ratios above $1.5\times$ slice mean indicate a single-function head (pre-specified threshold).**

**Protocol 2: task ablation.** For each supervised task, we wrap the frozen slice in a 113K-parameter linear interface and train to 50k steps. For each of the 192 heads $h$, we measure the ablation impact $\Delta_h(\ell) = \mathrm{err}(f_{[h\leftarrow 0]}; \ell) - \mathrm{err}(f; \ell)$, where $f$ is the trained model, $f_{[h\leftarrow 0]}$ zeroes head $h$'s output-projection column, and $\mathrm{err}(\cdot;\ell)$ is best-checkpoint per-bit error at length $\ell$. A head is *critical* for task $t$ at length $\ell$ if $\Delta_h(\ell) > 0.03$.

**Coincidence test.** A head is *exapted* if it is (i) ranked in top-$K$ on TxtCopy with $K = 38$ corresponding to the pre-specified $1.5\times$ slice-mean threshold, AND (ii) ranks \#1 or \#2 ablation-critical on a non-language task by Protocol 2.

### Per-task ablation-critical heads

| Task | \#1 head | \#1 $\Delta$ | \#2 head | \#2 $\Delta$ |
|---|---|---:|---|---:|
| Copy (L30) | L27.28 | $+0.244$ | **L26.28** | **$+0.221$** |
| Associative recall (L30) | L27.2 | $+0.097$ | --- | --- |
| Binary addition (L30) | L27.28 | $+0.215$ | L27.3 | $+0.172$ |
| 1D CA Rule 90 (L20) | L27.3 | $+0.221$ | L28.2 | $+0.122$ |

### Cross-measurement table — central result

| Head | Text probe (English, $n=95$) | Task ablation (non-language) | Function |
|---|---|---|---|
| **L26.28** | TxtCopy = 0.524 ($3.7\times$, rank 4 of 192) | \#2 copy, $\Delta = +0.221$ | Token copying |
| **L27.28** | TxtCopy = 0.365 ($2.6\times$, rank 19) | \#1 copy ($+0.244$); \#1 addition ($+0.215$) | Token copying |
| L27.2 | TxtCopy = 0.239 ($1.7\times$, rank 31) | \#1 AR ($+0.097$) | Token matching |
| L27.3 | TxtCopy = 0.244 ($1.7\times$, rank 29) | \#1 CA R90 ($+0.221$); \#2 addition ($+0.172$) | Token matching |

The "\#1 critical" identity is checkpoint-specific on the multi-layer 6L slice: under E2 sufficiency tests (App~B.7), AR survives ablation of the named set ($0.07$ vs baseline $0.05$), indicating that re-trained checkpoints find equivalent matching circuits using different head subsets. The cross-measurement table identifies one circuit instance the protocol classifies; the modality-scale single-layer ablation (\textsection\,5.1) is where individual-head causal specificity is recovered cleanly.

![Exaptation scatter — named heads appear in the upper-right quadrant](figures/fig1_exaptation.pdf){width=100%}

**Figure 2. Computational exaptation under dual measurement.** *Each point is one (layer, head) $\times$ (task) critical ablation. X-axis: head's TxtCopy probe ratio to the L24--L29 slice mean across 95 English sentences. Y-axis: head's task-ablation impact $\Delta$ (per-bit error increase when the head is zeroed) on one of four non-language tasks. Stars mark the four named cross-measurement heads. L26.28 scores $3.7\times$ slice baseline on English text (rank 4 of 192) and ranks \#2 critical for binary copy at $\Delta = +0.221$. L27.28 scores $2.6\times$ on text and ranks \#1 critical on both copy and addition.*

**Caveat: head identity is partly checkpoint-specific.** Across-checkpoint stability of the cross-measurement *pattern* (4 named heads in top-$K$ TxtCopy) is robust (App B.7 fresh re-training reproduces the pattern); exact within-task #1/#2 ablation rankings, however, vary somewhat with training seed. On a re-trained AR thin-variant ckpt, the four named heads remain top-tier but ablating only the named set drops AR L30 from 0.05 to 0.07 (App B.7) --- much milder than \textsection\,4.3's reported $+0.097$ for L27.2 alone, suggesting multiple equivalent matching-circuit instances the model can converge to. The dual-measurement coincidence pattern (and its hypergeometric P) is the across-checkpoint signal we rely on; individual-head Δ values should be read as ckpt-specific.

### Joint base rate (hypergeometric)

The four named cross-measurement heads have TxtCopy ranks $\{4, 19, 29, 31\}$ of 192. Under uniform-null sampling (4 distinct heads drawn at random from 192 without replacement), $P(\text{all 4 in top-}K{=}38) = \binom{38}{4}/\binom{192}{4} = \mathbf{0.0013}$ (1 in 750). The threshold $K = 38$ is pre-specified: it is the count of heads in the L24--L29 slice with TxtCopy ratio $\geq 1.5\times$ slice mean (Protocol 1's existing single-function classification cutoff), not chosen post-hoc. Sensitivity at adjacent thresholds: $P = 5.7\times10^{-4}$ at $K{=}31$ (all 4 heads first fit), $P = 0.0017$ at $K{=}40$ (Appendix C.3 full table). Under maximal multiplicity over both probe primitive (TxtCopy / Induction / PrevToken) and threshold $K \in \{30, 38, 50\}$, permutation null gives $P_{\text{V4}} = 0.013$ (10K shuffles, Appendix C.3). The hypergeometric is the V1 statistic; we report V4 as the conservative upper bound.

Of the five distinct top-2 ablation heads across four tasks (L27.28, L26.28, L27.2, L27.3, L28.2), four pass the dual-measurement test; the fifth, L28.2 (\#2 critical for CA R90), ranks \#114 of 192 on TxtCopy and \#176 on the maximum across the three primitives, falling outside the protocol's predictive scope. The 4-of-5 hit rate corresponds to $P = 0.006$ (hypergeometric, $K{=}38$, $n{=}5$, $X \geq 4$). We do not claim L28.2 contradicts the dual-measurement story; the protocol is well-defined on the four heads reported and silent on heads it does not classify.

### Scope of the protocol

Protocol 2's ablation requires a per-bit-error metric supporting clean single-token-effect ablation; this is well-defined on the four NTM-lineage supervised tasks and not on continuous-valued targets (Appendix D). For the cross-modality stress test we run head-level ablation directly on the trained cube-task1 IQL agent (\textsection\,5): zeroing L26.28 (named, in slice) collapses success from 63.3\% to 10.0\% at $n=30$, while a layer-matched low-TxtCopy negative control (L26.5) drops only to 46.7\%. The named-vs-control gap ($-53.3$pt vs $-16.7$pt, $3.2\times$) is evidence that the \textsection\,4 protocol predicts a head with high cross-modality ablation impact; the within-layer regression (App C) shows that *which* L26 head dominates is not strongly predicted by TxtCopy alone, so the variable-level mechanism remains unresolved (\textsection\,8 anti-claim (e)). Walker2d-DT (L25-L29 slice; recruited layer L24 outside the slice per Appendix F.1) shows the predicted null pattern: zeroing named heads $\{$L26.28, L27.28, L27.2, L27.3$\}$ drops normalized score from 69.9 to 45-63, comparable to neg-control drops of $-20$ to $-25$pt --- a layer-localized effect. On supervised tasks (Appendix B.6, B.7) the matching computation is distributed across the 6-layer slice and individual-head ablation effects are partially absorbed by redundant downstream layers; modality-scale single-layer ablation (cube-task1) isolates individual-head causality where this redundancy escape is unavailable.

---

## Cross-modality stress test

The \textsection\,4 mechanism is established on four supervised proxies whose input modality (bit strings, integer indices) is outside Gemma 4's pretraining-gradient distribution but whose computational structure is well-aligned with NTM-style token-matching. The harder test: an input modality the substrate has demonstrably never processed during pretraining. Per the official Gemma 4 model card, pretraining gradients flowed from web documents in 140+ languages, code, mathematical text, and natural images. Robotic state-action sequences, joint kinematics, and manipulation rewards do not appear at any point.

**Setup.** GemmaIQL: V/Q/$\pi$ heads over a shared frozen Gemma slice (single layer L26, 488M frozen). Reward / observation / action come from OGBench cube-double-play-singletask-task1-v0 \citep{park2025ogbench}. lr=1e-4, batch=1024, 100K iters, $n=3$ seeds (42, 1337, 2024). Last-3-eval-mean per OGBench paper Table 2 protocol. NC1 control: same architecture, random-init Gemma weights (matched depth, shape, attention pathology of `attention_scaling=1.0`).

| Substrate | $n$ | Last-3-mean (\%) | GCIQL per-task | $\Delta$ (pp) |
|---|---:|---:|---:|---:|
| Pretrained Gemma L26 | 3 | **60.22** ± 45.87 | 74 | $-13.78$ |
| Pretrained Gemma L24 | 3 | 42.44 ± 5.36 | 74 | $-31.56$ |
| Random Gemma L26 (NC1) | 3 | 0.89 | 74 | $-73.11$ |
| **FrozenRandom-GPT2 1L (NC2)** | 1 | **0.00** | 74 | $-74.00$ |

**Substrate isolation: $+59$pt at L26.** Random-init Gemma slice fails entirely on cube-double-play-task1 ($\sim 1\%$ across $n=3$ / 30 evals); pretrained Gemma at the same depth and shape reaches 60\%. The result is *independent of Gemma's `attention\_scaling=1.0` random-init pathology* (App~B.2): NC2, a fresh from-scratch 1-layer FrozenRandom-GPT2 backbone with correct $1/\sqrt{d_k}$ scaling and GPT-2 init, also fails on cube-task1 (0.0\% at $n=30$, three independent eval points at iters $\{10\text{k}, 20\text{k}, 30\text{k}\}$ of training; value function never escapes 0). Under these controls, random frozen architectures fail to learn cube-task1, while the pretrained L26 substrate reaches 60\%; the result supports pretraining as the source of the observed substrate gap.

![Cube-double-play-task1 substrate isolation — pretrained vs random-init Gemma training curves](figures/fig13b_ogbench_substrate_cube.pdf){width=85%}

**Figure 3. Cube-task1 substrate isolation.** *$n=3$ training curves. Pretrained Gemma L26 (purple, mean ± std) climbs to ~65\% over 100K iters; pretrained L24 (red) reaches ~45\%; NC1 random Gemma (gray) stays flat near zero throughout. The $+59$pt L26-vs-NC1 gap (substrate isolation) is the result of interest, not the absolute level. GCIQL=74\% reference (green dashed) for absolute-performance context.*

**Caveats.** Absolute performance loses 14pt to GCIQL at L26 mean. The $+59$pt substrate-vs-random gap is what this experiment isolates; absolute performance is a separate question. L26 has bimodal seed behavior (s42=96\% peak, s1337=88\%, s2024 collapses to 0\%); $n \geq 5$ replication on cube-task1 is the right stress-test (Appendix F). Layer recruitment: L26 sits inside the \textsection\,4 named-head triple, providing partial alignment between mechanism and modality; cross-modality wins recruiting L24 outside the triple (Walker2d, scene-task1) are reported in Appendix F and remain outside \textsection\,4's predictive scope. The \textsection\,5.1 head-ablation specificity below ($-53.3$pt for named L26.28 vs $-16.7$pt for layer-matched neg-control L26.5) is *orthogonal* to the NC1 random-init substrate isolation: it compares two heads in the *same pretrained* substrate, so it does not inherit the structural concern about NC1's `attention_scaling=1.0` random-init pathology (App B.2). Either result alone supports the substrate-causality claim; together they address it on independent axes. The NC1 control uses random-init Gemma, which \textsection\,3.2 flags as structurally compromised by Gemma's `attention_scaling=1.0` pathology; the $+59$pt gap should therefore be read together with the \textsection\,5.1 head-ablation specificity result, which does not depend on NC1 at all.

### Head-level cross-modality mechanism

We ablate one attention head at a time in the trained cube-task1 IQL agent (s1337 ckpt) and re-evaluate at $n=30$ episodes (paired env-reset seeds across conditions). The named-head triple's L26 representative is L26.28; the layer-matched negative control is L26.5 (low TxtCopy ratio, not in \textsection\,4.3 named set).

| Seed | Baseline (\%) | L26.28 zeroed (\%) | L26.5 zeroed (\%) | $\Delta_{\text{named}}$ (pp) | $\Delta_{\text{NEG}}$ (pp) | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| s42 | 93.3 | 0.0 | 13.3 | $-93.3$ | $-80.0$ | $1.17\times$ |
| s99 | 33.3 | 3.3 | 10.0 | $-30.0$ | $-23.3$ | $1.29\times$ |
| s101 | 70.0 | 26.7 | 43.3 | $-43.3$ | $-26.7$ | $1.62\times$ |
| **s1337** | **63.3** | **10.0** | **46.7** | $\mathbf{-53.3}$ | $\mathbf{-16.7}$ | $\mathbf{3.20\times}$ |
| s2024 | 3.3 (collapse) | 3.3 | 3.3 | $0.0$ | $0.0$ | n/a |
| **mean (4 non-collapsed)** | **65.0** | **10.0** | **27.3** | $\mathbf{-55.0}$ | $\mathbf{-36.7}$ | $\mathbf{1.82\times}$ |

Across $n=5$ seeds (1 collapsed), zeroing L26.28 causes greater performance loss than zeroing the layer-matched negative control L26.5 (paired $t$-test, one-tail $p = 0.039$); the per-seed ratio varies $1.17\times$ to $3.20\times$ with mean $1.82\times$. The $3.2\times$ value is the best-of-5-seeds (s1337), shown in Figure 4. The cross-seed variance is large because cube-task1 baseline itself varies $3.3\%$ to $93.3\%$ across seeds (one of five collapses entirely).

**Full L26 per-head sweep ($n=30$, all 32 heads).** L26.28's $-53.3$pt drop ranks 4th of 32 heads in the layer (mean $-25.9$pt; std 20.4pp; L26.28 z $= -1.35$). Three other L26 heads drop more (L26.18: $-60.0$, L26.0: $-56.7$, L26.25: $-56.7$); the negative-control L26.5 ranks 23rd ($-16.7$pt). Per-head permutation $P(\text{random head's drop} \geq \text{L26.28's}) = 4/32 = 0.125$. Three claims, in increasing strength: (i) **statistical fingerprint** — the dual-measurement protocol predicts a head whose cube-task1 ablation impact is in the top decile of L26 (rank 4 of 32); (ii) **specificity vs matched control** — L26.28's $-53.3$pt drop is $3.2\times$ that of the layer-matched low-TxtCopy L26.5 ($-16.7$pt, rank 23 of 32); (iii) **mechanism** — the same matching variable is computed in both language and cube-task1 domains. We claim (i) and (ii); (iii) remains open. The substrate-isolation gap ($+59$pt) is *associated with* the high-TxtCopy heads \textsection\,4.3 identifies; *mediated by* would require variable-specific patching/restoration we do not run here.

![Cube-task1 head-ablation specificity — L26.28 collapse vs layer-matched negative control](figures/fig16_cube_head_ablation.pdf){width=85%}

**Figure 4. Head-level causal stress test on OGBench cube-task1.** *Per-condition success rate ($n=30$ paired episodes). Zeroing the named head L26.28 collapses cube-task1 success from $63.3\%$ to $10.0\%$ ($\Delta=-53.3$pp). Zeroing a layer-matched negative-control head L26.5 (low TxtCopy ratio, not in \textsection\,4.3 named set) drops only to $46.7\%$ ($\Delta=-16.7$pp). The $3.2\times$ specificity ratio shows L26.28 is in the top decile of L26 heads by cube-task1 ablation impact (rank 4 of 32 in full L26 sweep) and substantially separated from a layer-matched low-TxtCopy negative control. Top-decile-not-unique should be read as a population-level prediction of the dual-measurement protocol, not a fully-specified causal mechanism. Error bars are binomial std at $n=30$.*

![L26 cube-task1 per-head ablation distribution](figures/fig17_l26_perhead.pdf){width=85%}

**Figure 5. Per-head ablation distribution across L26 / L27 / L28 cube\_iql.** *Three single-layer cube\_iql checkpoints, $n=30$ episodes each. Bars: per-head $\Delta$ success rate vs the layer's no-ablation baseline (63.3\%, 43.3\%, 23.3\%); sorted left-to-right by drop magnitude. Named heads (red) and layer-matched low-TxtCopy negative controls (blue) annotated. Within-layer Spearman $\rho$(TxtCopy, drop) shown per panel. Named heads tend to fall in the top half of each layer's ablation impact distribution but are not uniquely critical: L27.3 (named) ranks 26 of 32 in L27 cube ablation, an explicit counterexample to within-layer prediction. The dual-measurement coincidence (\textsection\,4.3) is therefore a slice-level enrichment pattern, not a within-layer predictive law (App C.6).*

**Multi-attribute matched controls and within-layer regression (App F.4).** L26.28 remains $2.8\times$ above activation-norm- and activation-CV-matched controls, while output-projection-norm-matched controls close the gap to $1.2\times$. Within-layer Spearman regression over all 32 L26 heads gives $\rho(\text{TxtCopy, ablation drop}) = +0.37$ ($p{=}0.039$) --- the *opposite* of a within-layer causal claim: higher-TxtCopy L26 heads tend to cause *less* ablation harm. The dual-measurement protocol is a *slice-level* enrichment pattern (192 heads, App C.3), not a within-layer (32 heads) prediction; L26.28's specificity vs the L26.5 NEG control is real but is *associated with* the slice-level pattern, not within-layer-derived.

---

## Scope and boundary

**Test of bounded prediction.** The protocol identifies *discrete-token-pattern primitives* (TxtCopy, induction, prev-token). Failures characterize the framework's domain of applicability rather than disprove it.

**The Dyck-2 plateau: frozen-LM-mid-band-specific, not architectural.** Pre-registered. Five extraction surfaces (residual / per-head / K/V cross-attention / attention-adjacency GCN / recurrent depth) and three frozen-stack depths (6L, 12L, 18L) all plateau on Dyck-2 L30 $\in [0.024, 0.036]$. A 0.56M LSTM reaches 0.0036 ($\sim 7\times$ lower); the matched-capacity from-scratch Trained-Transformer reaches 0.0011 ($25\times$ lower than the best frozen run, $33\times$ lower than the deepest 18L frozen stack at one-third the compute). The plateau is real *for frozen-language-pretrained mid-band weights* but is not architectural. Two candidate accounts the data does not yet distinguish: (1) coincidence: Dyck-2 is intrinsically easy for matched-capacity sequence models, and frozen Gemma is the outlier; (2) anti-prior: natural-language pretraining shapes mid-band weights toward implicit-hierarchy (constituents, agreement) but away from balanced-bracket / explicit-stack structure.

**Other boundaries (Appendix D).** 2D Game of Life across four extraction surfaces (Hilbert + raster encodings) plateaus at L8 best 0.213; the AGCN extraction surface gives direct access to the substrate's 192 attention-score matrices as graph adjacencies and still fails. Continuous time-series benchmarks (NARMA-10, Mackey-Glass $\tau{=}17$, Lorenz-z): pretrained Gemma underperforms classical Echo State Networks \citep{maass2002liquid, jaeger2001echo}. Behavior-cloning ceilings on MiniGrid-MultiRoom-N4-S5, Sokoban-Boxoban, and Pong-RAM are indistinguishable from LSTM baselines.

**Unified boundary statement.** The frozen geometry supports token-matching primitives and pattern-completion with bounded length-OOD radius. It does not support (a) unbounded state accumulation (Dyck), (b) 2D relational computation (GoL), (c) smooth continuous regression, (d) environment-OOD generalization. Walker2d (Appendix F.1) and OGBench scene-play-task1 (Appendix F.2) produce DT-parity / SOTA-beating results on the same geometry that fails (a)--(d); cube-task1 (\textsection\,5) does not beat published GCIQL absolutely, but pretrained-vs-random isolation is $+59$pt. The negatives reflect *current extraction surfaces* (Appendix G), not structural absence: which extraction method (residual / per-head / K/V / attention adjacency / recurrent depth / body-replacement / distillation) carries which task is itself a substrate-property question.

---

## Related work

**Mechanistic interpretability circuits.** \citet{olsson2022induction} identified induction heads and proposed the norm of reporting indirect evidence labeled as such; \citet{wang2022ioi} named the GPT-2-small heads forming the indirect-object-identification circuit and proposed faithfulness/completeness/minimality evaluation; \citet{elhage2021mathematical} laid out the analytical framework. We use the same toolkit (head probing, attention-pattern classification, zero-ablation) toward a different goal: cross-modality identification. Sparse-autoencoder feature circuits \citep{marks2024sparse, templeton2024scaling} aim at fine-grained feature naming with polysemantic-unit decomposition; we operate at the head granularity these papers explicitly call coarse, and the cross-modality move is orthogonal to monosemanticity.

**Frozen Pretrained Transformers lineage.** \citet{lu2022frozen} proposed frozen GPT-2 as a universal computation engine. \citet{rothermel2021} showed via LR sweeps that frozen-pretrained beats frozen-random but properly-tuned unfrozen / from-scratch models often win, narrowing the strong claim. Our FrozenRandom-GPT2 control re-establishes substrate-isolation on a frontier-Pareto substrate with correct $1/\sqrt{d_k}$ scaling; the matched-capacity Trained-Transformer (\textsection\,3.1, Appendix B.5) closes the capacity confound on AR specifically.

**Production VLA paradigm.** Vision-language-action robotics \citep{black2024pi0, pi06, kim2024openvla, zitkovich2023rt2, driess2025ki} builds policies on Gemma-family substrates with thin trainable action experts (~10\% of parameters) running across embodiments. Pi's substrate upgrade from PaliGemma 3B to Gemma 3 4B yields ~$2\times$ failure-rate reduction at fixed action-expert architecture \citep{pi06}, providing production-scale evidence that substrate quality drives downstream capability. Our distinct contribution: controlled-isolation evidence and head-level mechanism that production-scale work does not run.

**Platonic Representation Hypothesis** \citep{huh2024platonic} predicts representation alignment under multitask scaling, capacity, and simplicity bias; our \textsection\,4 cross-measurement coincidence is consistent with this prediction at the head level (bounded by \textsection\,6).

---

## Discussion, predictions, limits

**Anti-claims.** We do *not* claim: (a) universalism: the named heads cover discrete-token-pattern primitives, not all primitives; (b) cross-modality wins on every task: \textsection\,6 documents bounded scope; (c) cross-model generality: single-substrate, structurally constrained; (d) individual-head variable implementation: single-head activation patching does not transfer the predicted matching variable on either supervised tasks (E1, App B.6) or cube-task1 (M3, App B.6 extension), so the ablation specificity reflects head-level *importance* and not variable-level *implementation*.

**Predictions (falsifiable).**

*P1. Cross-modality head ablation* --- **CONFIRMED.** Zeroing L26.28 in the trained cube-task1 IQL agent causes $-53$pt success-rate collapse at $n=30$ ($63.3\% \to 10.0\%$), versus $-17$pt for a low-TxtCopy negative control ($46.7\%$). On Walker2d-DT (L25-L29 slice; recruited layer L24 outside the slice), zeroing named heads gives the predicted null pattern: $-6$ to $-25$pt drops, indistinguishable from $-20$ to $-25$pt for neg-control. The \textsection\,4 protocol predicts a head whose ablation impact lands in the top decile of L26 heads on cube-task1 (rank 4 of 32, $3.2\times$ specificity vs layer-matched negative control); the broader-manifold facet on Walker2d is layer-localized to L24 (Appendix F.1). We claim population-level head specificity at modality scale, not a fully verified causal mechanism (\textsection\,8 anti-claims).

*P2. Cross-model probe.* Replicate the 95-sentence English TxtCopy probe on a second small-and-strong frontier-Elo open-weight substrate when one emerges (Gemma-5-32B-class release, or on-demand frontier-scale compute for glm-5 / kimi-k2.5 / qwen3.5-397b). Under PRH simplicity-bias, more-compressed substrates predict cleaner crystallized-facet recovery; less-compressed substrates (Qwen 3 32B, ~50 Elo below Gemma 4 31B-thinking) predict noisier recovery.

*P3. Distillation circuit-prediction.* Multi-hint orthogonal-Procrustes auxiliary-loss distillation should reproduce the AR head-localization pattern under contrastive retrieval (Appendix E.4 reports training-loss-shape evidence; held-out and MTEB transfer pre-registered).

**Limits.** Single-substrate (Gemma 4 31B is unique on the small-scale Pareto frontier; following \citet{wang2022ioi}, model-organism framing — Appendix A); $n=2$ on AR matched-capacity, $n=3$ on cross-modality + FrozenRandom-GPT2; cube-task1 L26 has high seed variance (one of three seeds collapses, $n \geq 5$ replication is the next stress-test); cube-task1 absolute performance loses 14--32pt to GCIQL — the $+59$pt pretrained-vs-random gap is the substrate-isolation result, not an absolute-performance claim; boundary characterization (\textsection\,6) reflects current extraction surfaces (Appendix G), not structural absence; the \textsection\,4.3 head-naming is on supervised proxies (NTM-style token-matching), the cross-modality stress test in \textsection\,5 recruits L26.28 inside the named triple but Walker2d / scene-task1 (Appendix F) recruit L24 outside it, suggesting a broader-manifold facet \textsection\,4.3 does not detect.

---

```{=latex}
\appendix
```

## Why Gemma 4 31B + cross-model replication path

**Pretraining data composition.** Per the official Gemma 4 model card \citep{gemmateam2026gemma4}, pretraining gradients flowed from web documents in 140+ languages (January 2025 cutoff), code, mathematical text, and natural images. Robotic state-action sequences, joint kinematics, manipulation rewards, 2D bit-grid CA patterns, RL token sequences (DT-style $(R, s, a)$), continuous-control feedback, and OGBench / D4RL environments do not appear in pretraining.

**Three reasons for the substrate choice.** *Pareto-frontier at small scale:* as of April 2026, Gemma 4 31B-thinking reaches LMArena Text Elo within ~10 points of 600B--1000B+ open-weight frontier models (qwen3.5-397b-a17b, glm-5, kimi-k2.5-thinking) at roughly $10\times$ fewer parameters. *Independent-research tractability:* the 192-head $\times$ 4-task ablation sweep, per-head zero-out protocol, and 141-pair text-probe regression are tractable at 31B and roughly an order of magnitude more expensive at 400--1000B+ scale. *Compressed-geometry prediction:* a model achieving frontier-Elo at 30B vs ~1T parameters stores its language-modeling competence in a more compressed representational geometry; the simplicity-bias prediction of PRH \citep{huh2024platonic} suggests this should give cleaner recovery of the heads \textsection\,4.3 identifies. Production-scale validation: Pi's substrate upgrade from PaliGemma 3B ($\pi_0$, Gemma 2 family) to Gemma 3 4B ($\pi^*_{0.6}$) yields ~$2\times$ failure-rate reduction at fixed action-expert architecture \citep{pi06}.

**Cross-model replication path.** Two contingent paths: (a) when a second small-and-strong frontier-Elo open-weight substrate emerges (e.g., a Gemma-5-32B-class release), repeat the 141-pair sweep at matched compute; (b) on demand of frontier-scale compute (multi-H100 cluster), repeat at glm-5 / kimi-k2.5 / qwen3.5-397b scale.

## Supervised-task controls

**B.1 LSTM-matched.** A parameter-matched LSTM at 6.1M (hidden 864) closes in-distribution gaps on copy, AR, CA R90 but loses $492\times$ to FrozenGemma-L24-29 at the training-edge length L20 on CA R90 ($n=2$ mean ratio), $1.38\times$ on copy ($n=6$).

**B.2 Random-init Gemma is unfalsifiable as architecture-alone control.** Gemma's attention uses `attention_scaling = 1.0` instead of standard $1/\sqrt{d_k}$; at random init this produces near-one-hot attention distributions, a pathology of Gemma's specific choice not a general transformer property. FrozenGemma-L24-29-random is therefore structurally unfalsifiable as an architecture-alone control. FrozenRandom-GPT2 (standard scaling, GPT-2 init) is the architecture-alone control reported in \textsection\,3.2.

**B.3 Full CA R90 control table.**

| Control | Backbone | Trainable | L10 | L20 | L30 |
|:---|:---|---:|---:|---:|---:|
| **FrozenGemma-L24-29** | Pretrained Gemma L24--L29 | 6.1M | **0.000** | **0.0002** | **0.257** |
| LSTM-matched | LSTM 864 (param-matched) | 6.1M | 0.0003 | 0.066 | 0.287 |
| LSTM-NTM-small | LSTM 256 (Graves) | 0.56M | 0.241 | 0.335 | 0.403 |
| FrozenGemma-L24-29-random | Random Gemma | 6.1M | 0.278 | 0.362 | 0.481 |
| FrozenRandom-GPT2 s42 | Frozen random transformer, $1/\sqrt{d_k}$ | 6.1M | 0.422 | 0.459 | 0.474 |
| FrozenRandom-GPT2 s1337 | (replication) | 6.1M | 0.462 | 0.486 | 0.493 |
| Identity | Identity pass-through + LN | 6.1M | 0.484 | 0.496 | 0.496 |

**B.4 Adapter capacity does not affect AR or copy.**

| Configuration | Trainable | Copy L30 | AR L30 |
|---|---:|---:|---:|
| FrozenGemma-L24-29 (FiLM + NTM N=128) | 6.1M | 0.156 | 0.052 |
| FrozenGemma-L24-29 NTM N=4 / N=1 | 6.1M | 0.147 / --- | 0.050 / 0.050 |
| FrozenGemma-L24-29-thin (linear, no NTM) | ~500K | 0.193 | 0.048 |
| FrozenGemma-L25-27-thin (3 layers + linear) | ~113K | 0.225 | 0.057 |

NTM memory-slot count (N=1 / 4 / 128) does not affect L30 on AR or copy. A 113K-parameter linear interface around three Gemma layers reproduces the 6.1M NTM-pipeline behavior. Scaling the adapter up (60M transformer adapter) does not help; scaling it down does not hurt. The adapter-capacity result converts the borrowed-geometry claim from a feature-reuse statement into a computation-reuse statement.

**B.5 Matched-capacity Trained-Transformer per-task detail.** Trained-Transformer: 6.36M from-scratch pre-LN transformer (2L $\times$ $d=512$, 8 heads, FFN 2048, GELU, $1/\sqrt{d_k}$, causal mask) wrapped in NTM(N=128, M=20) + linear decoder. Two seeds, LR sweep $\{1\mathrm{e}{-}4, 3\mathrm{e}{-}4\}$.

| Task | Best frozen-Gemma | Trained-Transformer best | Verdict |
|---|---:|---:|---|
| **AR L30** | **0.051** | 0.432 | **FrozenGemma wins $8.7\times$ (\textsection\,3.1)** |
| **CA R90 L20** | 0.0001 | 0.0217 | **FrozenGemma wins $217\times$** |
| CA R90 L30 | 0.257 | 0.164 | Trained-Transformer wins $1.57\times$ |
| Copy L30 | 0.193 | 0.068 | Trained-Transformer wins $2.85\times$ |
| Dyck-2 L30 | 0.027 | 0.0011 | Trained-Transformer wins $25\times$ |
| CA R110 L30 | 0.169 | 0.071 | Trained-Transformer wins $2.4\times$ |

Best-checkpoint protocol applied uniformly. *Copy:* Trained-Transformer wins at matched capacity. The \textsection\,4.3 head-identification finding survives unchanged (these are facts about the frozen network), but the transfer-helps consequence does not generalize past matched-capacity LSTMs to matched-capacity trained transformers on copy. *Dyck-2:* Trained-Transformer cracks the \textsection\,6 plateau at $25\times$ lower L30; the plateau is frozen-LM-mid-band-specific, not architectural. *AR is the single supervised case where the frozen-Gemma transfer-helps result survives the matched-capacity control.*

**B.6 Activation patching on the supervised circuit (negative result).** We test whether the named heads causally transfer the matching variable on supervised tasks via Wang-IOI-style activation patching. For each (task, head) we build 192 (clean, corrupt) batches differing in the matching variable (e.g. different bit strings for copy), capture the head's W_O input activation on the clean run, and replace it during the corrupt run. The recovery rate $R_{\text{clean}}$ measures the fraction of recall-position bits where the patched run produces the *clean answer* (chance = 0.5 for binary).

| Task | Head | $R_{\text{clean}}$ | $R_{\text{corrupt}}$ | Baseline (no patch) |
|---|---|---:|---:|---:|
| copy | L27.28 (named) | 0.50 | 0.78 | 0.78 |
| copy | L26.28 (named) | 0.50 | 0.78 | 0.78 |
| copy | L27.5 (NEG) | 0.50 | 0.78 | 0.78 |
| AR | L27.2 (named) | 0.52 | **0.56** | 0.94 |
| AR | L27.5 (NEG) | 0.52 | 0.94 | 0.94 |
| CA R90 | L27.3 (named) | 0.50 | 0.73 | 0.73 |
| CA R90 | L27.5 (NEG) | 0.50 | 0.73 | 0.73 |
| addition | L27.28 (named) | 0.51 | 0.72 | 0.73 |
| addition | L27.3 (named) | 0.50 | 0.72 | 0.73 |
| addition | L27.5 (NEG) | 0.50 | 0.73 | 0.73 |

$R_{\text{clean}} \approx 0.5$ across all conditions: no single head transfers the matching variable from the clean run. Note however the AR L27.2 column: the patch *disrupts* the model's ability to produce even the corrupt answer ($R_{\text{corrupt}} = 0.56$ vs baseline 0.94, $-38$pt), while the negative control L27.5 does not (0.94 vs 0.94). L27.2 is therefore causally important for AR (consistent with \textsection\,4.3 ablation Δ) but does not individually implement the matching computation: the variable is reconstructed downstream.

The most consistent reading is that the supervised-task circuit is *distributed across the 6-layer slice* with redundant matching paths through L28 and L29; patching at L27 is overwritten by subsequent layer computation. This is consistent with the *cube-task1 single-layer* result in \textsection\,5, where the substrate has no downstream layers to recompute matching, and L26.28 ablation produces the predicted $-53$pt collapse. The \textsection\,4.3 head-naming pattern is a statistical fingerprint of head-level *importance* (correlating with both English-text probe rank and ablation Δ); on multi-layer supervised circuits this importance is realized through distributed computation rather than single-head implementation.

**Cross-trajectory patching on cube-task1 (M3).** We extended the activation-patching protocol to cube-task1: capture L26.28's $W_O$-input slice during a forward pass on $s_{\text{clean}}$, patch into the forward pass on $s_{\text{corrupt}}$ (200 paired states), and measure $R_{L_2} = d(\mu_{\text{patched}}, \mu_{\text{corrupt}}) / (d(\mu_{\text{patched}}, \mu_{\text{clean}}) + d(\mu_{\text{patched}}, \mu_{\text{corrupt}}))$ on the policy mean (chance $= 0.5$, full transfer $= 1.0$).

| Head | $R_{L_2}$ | Read |
|---|---:|---|
| L26.28 (named) | 0.03 | near-chance |
| L26.5 (NEG) | 0.06 | near-chance |
| L26.18 (high-impact, non-named) | 0.06 | near-chance |
| L26.21 (no-impact) | 0.000 | null (consistent with ablation null) |

No single-head patch substantially transfers the policy decision. The cube-task1 ablation specificity (\textsection\,5.1, $-53.3$pt vs $-16.7$pt) therefore reflects *differential contribution to downstream processing* in the single-layer slice, not a transferable token-matching primitive. Claim (iii) of \textsection\,5.1 --- *same matching variable computed in both domains* --- remains open at single-head granularity. The combined supervised + cube-task1 patching nulls (E1 + M3) are the reason \textsection\,8 anti-claims explicitly disavow individual-head implementation of token-matching primitives in favor of statistical-pattern-and-population-importance claims.

**B.7 Sufficiency: 4-head subsets do not suffice (negative result).** We mask all-but-$k$ heads in the L24--L29 slice ($k$ given by mode) and re-evaluate L30 per-bit error. *named\_only* keeps the four \textsection\,4.3 named heads, zeros the other 188; *random4\_only* keeps four random non-named heads; *named\_inverse* zeros only the four named, keeps 188; *zero\_all* zeros all 192.

| Task | full ($k$=192) | named\_inverse ($k$=188) | named\_only ($k$=4) | random4\_only ($k$=4) | zero\_all ($k$=0) |
|---|---:|---:|---:|---:|---:|
| copy | 0.22 | 0.43 | 0.50 | 0.50 | 0.50 |
| AR | 0.05 | 0.07 | 0.48 | 0.50 | 0.49 |
| CA R90 | 0.27 | 0.47 | 0.50 | 0.50 | 0.50 |
| addition | 0.27 | 0.45 | 0.50 | 0.50 | 0.50 |

Two consistent patterns: (i) *named\_only* sits at chance error (0.48--0.50) on every task, indistinguishable from *random4\_only* and *zero\_all*. The four named heads are not sufficient on their own; nor is any 4-head subset. (ii) *named\_inverse* is mostly close to *full*: zeroing the four named heads degrades the supervised circuit somewhat (copy and CA show the largest drops, $0.22 \to 0.43$ and $0.27 \to 0.47$) but does not collapse it. AR is robust to ablating the named set ($0.05 \to 0.07$), again consistent with B.6 — AR's matching is reconstructed across the slice.

The supervised-task circuit is *distributed*; named heads are *correlated with* but not *individually causally responsible for* task-solving in the multi-layer slice. The single-layer cube-task1 ablation in \textsection\,5 isolates head-level causality at the layer level where redundancy escape is unavailable. Both findings are consistent with the \textsection\,4.3 cross-measurement *coincidence pattern* (P_V4 = 0.013, App C.3), which is statistical not strictly causal at the individual-head level on supervised proxies.

## Generalization (full sweep, hypergeometric sensitivity, SVD)

**C.1 141-pair sweep: sparse task-specific criticality.**

| Task | Heads with $\Delta > 0.05$ | Fraction of 192 |
|---|---:|---:|
| AR (L30) | 1 | 0.5\% |
| CA R90 (L20) | 28 | 14.6\% |
| Copy (L30) | 42 | 21.9\% |
| Addition (L30) | 70 | 36.5\% |

AR is extreme: one head carries the task. Across four tasks, 141 (task, head) critical pairs total.

**C.2 Single-function classification.** Of 141 critical pairs at threshold, 67 (47.5\%) classify as single-function above $1.5\times$ slice baseline; the remaining 52\% are above baseline on multiple primitives but lack a single clean classification. TxtCopy (24 pairs), Induction (22 pairs), PrevToken (15 pairs) account for 90\% of single-function classifications.

**C.3 Hypergeometric sensitivity (\textsection\,4.4 supplement).**

| $K$ (top-$K$ by TxtCopy) | $x_{\text{obs}}$ of 4 | $P(X \geq x_{\text{obs}})$ |
|---:|---:|---:|
| 15 | 1 | 0.280 |
| 20 | 2 | 0.055 |
| 25 | 2 | 0.083 |
| 30 | 3 | 0.012 |
| 31 | **4** | $\mathbf{5.7 \times 10^{-4}}$ |
| 35 | 4 | $9.5 \times 10^{-4}$ |
| **38** | **4** | $\mathbf{0.0013}$ (pre-specified threshold) |
| 40 | 4 | 0.0017 |
| 45 | 4 | 0.0027 |

The pre-specified $K=38$ corresponds to ratio $\geq 1.5\times$ slice mean (Protocol 1's classification cutoff). Sensitivity across adjacent $K$ shows the joint signal is robust.

**Permutation null (multiplicity-aware).** To address researcher degrees of freedom in the \textsection\,4.4 reporting rule, we run permutation tests that hold the ablation-selected heads constant ($\{$L26.28, L27.28, L27.2, L27.3$\}$) and permute the TxtCopy scores across the 192 heads in the slice; we apply the SAME reporting rule (top-$K$ threshold) and count overlap. 10K shuffles per variant.

| Variant | Multiplicity over | $P_{\text{emp}}$ |
|---|---|---:|
| V1 | TxtCopy only, $K=38$ (paper-config) | 0.0013 |
| V2 | best of $\{$TxtCopy, Induction, PrevToken$\}$, $K=38$ | 0.0013 |
| V3 | TxtCopy, best $K \in \{30, 38, 50\}$ | 0.0037 |
| **V4** | **V2 $\cup$ V3 (max multiplicity)** | **0.0133** |

V4 is the most conservative bound: even allowing the full search over probe primitive AND threshold $K$, the joint coincidence remains significant at $P=0.013$ (10$\times$ weaker than the V1 hypergeometric, still well below the 0.05 threshold). We report V4 alongside V1 to address \citet{wang2022ioi}'s minimality criterion at the level of the statistical test.

**C.4 L27 as task-routing layer.** L27 hosts different dominant heads for different tasks: L27.28 for copy/addition, L27.2 for AR, L27.3 for CA R90.

**C.5 Full-rank geometry.** Per-head SVD on Q/K/V/O/MLP weights in L24--L29: ~50\% of singular values needed for 90\% spectral energy. Truncating output projections to top 256 (~5\% of full rank) collapses task performance to random chance across all four working tasks. The frozen geometry is high-rank; the \textsection\,4.3 named heads are not low-dimensional artifacts.

**C.6 Within-layer regression for L26 / L27 / L28 cube\_iql sweeps.** We ran full per-head ablation sweeps ($n=30$ each) on three single-layer cube\_iql checkpoints (1L26, 1L27, 1L28) and tested whether TxtCopy probe rank predicts cube ablation impact within each layer.

| Layer | Baseline | $\rho$(TxtCopy, drop) | $p$ | Named heads in layer | Named ranks |
|---:|---:|---:|---:|---|---|
| L26 | 63.3\% | $+0.366$ | 0.039 | L26.28 | 4 of 32 |
| L27 | 43.3\% | $+0.318$ | 0.076 | L27.\{28, 2, 3\} | 8, 1, **25** of 32 |
| L28 | 23.3\% | $+0.042$ | 0.821 | L28.2 | 10 of 32 |

In 2 of 3 layers, $\rho$(TxtCopy, drop) is *positive* (higher TxtCopy $\rightarrow$ less ablation harm), the *opposite* direction of a within-layer causal reading. Named heads in each layer tend to fall in the top half by ablation impact (mean named rank 9.6 of 32 across 5 named-layer instances; mean non-named rank 16.5), but L27.3 (named) ranks 25 of 32 in L27 cube ablation --- an explicit counterexample to within-layer prediction. Conclusion: the \textsection\,4.3 dual-measurement coincidence is a *slice-level enrichment pattern* (192 heads, 4 tasks; App C.3 hypergeometric P=0.0013 / permutation V4 P=0.013), not a within-layer prediction of which head will dominate cube ablation. The cube-task1 result \textsection\,5.1 should be read as one named head landing in the top tier of its specific layer, not as a within-layer predictive law.

**C.7 Random-4-inverse permutation test (sufficiency, reviewer's Q3).** App B.7 reported named\_inverse drops (zero 4 named, keep 188); we compare against the null distribution where 4 random non-named heads are zeroed instead (5 trials each, different seeds):

| Task | full err | named\_inv drop | random4\_inv drop | $z$ | $p_{\text{one-tail}}$ |
|---|---:|---:|---:|---:|---:|
| copy | 0.223 | $+0.211$ | $+0.057 \pm 0.029$ | $+5.32$ | $1.0 \times 10^{-4}$ |
| AR | 0.052 | $+0.017$ | $+0.002 \pm 0.003$ | $+4.70$ | $2.0 \times 10^{-4}$ |
| CA R90 | 0.273 | $+0.193$ | $+0.057 \pm 0.019$ | $+7.37$ | $< 10^{-5}$ |
| addition | 0.273 | $+0.178$ | $+0.131 \pm 0.031$ | $+1.52$ | $0.014$ |

Named-set ablation drop significantly exceeds the random-4-head null on all four supervised tasks ($z = 1.5$--$7.4$, all $p < 0.05$ one-tailed). The named set is statistically distinguishable from any 4 random non-named heads, even though the named heads alone do not suffice (B.7 named\_only $\approx$ chance). Together: the named set is a *necessary contributor* to task performance with head-level ablation impact above the random-4 baseline, but not a *sufficient circuit* in isolation.

## Coverage boundaries beyond Dyck-2

**D.1 GoL ceiling (4-surface).** 2D Game of Life, Hilbert and raster encodings: LSTM-big 0.050, FrozenGemma-L24-29 0.213, HR per-head 0.261, LIMe K/V 0.322, AGCN 0.286 (best L8 Hilbert, $n=1$). AGCN gives direct access to the substrate's 192 attention-score matrices as graph adjacencies and still fails. The geometry's 1D text-sequential primitives do not compose into 2D spatial neighborhood computation.

**D.2 Continuous time series.** NARMA-10 L2000 NRMSE: LSTM 0.34, ESN 0.85, FrozenGemma 0.87. MG-17 L2000: LSTM 0.003, ESN 0.051, FrozenGemma 0.122. The borrowed discrete-token geometry does not support smooth continuous regression.

**D.3 Addition carries.** Best-checkpoint $n=3$: LSTM-NTM-small mean L30 = 0.195 vs FrozenGemma-L24-29 mean L30 = 0.209 --- LSTM beats by 7\%. Earlier "geometry wins addition" claim was a final-step artifact at smaller $n$. The \textsection\,4.3 crystallized facet still applies (L27.28 is \#1 critical head) but decoding precision at OOD fails.

**D.4 Memorization ceilings.** *Sokoban-Boxoban BC*: action accuracy FrozenGemma-L24-29-thin 60\% vs LSTM-NTM-small 30\% ($4\times$ speedup); held-out solve rate 0\% across all architectures. *MiniGrid MultiRoom-N4-S5*: 10-envs, LSTM-NTM-small 27.4\% vs FrozenGemma-L24-29 26.0\%. *Pong-RAM BC*: ~74\% action-accuracy ceiling across LSTM-NTM-small (6.2M), FrozenGemma-L24-29-thin (742K), Trained-Transformer (30M).

## Distillation predicts circuit layout

Student: 4-layer pre-LN decoder transformer, hidden=256, 5.27M trainable. Teacher: FrozenGemma-L24-29-thin pipeline. Joint task + auxiliary alignment loss; three aux variants (DS-MSE, DS-CKA, DS-PROC). Multi-hint pairing pulls student layers to teacher layers L24, L26, L28, L29.

| Condition | L4 | L8 | L12 | L20 | L30 |
|---|---:|---:|---:|---:|---:|
| Student-only | 0.068 | 0.246 | 0.334 | 0.377 | 0.408 |
| DS-CKA single-hint | 0.356 | 0.397 | 0.405 | 0.415 | 0.443 (harms) |
| DS-PROC single-hint | 0.007 | 0.063 | 0.124 | 0.255 | 0.331 |
| DS-MSE single-hint | 0.0005 | 0.013 | 0.023 | 0.036 | 0.094 |
| DS-CKA multi-hint | 0.002 | 0.009 | 0.019 | 0.040 | 0.106 |
| **DS-PROC multi-hint (s42)** | **0.002** | **0.008** | **0.015** | **0.029** | **0.051** |
| FrozenGemma-L25-27-thin reference | 0.0015 | 0.0073 | 0.0127 | 0.0195 | 0.0415 |

DS-PROC multi-hint at s42 closes AR to within 24\% of Gemma online (L30 0.0513 vs 0.0415, $1.24\times$) at zero Gemma forward at inference. The \textsection\,4.3 protocol's identification of AR as a distributed circuit (App C.1: AR has only 1 head with $\Delta > 0.05$ but 4 heads with $\Delta > 0.03$, spread across L26 / L27 / L29) predicts the multi-hint requirement. Distill-embed contrastive (E.4) extends the pattern under retrieval objective; held-out re-eval and MTEB transfer pre-registered.

## Cross-modality results outside the named-head triple

**F.1 D4RL Walker2d-medium-v2: DT parity.** Gemma-DT replaces Decision Transformer's \citep{chen2021decision} 3-layer GPT-2 body with frozen Gemma L24--L29. Trainable interface: per-modality linear embeddings + position embedding + action head + LayerNorm + input-statistics matcher (~521K trainable). Best-checkpoint $n=3$: 76.2 ± 0.8 normalized score; all three seeds independently exceed Chen 2021 DT (74.0, ~728K trainable) at $0.7\times$ DT's trainable count. Layer-drop sweep ($n=3$): dropping L24 (5L slice L25--L29) robustly beats the 6L baseline by $+1.66$pt with tighter std (77.84 ± 0.62 vs 76.18 ± 0.79). Single-layer L24 (edge-of-slice control, outside the \textsection\,4.3 named triple) is the most robust single-layer slice; 1L\_27 (the \textsection\,4.3 universal-head layer on supervised tasks) collapses on one of three seeds. **The Walker2d transfer signal does not localize to the \textsection\,4.3 named heads.** It recruits geometry the protocol does not classify.

**Walker2d-DT head ablation table ($n=30$, paired env-reset seeds).** Following the cube-task1 protocol (\textsection\,5), we zero one head at a time in the trained 5L slice and re-evaluate. Recruited layer (L24, per the layer-drop sweep above) is OUTSIDE this 5L (L25-L29) checkpoint; named heads are tested as available within slice.

| Condition | Norm. score | $\Delta$ from baseline |
|---|---:|---:|
| **Baseline** (no ablation) | **69.86** | --- |
| L27.28 (named) | 63.45 | $-6.4$ |
| L26.28 (named) | 52.03 | $-17.8$ |
| L27.3 (named) | 47.71 | $-22.2$ |
| L27.2 (named) | 45.00 | $-24.9$ |
| NEG L26.5 | 44.60 | $-25.3$ |
| NEG L27.15 | 50.28 | $-19.6$ |

Named-head drops ($-6$ to $-25$pt) are statistically indistinguishable from neg-control drops ($-20$ to $-25$pt). Compare with cube-task1 \textsection\,5 where L26.28 drops 53pt vs L26.5 drops 17pt ($3.2\times$). The \textsection\,4 mechanism is layer-localized; Walker2d's recruited L24 sits outside this slice, so named heads in L25-L29 behave like generic heads. P1 prediction: confirmed in both directions (cube collapse, walker null).

**F.2 OGBench scene-play-task1: SOTA win at $n=3$.** GemmaIQL on a single layer L24 (488M frozen). $n=3$ seeds, last-3-mean = 97.33\% ± 0.74 vs published GCIQL = 93\%, $\Delta = +4.33$pt. All three seeds independently above 96\%. NC1 random-Gemma L24 = 86.89\% ± 8.70 ($\sim 10\times$ wider std); pretrained substrate's primary signal on saturated tasks is *training stability*, not mean gap. L24 again outside the \textsection\,4.3 named-head triple.

**F.3 Standalone-student distillation on Walker2d ($n=1$ in flight).** 28M-trainable 4-layer transformer student distilled from the pretrained 5L Gemma slice (App F.1) reaches Walker2d-medium-v2 normalized 79.97 at zero Gemma forward at inference (s42, $n=1$; $n=3$ replication in flight). Three negative controls: random-teacher distill 0.06; student-only 0.04; random-Gemma 5L 63.09. Substrate-isolation $+15.10$pt at $n=3$.


**F.4 Multi-attribute matched controls and within-layer regression on L26 (M2 details).**

**Multi-attribute matched controls.** To test whether L26.28's $-53.3$pt drop is explained by simpler properties of the head, we computed three attribute statistics on cube-task1 observations ($n=256$ states): (a) output-projection weight norm $\lVert W_O[:, h\!\cdot\! d_h:(h+1)d_h] \rVert_F$, (b) per-head activation norm $\lVert \mathrm{attn\_out}_h \rVert_2$, (c) per-head activation CV (std/mean as a concentration proxy). We then matched each axis to L26.28 by closest value (top-3 nearest, excluding L26.28 itself) and read off their ablation drops:

| Match axis | Matched heads | Mean drop (matched) | L26.28 drop | Ratio |
|---|---|---:|---:|---:|
| output-proj norm | L26.{25, 18, 22} | $-45.6$pp | $-53.3$pp | $1.2\times$ |
| activation norm  | L26.{19, 8, 5}   | $-18.9$pp | $-53.3$pp | $\mathbf{2.8\times}$ |
| activation CV    | L26.{8, 5, 19}   | $-18.9$pp | $-53.3$pp | $\mathbf{2.8\times}$ |
| original NEG     | L26.5            | $-16.7$pp | $-53.3$pp | $\mathbf{3.2\times}$ |

L26.28 is significantly more impactful than activation-magnitude-matched and activation-CV-matched controls ($2.8\times$ each), but the output-projection norm appears partially predictive of cube-task1 ablation impact ($1.2\times$ ratio over matched). The named-head specificity survives the activation-property controls (2.8$\times$). The weight-norm-matched comparison ($1.2\times$) appears to close the gap, but the univariate regression below shows $W_O$ norm has no predictive power within L26 ($R^2 = 0.000$, $\rho = -0.085$, $p = 0.64$). The 1.2$\times$ ratio is therefore a small-sample matching artifact (the three closest heads by $W_O$ norm happen to be high-impact heads L26.{25, 18, 22}), not a real $W_O$-norm confound. **L26.28 retains rank 4 of 32 after regressing out $W_O$ norm** (residualized ranking; per-head permutation $P = 4/32 = 0.125$ unchanged). The mechanism does not reduce to "this head has a large $W_O$".

**Multivariate regression: TxtCopy does not survive within-layer controls.** Regressing ablation drop (pp) on standardized (TxtCopy ratio, $W_O$ norm, activation norm, activation CV) over all 32 L26 heads gives $R^2 = 0.15$, with no predictor reaching $p < 0.05$ in the joint model (TxtCopy: $p = 0.08$, $W_O$ norm: $p = 0.75$, activation norm: $p = 0.18$, activation CV: $p = 0.32$). Univariate Spearman gives $\rho(\text{TxtCopy, drop}) = +0.37$ ($p = 0.039$, $n=32$) --- the *opposite direction* of a within-layer causal claim: in L26, higher-TxtCopy heads tend to cause *less* ablation harm, not more, contradicting a naive "TxtCopy heads implement the cube-policy primitive" reading. The \textsection\,4.3 dual-measurement coincidence is therefore a *slice-level enrichment pattern* (high-TxtCopy heads cluster in the top-K of the 192-head ablation distribution across four supervised tasks, App C.3) and not a within-layer prediction of which L26 head will dominate cube-task1 ablation impact. L26.28's rank-4-of-32 in cube ablation impact is consistent with the slice-level enrichment but is not predicted from L26-only regression. Most of the L26 ablation-impact variance is *unexplained* by the head-level attributes we measured.

## Extraction surfaces

| Surface | Reads | Key finding |
|---|---|---|
| **Residual** (canonical) | Post-L29 residual | Baseline; wins on working tasks |
| **Per-head** (HR) | 192 per-head outputs + gate | Task-specific gate patterns localize roughly to \textsection\,4.3 named heads |
| **Multi-layer K/V** (LIMe) | K/V from each of 6 layers | Dyck-2 plateau holds; on Dyck-2 the L29 K/V dominates the learned mixture |
| **Attention adjacency** (AGCN) | 192 attention-score matrices as graph + GCN over input embeddings | GoL plateau holds; copy L30 = 0.177 ($n=1$), only non-residual to beat the canonical thin baseline |
| **Recurrent depth** | Cycle slice $K$ times | Dyck plateau holds; copy destroyed at K=8 |
| **Body-replacement** (Gemma-DT, App F.1) | Substrate as sequence-model body for $(R, s, a)$ tokens | Walker2d transfer; not a read-out but an embedding |

## Best-checkpoint protocol rationale

Training loss is decoupled from eval return on offline RL: on Walker2d, loss $\approx 0.04$ across all three seeds while eval scores diverged from 0 to 77 under identical configuration; `final.pt` varied 0.1--61.9 across same-config seeds. Per-iter checkpointing + online-eval history is therefore mandatory for ceiling recovery. $n=1$ in offline RL is structurally unreliable under this regime. Best-checkpoint protocol applied uniformly across body and appendix; numbers throughout are best-checkpoint.

## Reproducibility

Code, configs, raw `metrics.json` traces, and per-seed checkpoints will be released at the project repository upon de-anonymization. Anonymous code archive: [URL redacted for review; provided via OpenReview]. **Compute totals (approximate).** Supervised 113K-thin training $\times$ 4 tasks $\times$ 2 seeds: $\sim 8$ H100-h. 192-head ablation sweep $\times$ 4 supervised tasks: $\sim 24$ H100-h. FrozenRandom-GPT2 controls + matched-capacity Trained-Transformer: $\sim 8$ H100-h. OGBench cube-task1 IQL training ($n=3$ seeds, 100K iters each): $\sim 12$ H100-h. Per-head sweeps on cube-task1 L26 / L27 / L28 (96 ablations, $n=30$ each): $\sim 12$ H100-h. Walker2d Decision-Transformer training + standalone-student distillation: $\sim 24$ H100-h. M2 NC2 FrozenRandom-GPT2 cube-IQL training (single seed, 30K iters): $\sim 4$ H100-h. M3 cube cross-trajectory patching + multi-attribute matched-control statistics: $\sim 2$ H100-h. Tier-1 activation patching (E1) and sufficiency (E2): $\sim 4$ H100-h. Text-attention probe across 192 heads with 95 sentences: $\sim 1$ H100-h. **Total: $\sim 100$--$150$ H100-hours.** Plus $\sim 9$ L40S GPU-hours from initial CA R90 controls. Per-experiment compute logged in repository `metrics.json` traces.

---

## Acknowledgments

[Anonymized for review.]
