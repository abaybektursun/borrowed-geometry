# KEYGRAFT — Full-Text Literature & Scoop-Shield Audit (2026-11-26)

Verified in full text against the HTML of *Plato's Key* (`hazyresearch.stanford.edu/blog/2026-11-25-platos-key`), Anthropic's *Returning to the Neuron Basis Parts 1 & 2* (Nov 23, 2026), Goodfire's *Interpreting Inkling 2 Mini* (Nov 20, 2026), Deus Experiments' *Chantless* (Nov 2026), and all 12 closest 2025–2026 arXiv full texts.

## 1. Anchor Protocol (*Plato's Key*, Hazy Research, Nov 25, 2026)
- **Public artifacts:** Blog post only (no arXiv paper, no GitHub repo, no dataset file released as of Nov 26, 2026).
- **Models:** 12 base dense LLMs across 8 families (1.5B–27B). Reference pairs: `Llama-3.1-8B → Qwen2.5-7B` (`35%` rotated / `57%` self-swap), `Gemma-2-9B → Qwen2.5-7B` (`43%` / `59%`), `Gemma-2-9B → Llama-3.1-8B` (`41%` / `51%`), `Llama-3.1-8B → Gemma-2-9B` (`40%` / `56%`); median `41%` vs `55%` self-swap (`73%` retention), controls `≤2.2%`, chaining `99%`, `256` PCs `74%`, dark memories `18%` recovery (`267/1,463`, controls `≤1.1%`).
- **Dataset match:** `PopQA` (`akariasai/PopQA`) has **exact 16 relations** (`capital`, `capital of`, `country`, `place of birth`, `occupation`, `sport`, `religion`, `color`, `father`, `mother`, `author`, `director`, `composer`, `producer`, `screenwriter`, `genre`), paired with `Hernandez et al. LRE` (`evandez/relations`) for mechanistic cloze cross-checks.

## 2. Full-Text Scoop-Shield Matrix (12 Adjacent Papers)

| Paper | What It Moves / Aligns | Mechanism | Cross-Family LLMs? | Causal Absent-Fact Test? | Why KEYGRAFT Is Uncontested |
|---|---|---|---|---|---|
| **Dravid et al.** (`2606.03990`, *Rosetta Neurons*) | Pretrained MLP neuron activations | Mutual top-$k$ Pearson correlation (no rotation, no weights) | Yes | No | Purely correlational; never tests causal portability or Procrustes $R$. |
| **Atlas-Alignment** (`2510.27413`) | Gemma-2-2B SAE features $\to$ subject MLP/resid activations | Row-norm Orthogonal Procrustes for retrieval & steering | Yes | No | Fits direct SAE$\to$MLP activation map for steering; zero weight transplantation, zero test of residual $R$ inducing neuron portability, zero absent-fact test. |
| **Theseus** (`2602.12952`) | Fine-tuned weight deltas $\Delta W$ | Two-sided Procrustes sandwich $P_{\text{out}}\Delta W_A P_{\text{in}}^\top$ | No (ViT / T5 only) | No | Requires fine-tune $\Delta W$ and hidden-space Procrustes $P_{\text{mid}}$; no cross-family decoder LLMs, no pretrained neurons, no absent facts. |
| **Li & Shen** (`2606.23607`) | Full-model weight symmetries for LMC | Gradient-based dual matching | No (identical arch only) | No | Explicitly lists heterogeneous architectures as open limitation (App. A). |
| **Sweeney** (`2606.31963`, NeurIPS 2026) | Residual signed-permutation gauge $B_d$ | Hungarian matching (same-base descendants) | No (cross-gen fails) | No | Same-base discrete $B_d$ only; App. E.1 notes FFN hidden units are invariant to residual gauge. |
| **ARM** (`2601.07309`) | Fine-tuned MLP neurons (index overwrite) | None (same-base identical index copy) | No (Sec. 6 excludes) | No | Requires homologous same-base checkpoints; zero geometric alignment. |
| **McCann** (`2605.24577`) | Residual SAEs & steering vectors | Orthogonal Procrustes across random seeds | No (Pythia-70M seeds) | No | Same architecture, activation steering only, zero MLP weight grafting. |
| **APM** (`2608.13596`) | Structured weight slicing + micro-interp ($\alpha\le 0.08$) | Magnitude pruning (no rotation/alignment) | No (Qwen2.5 only) | No | Same family/tokenizer, no alignment, no factual neuron transplantation. |
| **Zhou et al.** (`2608.27115`) | Residual activations across monolingual 125M models | Procrustes + span activation patching | Yes (125M) | No (30 shared facts) | Activation patching on shared facts only; zero MLP neuron or weight tests. |
| **Wenzel** (`2607.14103`) | Residual/SAE activations for agent comm | Procrustes on 50–140 anchors | Yes (8B/7B) | No | Activation channel only; zero neuron basis or weight grafting. |
| **Öz et al.** (`2502.06849`) | Pruned vision ensemble neurons | Copy + post-graft fine-tuning | No (vision) | No | Same-arch vision ensembles with fine-tuning. |
| **Hazy Research** (`2607.10034`, *MLPs are Hebbians*) | Synthetically constructed fact-storing MLP | Closed-form Hebbian construction (1 model) | No | Synthetic only | Single-model theoretical ally; does not extract or graft pretrained cross-family neurons. |

## 3. Uncontested Niche
**0/12 papers** test whether *Plato's Key*'s residual-stream rotation $(R, s)$ (a) queries the same recipient MLP neurons & MoE experts (Phase 1, including resolving the *Plato's Key* vs. *Anthropic Part 1 App. D* subject-vs-answer localization collision), or (b) enables zero-gradient **weight-level transplantation of pretrained MLP neurons** across distinct LLM families on **genuinely absent facts** (failing all 3 dark-memory checks), pitted head-to-head against `Q_{2\Pi}`-rotated hidden coordinates and rank-share-matched SVD (Phase 2).
