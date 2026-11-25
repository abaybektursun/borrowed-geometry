# SCALEREGIME — Scale vs. Routing: Clean Neurons, Basis Privilege, and Compositional Isolation Across Dense and MoE Transformers

## 0. Status, Provenance, and Design Charter

- **Status:** `DRAFT` (2026-11-24). Not frozen and not launched. Every threshold below is **provisional** until calibrated on Wave 0 control data and committed under tag `scaleregime-freeze-1` before any decisive contrast runs.
- **Study folder:** `studies/scaleregime/` (planned execution worktree: `../interp_research-scaleregime`, branch `research/scaleregime`).
- **Parent documents:** [CLAUDE.md](../../CLAUDE.md), [README.md](../../README.md), [GOLD.md](../../mining/2026-11-23/GOLD.md), [DIRECTIONS.md](../../mining/2026-11-24_meta/DIRECTIONS.md), [studies/neurons/PROGRAM.md](../neurons/PROGRAM.md), [studies/offtarget/SPEC.md](../offtarget/SPEC.md) (branch `research/offtarget`).
- **Dual objective:**
  1. **Primary (Scale & Architecture Regimes):** Separate **parameter scale** from **MoE routing sparsity** on native-MLP functional sparsity, privileged-basis strength, and causal off-target isolation across a controlled `0.6B–35B` ladder, and predict out-of-sample on a sealed second model family (`Gemma 4`).
  2. **Bridge to Reusable Computations (Modularity):** Measure whether scale or MoE routing makes internal computations modular (low off-target interference, low-rank per-module write structure, native-neuron readout/editability) so theory built here directly informs cross-checkpoint and cross-module computation reuse.
- **Speed & Meta-Improvement Charter:** Fast empirical iteration via Colab Ultra warm-kernel sessions (`cb session up` on `L4`, `A100`, `G4` 96GB, `H100`) for discovery and instrument tuning, strict frozen ephemeral runs (`cb run` / `./infra/aws_pg/pg`) for every confirmatory readout, and a mandatory post-wave Meta-Improvement Gate (§10) that upgrades theory, prunes low-information bets, and hardens instruments in code without altering frozen confirmatory rules.

---

## 1. Literature Audit, Prior Repo Measurements, and Novelty Design

### 1.1 Literature search (queries recorded; full-text gate before freeze)

**Search queries run (2026-11-24):**
- `Goodfire "Neural Networks Are Already Clean" OR "Neurons as an Interpretable Basis" Qwen3 sparsity ablation table numbers 2026`
- `Anthropic "Returning to the Neuron Basis" 2026 polysemanticity neuron basis scale dense MoE`
- `"Neurons as an Interpretable Basis" Goodfire top-320 routed neurons Qwen3.6-35B-A3B exact ablation protocol dataset`
- `"superposition" scaling with width OR "neuron sparsity" scaling dense vs MoE interpretability 2025 2026 arxiv`
- `"2510.23671" "Sparsity and Superposition in Mixture of Experts" models experiments table`
- `"2505.10465" "Superposition Yields Robust Neural Scaling" models experiments table`

**Closest published experiments (status: web summaries read; full-text reading of #1, #2, #3 is a hard gate before `scaleregime-freeze-1` per `CLAUDE.md` Provenance #7):**

| # | Work | Models & data | Metric & published numbers | Controls | How SCALEREGIME differs |
|---|---|---|---|---|---|
| 1 | Goodfire, *Neurons as an Interpretable Basis* (Nov 2026) | `Qwen/Qwen3.6-35B-A3B` (MoE: 256 experts × 512, top-8 = 4,096 active routed + 512 shared); general text + 2,734-neuron atlas | Dynamic per-token top-320 active routed neurons kept (`92.2%` active routed ablated): dense baseline loss `1.886` -> masked `1.940` (`Δloss = +0.054` nats, `+2.9%`); non-reasoning benchmarks `-1.2` to `-2.2` pp; 95% auto-interp detection | None across dense-vs-MoE ladder; no orthogonal basis-rotation control; no matched dense active-width baseline | Tests Goodfire's exact protocol as **preflight reproduction** on `Qwen3.6-35B-A3B`, then runs a controlled dense (`0.6B–32B`) vs MoE (`30B-A3B`) factorial with an **exact active-width match** (`Qwen3-1.7B` vs `Qwen3-30B-A3B`, both `d=2048, d_act=6144`), a **random orthogonal basis-rotation control**, off-target causal spillover, and a **sealed held-out cross-family prediction** on `Gemma 4` including a **within-layer parallel dense-vs-MoE test** in `gemma-4-26B-A4B`. |
| 2 | Anthropic, *Returning to the Neuron Basis* Parts 1–2 (Nov 2026) | Dense models; output-contribution readouts via J-lens + causal ablations + safety audits | `<=1%` polysemantic output contributions; approximate fixed basis across layers | Shuffled / control audits | No dense-vs-MoE scale ladder, no dynamic top-$k$ functional sparsity vs rotated basis, no off-target causal spillover scaling curve. |
| 3 | Chaudhari et al., *Sparsity and Superposition in Mixture of Experts* (`arXiv:2510.23671`, Oct 2025) | Synthetic toy MoE autoencoders (`n=100` features, `m=10` dims, `E=10` experts) | Expert utilization & monosemanticity under Xavier vs k-hot init | Init comparison | Pure toy synthetic autoencoder; zero pretrained LLMs, zero real cross-entropy loss curves, zero dense-vs-MoE frontier comparisons. |
| 4 | Liu et al., *Superposition Yields Robust Neural Scaling* (`arXiv:2505.10465`, NeurIPS 2025) | Toy autoencoders + 4 open dense LLM families | Inverse-width (`d^-1`) scaling of superposition interference & loss | Toy weak vs strong superposition | Dense models only; no MoE routing contrast, no functional neuron pruning vs rotated basis, no causal off-target ablation spillover. |
| 5 | Li & Subramani, *How Much Do Circuits Tell Us?* (`arXiv:2605.08348`, full text read in `studies/offtarget/SPEC.md`) | Gemma 2 2B, Llama 3.2 3B, Qwen3-4B, OLMo-2-1B checkpoints | Whole-component ablation accuracy (`K=10%–30%`) vs cardinality-matched random components | Random component subsets | Whole heads/MLP blocks rather than MLP neurons; no dense-vs-MoE scale ladder; no rotated-basis privilege test. |

### 1.2 Earlier measurements in this repository on the same models and quantities

Mandatory inventory per `CLAUDE.md` Pre-measurement #2:

| Study | Models | Quantity measured | Verified result & artifact | Relevance to SCALEREGIME |
|---|---|---|---|---|
| `already-clean` (`studies/already-clean/results/RESULTS.md`, `studies/neurons/PROGRAM.md`) | `Qwen/Qwen3-4B-Base`, `google/gemma-3-4b-pt`, `allenai/Olmo-3-1025-7B` | Blind-judged one-job neuron pole fraction | `0.597` (Q4B), `0.563` (G4), `0.518` (O7); cross-model judge kappa `0.07–0.18` (`S3:results/neurons/w5/verdict/metrics.json`) | Establishes why judge-only semantic labels are noisy and why SCALEREGIME anchors on objective causal/loss metrics first. |
| `neuronrw` (`studies/neuronrw/RESULTS.md`) | `Qwen3-4B-Base`, `gemma-3-4b-pt`, `Olmo-3-1025-7B` | Pole input-label vs output-token match & steering | No frozen headline (coherence gate failed); exploratory `D_w = 0.125–0.185` concentrated in literal poles | Reinforces avoiding subjective coherence judges as primary gates. |
| `instruments` E1b/E5/E6b (`studies/neurons/PROGRAM.md`) | `Qwen3-4B-Base`, `gemma-3-4b-pt`, `Olmo-3-1025-7B`, `OLMo-2-1124-7B` | Off-target mean-ablation spillover (`cross` top-50) | Near-zero on `Qwen3-4B-Base` and `gemma-3-4b-pt`; `0.074` on `Olmo-3-1025-7B` (all-position) vs `0.005` (marked-token-only) | Shows massive-activation spillover depends on architecture/recipe AND position mode; we measure both all-position and marked-token modes explicitly. |
| `offtarget` (`studies/offtarget/RESULTS.md` on `research/offtarget`) | `allenai/Olmo-3-1025-7B` (steps 320k, 560k, 1M, 1.41M) | Unrelated top-50 vs activation/write-matched random spillover | Unrelated fall rises `0.0206 -> 0.0874` (`Δ = 0.0667 [0.0493, 0.0778]`); fresh pairs: unrelated `0.0678` vs random `0.0368–0.0377` (ratio `1.8x`, not separated at `0.024` line) | Supplies our exact training-stage regime anchor and warns that random controls must match both activation magnitude and write norm closely. |
| `helixscale` (`studies/helixscale/RESULTS.md` on `research/helixscale`) | `Qwen/Qwen3-4B`, `unsloth/Llama-3.2-3B` | Curved 6D manifold vs 1D linear steering & sparse head ablation | `16–20` heads carry `97–98%` newline probability; 1D linear steering collapses `P(break)` (`0.988 -> 0.026`) while 6D hook preserves `0.983` | Demonstrates why testing **native neuron basis vs rotated basis** and **low-rank subspace vs 1D neuron** matters for real computations. |
| `rlneurons` (`mining/2026-11-24_meta/BRIEF_evidence.md`, `GOLD.md`) | `Olmo-3-1025-7B` -> `Olmo-3.1-7B-RL-Zero-Math` | Loop-neuron ablation & top-8 singular-vector re-pairing | Zeroing 1,000/352,256 neurons cuts `85–94%` of loops; re-pairing top-8 $(u_i, v_i)$ drops score `200.25 -> 157.0` | Establishes the failure-suppression vs distributed-skill asymmetry and motivates measuring write-read coupling across the ladder. |

### 1.3 Novelty-Design Intention Check (per `.claude/skills/novelty-design/SKILL.md`)

1. **Conventional version:** Run an automated LLM-judge interpretability benchmark scoring neuron monosemanticity on one or two models and plot a bar chart against an SAE.
2. **Are we doing it?** No. Automated label judges have low cross-model agreement (`kappa = 0.07–0.18` in our own `already-clean` audit) and measure text-description plausibility rather than computational modularity. The only conventional piece we include is Goodfire's exact dynamic top-320 ablation on `Qwen3.6-35B-A3B` once, strictly as a **known-answer instrument preflight check**.
3. **The intention:** Use an **exact active-width dense-vs-MoE pair** (`Qwen3-1.7B` vs `Qwen3-30B-A3B`, both `d=2048, d_act=6144`), a **random orthogonal basis-rotation control**, and a **within-layer parallel dense-vs-MoE natural experiment** (`gemma-4-26B-A4B`) to determine in <10 GPU-hours whether "already-clean sparse neurons" are caused by **parameter scale**, **MoE routing**, or **basis-independent heavy-tailed activations** — and predict the held-out `Gemma 4` family quantitatively before looking.
   - If **MoE routing** drives basis privilege and causal isolation (while dense models stay rotation-sensitive or slowly scaling): the field's "scale makes neurons clean" claim is actually an MoE routing regime shift, and modular computation editing/transport should target routed experts rather than dense MLPs.
   - If **dense width** drives a smooth power-law increase in basis privilege across `0.6B -> 32B` (matching MoE at matched total params): native neurons genuinely become a privileged, decoupled computational basis with total capacity, directly validating a predictable scale threshold for replacing SAEs with native-neuron tools.
   - If **orthogonal rotation matches native masking** (`BPR ≈ 1.0`): Goodfire's `92.2%` sparsity is a basis-invariant energy concentration property (massive activations / Zipfian norms), not native-neuron cleanliness at all.

---

## 2. Research Question, Competing Hypotheses, and Refutation Table

### Primary question
Across open pretrained/instruct transformers (`0.6B–35B`), do **native-MLP functional sparsity**, **neuron-basis privilege**, and **compositional causal isolation** arise primarily from **total parameter scale**, from **MoE sparse routing**, or from **basis-invariant activation-norm concentration** — and does a quantitative law fitted on `Qwen3` predict out-of-sample on `Gemma 4`?

### Competing hypotheses

| ID | Hypothesis | Mechanistic claim | Primary deciding observation | Observation that REFUTES it |
|---|---|---|---|---|
| **H_ROUTING** | **MoE Routing Regime** | Conditional top-$k$ routing forces structural modularity: MoE layers exhibit sharply lower masked loss $\Delta\text{NLL}_{\text{nat}}(p)$, higher Basis Privilege Ratio $\text{BPR}(p)$, higher native-neuron probe capture ratio $\text{NCR}(k)$, and lower off-target spillover $S_{\text{off}}$ than dense models matched on *both* active width (`1.7B` / `4B`) and total capacity (`32B`). Within `gemma-4-26B-A4B`, the parallel MoE branch strictly beats the co-located dense branch. | `Qwen3-30B-A3B` beats both `Qwen3-1.7B`/`4B` AND `Qwen3-32B` on $\Delta\text{NLL}_{\text{nat}}(0.90)$ and $\text{BPR}(0.90)$ by $> \tau_{\text{route}}$; `gemma-4-26B-A4B` MoE branch beats its parallel dense branch on the same tokens. | `Qwen3-32B` (dense) matches or beats `Qwen3-30B-A3B` (MoE) on $\Delta\text{NLL}_{\text{nat}}$ and $\text{BPR}$, OR within `gemma-4-26B-A4B` the MoE branch does not outperform the parallel dense branch. |
| **H_SCALE** | **Total Capacity / Width Scaling Regime** | Native-neuron cleanliness and modularity scale monotonically with total MLP width $d_{\text{tot}}$ regardless of dense vs MoE architecture; `Qwen3-30B-A3B` behaves like a `32B` dense model (not a `1.7B`/`4B` model), following one smooth scaling curve $f(d_{\text{tot}})$ that predicts `Gemma 4` (`E2B`, `E4B`, `26B-A4B`, `31B`) within pre-registered error bounds. | Dense ladder `0.6B -> 32B` shows monotonic improvement in $\Delta\text{NLL}_{\text{nat}}(0.90)$ and $\text{BPR}(0.90)$ with $\log d_{\text{tot}}$ ($R^2 > 0.85$); `30B-A3B` lies on the `32B` dense curve (residual $< \tau_{\text{scale}}$). | Dense ladder is flat or worsens with scale (slope $\le 0$ or CI includes 0), OR `30B-A3B` deviates from the dense total-parameter fit by $> 2\tau_{\text{scale}}$. |
| **H_ROTINV** | **Basis-Invariant Heavy-Tail Artifact (Boring Null)** | Apparent `90%+` functional sparsity is caused by low-dimensional or heavy-tailed residual/MLP energy concentration (including massive activations), not a privileged native neuron basis. Applying top-$k$ masking in a **random orthogonal rotation** $Q$ of the active MLP vector produces nearly the same $\Delta\text{NLL}$ as masking in the native neuron basis ($\text{BPR} \approx 1$), and top-$k$ native neurons do not beat random orthonormal basis probes ($\text{NCR}_{\text{nat}} \approx \text{NCR}_{\text{rot}}$). | $\text{BPR}(0.90) \in [0.85, 1.15]$ across models AND native top-$k$ probe AUROC lies within the 95% CI of random orthonormal basis top-$k$ AUROC. | $\text{BPR}(0.90) > 1.5$ (lower 95% CI bound) across at least 4 models AND native top-$k$ probe AUROC beats rotated top-$k$ by $> +0.05$ AUROC (lower 95% CI > 0). |
| **H_DECOUPLE** | **Regime Split (Sparsity vs. Isolation Diverge)** | Native-neuron *magnitude sparsity* ($\Delta\text{NLL}_{\text{nat}}$) improves with scale/routing, while *causal compositional isolation* ($S_{\text{off}}$) worsens or depends on architecture/norm recipe (extending `Olmo-3` vs `Qwen3`/`Gemma 3`), so clean-looking sparse neurons still collide under intervention. | $\Delta\text{NLL}_{\text{nat}}$ drops monotonically with scale/MoE while $S_{\text{off}}$ stays flat or rises (`r(ΔNLL_nat, S_off) <= 0` or opposite signs across families). | $\Delta\text{NLL}_{\text{nat}}$ and $S_{\text{off}}$ co-move tightly in the same direction across both `Qwen3` and `Gemma 4` (Spearman $\rho > 0.70$). |

**Decision named (Phase 0 Gate):**
- If **H_ROUTING** wins: native-neuron editing, pruning, and modular computation extraction (Track 3 / #1) should target MoE routed experts exclusively; dense MLPs require subspace/low-rank operators.
- If **H_SCALE** wins: we obtain a quantitative scaling threshold $d_{\text{tot}}^*$ predicting when native-neuron tools replace SAEs across dense and MoE models.
- If **H_ROTINV** wins: Goodfire's `92.2%` sparsity headline is refuted as a neuron-basis claim (it is basis-invariant energy concentration), redirecting modular editing immediately toward SVD/subspace operators (#1).
- If **H_DECOUPLE** wins: static pruning sparsity cannot proxy for causal modularity; future intervention studies must measure $S_{\text{off}}$ directly before editing.

---

## 3. Exact Models, Quantities, and Instruments

All model IDs, revisions, and architecture dimensions below were verified directly via the Hugging Face API on 2026-11-24 (`gated=False` for every model; zero hand-typed specs).

### 3.1 Model Roster (Pinned Revisions)

| Role | Model ID | Pinned SHA (prefix) | Type | $L$ | $d_{\text{model}}$ | $d_{\text{act}}$ / layer | $d_{\text{tot}}$ / layer | S3 / Source |
|---|---|---|---|---:|---:|---:|---:|---|
| **Preflight anchor** | `Qwen/Qwen3.6-35B-A3B` | `345d467b11` | MoE (`256×512`, top-8 + `512` shared) | 40 | 2048 | 4,096 routed (+512) | 131,072 (+512) | HF -> Colab G4 96GB |
| **Discovery Dense 1** | `Qwen/Qwen3-0.6B` | `c1899de289` | Dense SwiGLU | 28 | 1024 | 3,072 | 3,072 | HF -> Colab L4 |
| **Discovery Dense 2 (Active Match)** | `Qwen/Qwen3-1.7B` | `70d244cc86` | Dense SwiGLU | 28 | **2048** | **6,144** | 6,144 | HF -> Colab L4 |
| **Discovery Dense 3** | `Qwen/Qwen3-4B` | `1cfa9a7208` | Dense SwiGLU | 36 | 2560 | 9,728 | 9,728 | S3 cached (`models--Qwen--Qwen3-4B`) |
| **Discovery Dense 4** | `Qwen/Qwen3-8B` | `b968826d9c` | Dense SwiGLU | 36 | 4096 | 12,288 | 12,288 | HF -> Colab L4/A100 |
| **Discovery Dense 5** | `Qwen/Qwen3-14B` | `40c069824f` | Dense SwiGLU | 40 | 5120 | 17,408 | 17,408 | HF -> Colab A100 |
| **Discovery Dense 6 (Total Match)** | `Qwen/Qwen3-32B` | `9216db5781` | Dense SwiGLU | 64 | 5120 | 25,600 | 25,600 | HF -> Colab G4 96GB |
| **Discovery MoE (Matched Both)** | `Qwen/Qwen3-30B-A3B` | `ad44e777bc` | MoE (`128×768`, top-8) | 48 | **2048** | **6,144** | 98,304 | HF -> Colab G4 96GB |
| **Post-training control A** | `Qwen/Qwen3-4B-Base` | `906bfd4b4d` | Dense SwiGLU (Base) | 36 | 2560 | 9,728 | 9,728 | S3 cached |
| **Post-training control B** | `Qwen/Qwen3-30B-A3B-Base` | `1b75feb79f` | MoE (Base) | 48 | 2048 | 6,144 | 98,304 | HF -> Colab G4 96GB |
| **Sealed Confirmation 1** | `google/gemma-4-E2B` | `433813a669` | Dense (PLE) | 35 | 1536 | 6,144 | 6,144 | HF -> Colab L4 |
| **Sealed Confirmation 2** | `google/gemma-4-E4B-it` | `4ecc2ba63b` | Dense (PLE, IT) | 42 | 2560 | 10,240 | 10,240 | HF -> Colab L4 |
| **Sealed Confirmation 3 (Within-Layer Pair)** | `google/gemma-4-26B-A4B-it` | `4d7ae4984b` | Parallel Dense (`2112`) + MoE (`128×704`) | 30 | 2816 | 2,112 dense + routed MoE | 2,112 + 90,112 | HF -> Colab G4 96GB |
| **Sealed Confirmation 4 (Total Match)** | `google/gemma-4-31B-it` | `842da3794e` | Dense (IT) | 60 | 5376 | 21,504 | 21,504 | HF -> Colab G4 96GB |

*Architectural note:* `Qwen3-1.7B` and `Qwen3-30B-A3B` have **identical** $d_{\text{model}} = 2048$ and **identical** active MLP neurons per token ($d_{\text{act}} = 6,144$), isolating sparse routing from width. `gemma-4-26B-A4B-it` runs a dense MLP (`2,112`) and sparse MoE (`128×704`) in parallel inside every layer on the identical residual input, providing a zero-confound within-layer test.

### 3.2 Four Primary Instruments (All Residual/Activation Arithmetic in `fp32`)

For each layer $\ell \in \{0, \dots, L-1\}$, let $h_{\ell,t} \in \mathbb{R}^{d_{\text{act}}}$ be the post-activation gated MLP vector immediately before `down_proj` (for MoE: the concatenation of the $K$ routed experts' post-activation gated vectors weighted by their router probabilities $\tilde{h}_{\ell,t} = [g_1 h^{(e_1)}_{\ell,t}, \dots, g_K h^{(e_K)}_{\ell,t}]$, with shared expert kept unmasked during routed-only preflight and separately audited in full-MLP mode so every comparison is apples-to-apples).

1. **Instrument I1 — Dynamic Magnitude Masking & Basis Privilege Ratio (`BPR`)**
   - **Native masking:** At ablation fraction $p \in \{0.50, 0.75, 0.85, 0.90, 0.921875, 0.95, 0.98\}$, zero the smallest $\lfloor p \cdot d_{\text{act}} \rfloor$ coordinates of $|h_{\ell,t}|$ (and separately test output-norm weighted $|h_{\ell,t,j}| \cdot \|W_{\text{down},\ell,:,j}\|_2$, logged as secondary readout `I1_wnorm`) at every layer $\ell$ and token $t > 0$ (BOS excluded from masking to prevent attention-sink collapse, with a BOS-included sensitivity check).
   - **Metric:** Next-token cross-entropy loss increase in nats:
     $$\Delta\text{NLL}_{\text{nat}}(p) = \text{NLL}_{\text{nat}}(p) - \text{NLL}_0, \qquad \text{Rel}\Delta\text{NLL}_{\text{nat}}(p) = \frac{\Delta\text{NLL}_{\text{nat}}(p)}{\text{NLL}_0}$$
   - **Privileged-basis control (Random Orthogonal Rotation $Q_\ell$):** For each layer $\ell$ and seed $s \in \{0, 1, 2\}$, sample an exact Haar-random orthogonal matrix $Q_\ell \in O(d_{\text{act}})$ (computed via QR decomposition with sign-corrected diagonal in `fp32`, verified $\|Q_\ell^\top Q_\ell - I\|_F < 10^{-5}$; for MoE active vector of size $d_{\text{act}} \le 6,144$, or block-orthogonal per expert / fused active subspace to match active dimension identically). Rotate $z = Q_\ell h_{\ell,t}$, zero the smallest $\lfloor p \cdot d_{\text{act}} \rfloor$ entries of $|z|$, and rotate back $\hat{h}_{\ell,t} = Q_\ell^\top \text{mask}_p(z)$ before `down_proj`.
   - **Basis Privilege Ratio:**
     $$\text{BPR}(p) = \frac{\Delta\text{NLL}_{\text{rot}}(p)}{\max(\Delta\text{NLL}_{\text{nat}}(p),\, 10^{-4})}$$
     When $\text{BPR}(p) \gg 1$, sparsity is genuinely privileged in the native neuron basis. When $\text{BPR}(p) \approx 1$, sparsity is basis-invariant energy concentration.
   - **Secondary energy-matched random-neuron ablation control:** Zero a random subset of size $\lfloor p \cdot d_{\text{act}} \rfloor$ whose expected squared write norm matches the ablated native tail (verifies magnitude-ranking beats random selection at equal norm).

2. **Instrument I2 — Native-Neuron vs. Rotated-Basis & Full-Subspace Readout Efficiency (`NCR`, Bridge to #1)**
   - **Object:** Four fixed held-out binary/domain classification suites on identical text windows (512 train / 512 held-out test passages per suite, disjoint documents, zero overlap with I1 corpus): (a) Code vs. Prose, (b) Math Reasoning vs. Non-Math Prose, (c) Formal/Academic vs. Conversational, (d) Syntax/Clause-Depth structural contrast.
   - **Measurement:** At normalized depths $\ell/L \in \{0.25, 0.50, 0.75\}$ (nearest integer layer), extract token-mean and last-token post-activation MLP vectors $h_\ell$ in `fp32`. Fit $\ell_2$-regularized logistic probes (regularization chosen strictly on train 5-fold CV) using:
     - Top-$k$ native MLP neurons ranked on train by univariate Fisher score ($k \in \{1, 4, 16, 64\}$) -> $\text{AUROC}_{\text{nat}}(k)$
     - Top-$k$ coordinates in random orthogonal basis $Q_\ell h_\ell$ (3 seeds) -> $\text{AUROC}_{\text{rot}}(k)$
     - Full residual-stream / full MLP linear probe -> $\text{AUROC}_{\text{full}}$
   - **Metric:** Native Capture Ratio $\text{NCR}(k) = \frac{\text{AUROC}_{\text{nat}}(k) - 0.5}{\max(\text{AUROC}_{\text{full}} - 0.5,\, 0.05)}$ and Native Advantage $\Delta\text{AUROC}_{\text{nat-rot}}(k) = \text{AUROC}_{\text{nat}}(k) - \text{AUROC}_{\text{rot}}(k)$.
   - **Causal intervention check (Principle 7):** On a 64-item subset per task, steer along the top-$k$ native neurons vs rotated directions vs full probe direction at matched $\ell_2$ residual norm ($\alpha \in \{0.5, 1.0, 2.0\} \times \text{median residual norm}$), measuring log-odds shift of target-domain tokens with saved real prompts and top tokens.

3. **Instrument I3 — Compositional Causal Isolation / Off-Target Spillover (`S_off`, Extending `OFFTARGET` & Bridging to #1)**
   - **Object:** At three normalized depths $\ell_T / L \in \{0.25, 0.50, 0.75\}$, sample $N_{\text{pair}} = 48$ disjoint pairs of active target neurons $(A, B)$ with non-overlapping top-32 triggering contexts (min cosine similarity of contexts $< 0.1$).
   - **Attribution set:** For each target $A$, identify its top-$m$ ($m = 32$) upstream MLP neurons (layers $<\ell_T$) by gradient × activation attribution $\bar{a}_{u \to A}$ on $A$'s top-32 contexts (reusing the verified `fp32` attribution pattern from `studies/offtarget`).
   - **Interventions (both all-position and marked-token-only modes logged):**
     - `own`: mean-ablate $A$'s top-$m$ drivers while evaluating $A$ -> fractional drop $F_{\text{own}}$ (positive control; must exceed `0.20`).
     - `cross`: mean-ablate $B$'s top-$m$ drivers while evaluating $A$ -> fractional drop $F_{\text{cross}}$.
     - `rand_matched`: mean-ablate $m$ random upstream neurons matched on layer AND within `±10%` on both summed mean $|\bar{a}|$ AND summed write norm $\|\bar{a}_j W_{\text{down},:,j}\|_2$ (fixing the exact `studies/offtarget` audit gap!).
   - **Metric:** Compositional Spillover $S_{\text{off}} = \text{median}(F_{\text{cross}} / \max(F_{\text{own}}, 0.05))$ and Excess Spillover $\Delta S_{\text{off}} = \text{median}(F_{\text{cross}} - F_{\text{rand\_matched}})$. Lower $S_{\text{off}}$ = stronger modular isolation.

4. **Instrument I4 — Computational Effective Rank & Write-Read Coupling (`r_eff`, Bridge to #1 Modularity)**
   - **Object:** Per layer $\ell$ on the I1 corpus (256 passages × 256 tokens), compute in `fp32`:
     - Effective participation rank of active MLP writes $W_{\text{down},\ell} h_{\ell,t}$: $r_{\text{eff}} = \exp\big(-\sum_i p_i \ln p_i\big)$ where $p_i = \sigma_i^2 / \sum_j \sigma_j^2$, normalized by $d_{\text{model}}$ ($r_{\text{eff}} / d_{\text{model}}$).
     - Activation kurtosis / Gini coefficient of per-token neuron write norms $\|h_{\ell,t,j} W_{\text{down},\ell,:,j}\|_2$ (separating heavy-tailed massive-activation outliers from broad sparse coding).
     - For MoE models: expert-conditional effective rank (effective rank of a single routed expert's writes vs pooled layer writes) and Jaccard overlap of active experts across the 4 I2 domains.

---

## 4. Data, Splits, and Forward-Condition Parity

- **I1 & I4 Corpus (Language Modeling):** Disjoint 256-token non-overlapping windows drawn from `wikitext-2-raw-v1` (test split) + `FineWeb-Edu` / public C4/Pile-style validation slice (already on S3 `datasets/hf/hub/` or pinned HF revision with SHA-256 manifest committed before Wave 1).
  - **Discovery / calibration split:** 64 windows (16,384 tokens) — used for preflight, variance sizing, and freezing thresholds.
  - **Confirmatory evaluation split:** 128 windows (32,768 tokens), strictly disjoint documents, sealed until freeze.
  - **Forward-condition parity:** Exact same raw UTF-8 strings fed to every model; because tokenizers differ between Qwen3 and Gemma 4, report BOTH **nats per token** (primary within-family and Goodfire preflight unit) AND **bits per UTF-8 byte (`bpb`)** (exact tokenizer-invariant cross-family unit!).
- **I2 Corpus (Probing & Steering):** 4 domain pairs × 512 train + 512 held-out test passages (fixed length 128 tokens), SHA-256 hashed manifest committed in `studies/scaleregime/manifests/`.
- **I3 Corpus (Spillover):** 2,048 passages (256 tokens each) scanned once per model to harvest top-32 contexts per target neuron; 64 disjoint evaluation passages for mean-activation computation.
- **No contamination / no leakage:** All model scaling-law fits (predicting `Gemma 4` from `Qwen3`) are fitted exclusively on `Qwen3` discovery models and committed with a freeze SHA before any `Gemma 4` model is downloaded or executed.

---

## 5. Controls, Validity Gates, and Registered Failing Inputs

Every instrument readout MUST report **three numbers before unblinding** (`CLAUDE.md` Instruments #4); if any is missing or fails, the artifact is stamped **`VOID`** and cannot support any claim:

| Gate ID | Applies to | Lower bound | Upper bound | `VOID` / Failure branch | Registered failing input (tested in `dryrun.py` & `gates.py`) |
|---|---|---|---|---|---|
| **G_IDENT** | All (I1–I4) | $\|\text{NLL}(p=0) - \text{NLL}_0\| = 0$ | $< 10^{-5}$ nats (`fp32` hook identity) | `VOID`: hook alters unmasked forward pass | Inject a `1e-3` additive perturbation into the identity hook; assert gate trips `VOID`. |
| **G_POS_I1** | I1 | $\Delta\text{NLL}_{\text{nat}}(0.99) > 0.50$ nats (extreme ablation must break model) | $\Delta\text{NLL}_0 < 15.0$ nats (non-NaN, finite logits) | `VOID`: hook failed to attach to live MLP / MoE modules | Attach hook to a dummy unused module; assert $\Delta\text{NLL}(0.99) = 0$ trips `VOID`. |
| **G_ORTHO** | I1, I2 | $\|Q_\ell^\top Q_\ell - I\|_F < 10^{-5}$ AND $\Delta\text{NLL}_{\text{rot}}(p=0) < 10^{-5}$ | Same | `VOID`: rotation matrix not orthogonal or breaks unmasked pass | Pass non-orthogonal matrix $Q + 0.05 I$; assert gate trips `VOID`. |
| **G_PREFLIGHT** | Wave 0 (`Qwen3.6-35B-A3B`) | Goodfire top-320 (`p=0.9219`) $\text{Rel}\Delta\text{NLL}_{\text{nat}} \in [0.015, 0.060]$ (published `+2.9%`) | Upper bound `0.060` (catches inverted mask / wrong tensor axis) | `VOID`: halt ladder; debug MoE hook/router weighting before proceeding | Invert mask (keep *smallest* 320 instead of largest); assert $\text{Rel}\Delta\text{NLL} \gg 0.060$ trips `VOID`. |
| **G_POS_I2** | I2 | Full residual probe $\text{AUROC}_{\text{full}} \ge 0.85$ on at least 3/4 domains | Shuffled-label probe $\text{AUROC}_{\text{shuf}} \in [0.45, 0.55]$ | `VOID`: probe pipeline broken or label leakage | Pass true labels into shuffled branch; assert $\text{AUROC}_{\text{shuf}} > 0.55$ trips `VOID`. |
| **G_MATCH_I3** | I3 | `rand_matched` matches `cross` within `±10%` on summed $|\bar{a}|$ AND write norm on $\ge 85\%$ of pairs | `own` drop $F_{\text{own}} \ge 0.20$ AND `identity` (ablate 0 neurons) $< 10^{-5}$ | `VOID`: unmatched control or dead attribution | Pass unstratified random neurons (violates `±10%` energy match); assert gate trips `VOID`. |
| **G_SAMPLES** | All | Saved real samples file exists with $\ge 2$ tokens/prompts per arm (1 low-loss / correct, 1 high-loss / wrong), prompt text, gold token, top predicted token, `p(' A')`/`p('A')` where applicable, and exact token probabilities | Validated JSONL split strictly on `\n` (never `.splitlines()`) | `VOID`: number unquotable without verified samples | Omit sample file or inject U+2028 line separator; assert parser/gate handles or trips `VOID`. |

---

## 6. Metrics, Statistical Plan, and Provisional Decision Rules

*(Exact numerical margins $\tau_{\text{route}}, \tau_{\text{scale}}$ will be calibrated on Wave 0 + Wave 1 control variance and frozen at `scaleregime-freeze-1` before Wave 2–4.)*

- **Intervals:** Paired 10,000-draw cluster bootstrap over documents (I1, I2, I4) or disjoint neuron pairs (I3), reporting median/mean with 95% BCa/percentile intervals. Every task/model uses a distinct deterministic SHA-256-derived seed (preventing the byte-sum seed collision recorded in `meta/META.md` 2026-11-12).
- **Multiplicity:** Benjamini-Hochberg FDR at $q = 0.05$ across secondary depth/domain cells; headline verdict computed strictly from the 4 frozen primary contrasts below.
- **Primary Frozen Contrasts (evaluated at $p = 0.90$ and $p = 0.9219$ in both nats/tok and bits/byte):**
  1. **C1 (Basis Privilege — tests `H_ROTINV`):** Median $\text{BPR}(0.90)$ across the 7 `Qwen3` models. `H_ROTINV` is **refuted** if lower 95% CI of $\text{BPR}(0.90) > 1.50$ on $\ge 4$ of 7 models AND $\Delta\text{AUROC}_{\text{nat-rot}}(16) > +0.05$ (lower CI $> 0$). `H_ROTINV` **holds** if $\text{BPR}(0.90) \in [0.85, 1.15]$ on $\ge 5$ of 7 models.
  2. **C2 (Active-Matched & Total-Matched Routing Contrast — separates `H_ROUTING` vs `H_SCALE`):**
     - Active-width pair: `Qwen3-30B-A3B` vs `Qwen3-1.7B` (identical $d=2048, d_{\text{act}}=6144$) and vs `Qwen3-4B`.
     - Total-param pair: `Qwen3-30B-A3B` vs `Qwen3-32B`.
     - `H_ROUTING` wins if `30B-A3B` beats BOTH `1.7B`/`4B` AND `32B` on $\text{Rel}\Delta\text{NLL}_{\text{nat}}(0.90)$ (lower CI of difference $> \tau_{\text{route}}$, provisional `0.02`) AND on $\text{BPR}(0.90)$.
     - `H_SCALE` wins if dense `0.6B -> 32B` exhibits a monotonic log-linear slope with $R^2 > 0.85$ AND `30B-A3B` sits within `±0.02` of the `32B` dense prediction.
  3. **C3 (Within-Layer Parallel Natural Experiment — sealed `google/gemma-4-26B-A4B-it`):** Masking the MoE branch alone vs the co-located Dense branch alone at equal ablation fraction $p = 0.90$ (normalizing by each branch's unmasked residual write norm!). Directly tests `H_ROUTING` at zero architecture/training/depth confound.
  4. **C4 (Out-of-Sample Cross-Family Prediction — sealed `Gemma 4`):** Fit a simple 2- or 3-parameter scaling model on `Qwen3` (`0.6B–32B` + `30B-A3B`):
     $$\log \text{Rel}\Delta\text{NLL}_{\text{nat}}(p) = \beta_0 + \beta_1 \log d_{\text{tot}} + \beta_2 \log\!\left(\frac{d_{\text{tot}}}{d_{\text{act}}}\right)$$
     (where $\log(d_{\text{tot}} / d_{\text{act}}) = 0$ for dense models and $\log(16) = 2.77$ for `Qwen3-30B-A3B`!). Freeze $(\hat{\beta}_0, \hat{\beta}_1, \hat{\beta}_2)$ by git commit BEFORE running `Gemma 4`, then predict `gemma-4-{E2B, E4B-it, 26B-A4B-it, 31B-it}` in bits/byte (`bpb`). **Predictive pass:** out-of-sample $R^2 > 0.75$ and rank-order Spearman $\rho = 1.0$ across the 4 held-out `Gemma 4` models.
  5. **C5 (Compositional Isolation & Modularity Bridge — tests `H_DECOUPLE`):** Compare $S_{\text{off}}$ and $\Delta S_{\text{off}}$ across `Qwen3-{1.7B, 4B, 32B, 30B-A3B}` and `gemma-4-{E4B-it, 26B-A4B-it, 31B-it}`, plus check correlation between `BPR(0.90)`, $S_{\text{off}}$, and `r_eff / d_model`.

---

## 7. Threats to Validity

| Threat | Effect on result | Mitigation built into spec |
|---|---|---|
| **Tokenizer mismatch (`Qwen3` vs `Gemma 4`)** | Nats/token are not comparable across vocabularies (`151,936` vs `262,144`). | Primary cross-family unit is **bits per UTF-8 byte (`bpb`)** on identical UTF-8 strings; nats/token used within-family and for Goodfire preflight. |
| **BOS / Attention-sink collapse under masking** | Masking BOS MLP activations destroys massive-activation sinks and inflates $\Delta\text{NLL}$ artificially. | Exclude position 0 (BOS) from masking by default; log BOS-included as a sensitivity column. |
| **MoE shared expert confound** | `Qwen3.6-35B-A3B` has a 512-dim shared dense expert; `Qwen3-30B-A3B` has none; `gemma-4-26B-A4B` has a 2,112-dim parallel dense branch. | Log routed-only AND full-MLP (routed + shared/parallel) separately; in `gemma-4-26B-A4B`, normalize branch $\Delta\text{NLL}$ by each branch's residual write norm. |
| **Instruct vs. Base post-training confound** | `Qwen3-32B` is instruct; `Qwen3-0.6B..14B` have both. | Keep the entire primary ladder on matching instruct releases (`Qwen3-*` with thinking disabled, `gemma-4-*-it`), PLUS run paired Base-vs-Instruct controls (`Qwen3-4B-Base` vs `4B`, `Qwen3-30B-A3B-Base` vs `30B-A3B`). |
| **Massive-activation neurons biasing random controls** | Unmatched random neurons understate spillover (`studies/offtarget` audit). | `G_MATCH_I3` enforces `±10%` match on BOTH summed $|\bar{a}|$ AND summed write norm on $\ge 85\%$ of pairs, otherwise `VOID`. |
| **GPU memory / OOM on 30B–35B models** | 32B bf16 needs ~64 GB VRAM; exceeds L40S (48 GB). | Run 0.6B–14B on Colab `L4`/`A100` or AWS `g6e.2xlarge` (L40S 48 GB); run 26B–35B exclusively on Colab Ultra `G4` (96 GB, `8.9 CU/hr`) or `A100`/`H100` (80 GB) with zero quantization (exact bf16 weights, fp32 hook math). |
| **Post-hoc goalpost moving via Meta-Improvement** | Iterating on the spec could contaminate confirmatory results. | Hard wall between **Immutable Frozen Core** (sealed `Gemma 4` + frozen contrasts C1–C5) and **Dated Meta-Amendments** (§10). Any post-freeze rule change is labeled `EXPLORATORY` while the frozen rule still decides the headline. |

---

## 8. Fast Infrastructure & Execution Architecture

Per `CLAUDE.md` Machine & Money rules, the laptop runs git, dry runs without weights, and JSON analysis only. All forward passes run in the cloud.

### 8.1 Dual-Backend Strategy (Speed + Reliability)

1. **Colab Ultra CLI (`infra/colab/cb`, on branch `infra/colab`, merged into `research/scaleregime`):**
   - **Why primary:** Gives single-GPU **96 GB `G4`** (`8.9 CU/hr`, `~$0.89/hr`) and **80 GB `A100`** (`7.0 CU/hr`, `~$0.70/hr`) / **`H100`** (`18.0 CU/hr`, `~$1.80/hr`) — fits `30B–35B` models in unquantized `bf16` on ONE GPU with zero sharding overhead — AND provides **warm-kernel persistent sessions (`cb session up`)** for ~10–30 second trial-and-error cycles during Wave 0/Wave 1 development.
   - **Pre-flight check:** `./infra/colab/cb usage` to verify CU runway before launching; every job uses `--max-cu` and `--hours` caps and writes the standard S3 artifact contract to `s3://pg-lineage-769063704696/results/scaleregime/<wave>/<attempt>/`.
   - **TPU option (`V6E1` 32GB, `3.5 CU/hr`):** Held as fallback only for pure JAX/PyTorch-XLA batch sweeps if GPU capacity blocks; PyTorch/HF hooks run natively and fastest on `L4`/`A100`/`G4`/`H100`.
2. **AWS Playground (`./infra/aws_pg/pg`, AWS profile `fuelos`, region `us-east-1`):**
   - **When to use:** Parallel fanout of 0.6B–14B models (`g6e.2xlarge` L40S 48 GB, using S3-cached `Qwen3-4B` / `Qwen3-4B-Base`) or unattended multi-hour confirmatory sweeps with EventBridge self-termination. Never launch with a single instance type if capacity is tight (specify fallback list per `meta/META.md` 2026-11-24).
3. **Vast.ai:** Reserved strictly as a contingency if both Colab `G4`/`A100`/`H100` and AWS `g6e` hit capacity walls.

### 8.2 Modular Code Layout (Zero Monolith Sprawl)

Before Wave 0 GPU launch, create cleanly in worktree `../interp_research-scaleregime` (branch `research/scaleregime`):
- `studies/scaleregime/lib/hooks.py` — unified `fp32` MLP/MoE capture, native magnitude masking, exact Haar-orthogonal rotation masking, and `gemma-4-26B-A4B` parallel branch hook (with `selfcheck()` on tiny synthetic tensors).
- `studies/scaleregime/lib/instruments.py` — I1 (`BPR`), I2 (`NCR`), I3 (`S_off`), I4 (`r_eff`) with incremental per-checkpoint S3 artifact flushing (`metrics.json`, `samples/<arm>.jsonl`, `controls.json`).
- `studies/scaleregime/lib/gates.py` — all 7 gates (`G_IDENT`..`G_SAMPLES`) + `--failing-input <gate_id>` harness verifying every gate fails on its registered bad input.
- `studies/scaleregime/dryrun.py` — full laptop pipeline test on synthetic 2-layer dense + 2-layer 4-expert MoE tiny models (`<30 s`, zero downloads), producing sample JSONLs and verifying every gate passes on clean input and trips `VOID` on every failing input.

---

## 9. Runbook, Waves, and Blind Protocol

| Wave | Goal & Novelty Intention | Models & Hardware | Est. Compute | Gate to Advance |
|---|---|---|---:|---|
| **Wave -1 (Local)** | Full-text read of Goodfire (Nov 2026), Anthropic (Nov 2026), `2510.23671`; build `lib/` + `dryrun.py`; pass all 7 gate failing-input tests; commit manifests. | Laptop (0 GPU) | `0` GPU-h | `dryrun.py` green, 7/7 failing inputs trip `VOID`, full-text notes logged in `LITERATURE.md`. |
| **Wave 0 (Preflight & Warm-Kernel Calibration)** | **Known-answer reproduction + fastest decisive kill test:** Reproduce Goodfire's `Qwen3.6-35B-A3B` top-320 loss (`+2.9%` / `+0.054` nats) AND immediately run our **orthogonal rotation control (`BPR`)** on `Qwen3.6-35B-A3B`, `Qwen3-1.7B`, and `Qwen3-30B-A3B` on the 64-window calibration split. | Colab Ultra `G4` (96GB) warm session (`Qwen3.6-35B-A3B`, `Qwen3-30B-A3B`) + `L4` (`Qwen3-1.7B`) | `~1.0–1.5` GPU-h (`~10–13` CU) | `G_PREFLIGHT`, `G_IDENT`, `G_ORTHO`, `G_SAMPLES` pass; samples opened and logged in `JOURNAL.md`; **Meta-Gate M0** runs; thresholds frozen at **`scaleregime-freeze-1`**. |
| **Wave 1 (Discovery Ladder — Qwen3)** | Run I1 (`BPR`), I2 (`NCR`), I4 (`r_eff`) across full `Qwen3` ladder (`0.6B, 1.7B, 4B, 8B, 14B, 32B, 30B-A3B`) + Base-vs-Instruct controls (`4B-Base`, `30B-A3B-Base`) on the 128-window confirmatory split. | Parallel: Colab `L4`/`A100` or AWS `g6e` (0.6B–14B) + Colab `G4` 96GB (`32B`, `30B-A3B`, `30B-A3B-Base`) | `~2.5–3.5` GPU-h (`~20–28` CU) | All gates pass; samples audited; fit parametric law $(\hat{\beta}_0, \hat{\beta}_1, \hat{\beta}_2)$ on `Qwen3` ONLY; **Meta-Gate M1** runs; commit blind numeric predictions for `Gemma 4` (`scaleregime-pred-gemma4`). |
| **Wave 2 (Compositional Isolation I3 — Qwen3)** | Run I3 (`S_off`, $\Delta S_{\text{off}}$ with `±10%` energy & write-norm matched random controls) on `Qwen3-{1.7B, 4B, 32B, 30B-A3B}` to test `H_DECOUPLE` and link sparsity to modular editability (#1 bridge). | Colab `L4` (`1.7B, 4B`) + `G4` 96GB (`32B, 30B-A3B`) | `~1.5–2.0` GPU-h (`~12–16` CU) | `G_MATCH_I3` passes ($\ge 85\%$ matched pairs); samples audited; **Meta-Gate M2** runs; commit blind `S_off` predictions for `Gemma 4`. |
| **Wave 3 (Unblind Once — Sealed Gemma 4 Cross-Family & Within-Layer Test)** | Download and run sealed `google/gemma-4-{E2B, E4B-it, 26B-A4B-it, 31B-it}` (I1, I2, I3, I4) + the **within-layer parallel dense-vs-MoE contrast** in `26B-A4B-it`. Fill Prediction Grid (§11) once. | Colab `L4` (`E2B, E4B-it`) + `G4` 96GB (`26B-A4B-it, 31B-it`) | `~2.0–2.5` GPU-h (`~16–20` CU) | All gates pass; Prediction Grid filled; **Meta-Gate M3** runs; independent second-model `result-review` audit before closeout. |
| **Wave 4 (Adaptive Bridge to #1 — Triggered by Wave 1–3 Winner)** | **Pre-specified pivot:** (a) If `H_ROUTING` wins -> test zero-training **modular expert/subspace transplant or composition** on `Qwen3-30B-A3B` / `gemma-4-26B-A4B`; (b) If `H_SCALE` wins -> run `Olmo-3-7B` checkpoint trajectory (`T_12..T_15`) uniting training-stage and width laws; (c) If `H_ROTINV` wins -> immediately pivot to Pick #1 Stage 1 (`Search-R1` PPO vs GRPO top-8 singular-subspace canonicality, `~2` GPU-h). | Dedicated wave amendment `SPEC_AMEND_W4.md` | `~2.0` GPU-h (optional, budgeted separately) | Separate pre-registered mini-freeze before launch. |

**Total core budget (Waves 0–3):** `~7.0–9.5` GPU-hours (`~58–77` Colab CU, i.e., `~$6–$8` at `$0.10/CU`, or `$8–$14` mixed Colab + AWS `g6e`).

---

## 10. Meta-Improvement Engine (Self-Improving Spec & Fast Trial-and-Error Protocol)

This spec is designed to **improve its own execution speed, theoretical sharpness, and experimental bets after every wave** without violating pre-registration rules.

### 10.1 Hard Separation Rule (Prevents p-hacking while maximizing speed)
- **Frozen Core (Immutable after `scaleregime-freeze-1`):** Hypotheses (§2), primary contrasts C1–C5 (§6), validity gates (§5), sealed `Gemma 4` holdout (§3.1), and empty Prediction Grid (§11).
- **Meta-Evolution Layer (Updated at every Meta-Gate `M0, M1, M2, M3`):** Speed/caching tooling, warm-kernel workflows, candidate scaling equations, Wave 4 bridge design, and newly discovered confounds promoted to code-level assertions. Every update is appended to `studies/scaleregime/META_LOG.md` (and synced to `meta/META.md` per `CLAUDE.md` Process #7) as a dated, immutable record.

### 10.2 Mandatory 10-Minute Meta-Gate Checklist (After Every Wave)

At the end of Wave $w \in \{0, 1, 2, 3\}$, the coordinating agent MUST execute four concrete operations before launching Wave $w+1$:

1. **Speed & Trial-and-Error Audit (Telemetry -> Code Fix):**
   - Record three numbers from `heartbeat.jsonl` / `dmon.log`: (i) minutes from decision to first GPU second, (ii) GPU utilization %, (iii) seconds per model per instrument.
   - Identify the single largest time sink (e.g., weight download latency, unbatched token passes, repeated QR orthogonalization, cold VM restart) and **fix it in code immediately** (e.g., cache orthogonal $Q_\ell$ across batches, keep warm `cb session` alive across same-size models, batch forward hooks, stream weights once). Never accept a slow loop twice.
2. **Bayesian Bet Re-Ranking & Early Kill:**
   - Update explicit subjective probabilities `P(H_ROUTING)`, `P(H_SCALE)`, `P(H_ROTINV)`, `P(H_DECOUPLE)` in `META_LOG.md` after reading Wave $w$'s verified numbers and samples.
   - **Fast-Kill Rule (Wave 0):** If `Qwen3.6-35B-A3B` and `Qwen3-30B-A3B` BOTH show `BPR(0.90) < 1.15` on Wave 0 (meaning Goodfire's sparsity is basis-invariant energy concentration!), **skip** redundant intermediate dense sizes (`8B, 14B`), run only `{0.6B, 4B, 32B, 30B-A3B}` + `gemma-4-26B-A4B-it` to nail the `H_ROTINV` result in `<3` GPU-h total, and reallocate saved compute directly to **Wave 4(c)** (Pick #1 RL operator canonicality)!
   - **Fast-Focus Rule (Wave 1):** If `Qwen3-30B-A3B` shows a dramatic gap over `Qwen3-32B` (`H_ROUTING` > 0.80 posterior), expand Wave 3's **within-layer `gemma-4-26B-A4B-it` dissection** (adding expert-level ablation & domain routing overlap) while keeping total GPU-hours flat.
3. **Theory Construction Upgrade:**
   - Ask: *"What exact 2-parameter equation or mechanistic quantity explains Wave $w$'s residuals?"* (For example: active-to-total ratio $d_{\text{tot}}/d_{\text{act}}$, activation kurtosis, write-norm Gini, or massive-activation share).
   - Register one new falsifiable numerical prediction for Wave $w+1$ in `META_LOG.md` *before* running Wave $w+1$ — turning every wave into a held-out test of our evolving theory, not just a data dump.
4. **Instrument & Failure Hardening (Code, Never Prose):**
   - Any unexpected behavior seen in the saved samples (`samples/<arm>.jsonl`) becomes a unit test in `dryrun.py` and a failing input in `gates.py` before the next wave runs.

---

## 11. Empty Prediction Grid (To Be Filled Once at Unblinding)

*Every cell starts empty. `Qwen3` discovery cells are filled after Wave 1/2; `Gemma 4` prediction column is committed at tag `scaleregime-pred-gemma4` BEFORE Wave 3 launches; `Gemma 4` observed column is filled once after Wave 3.*

| Model | Family / Role | $\text{NLL}_0$ (bpb) | $\text{Rel}\Delta\text{NLL}_{\text{nat}}(0.90)$ | $\text{BPR}(0.90)$ [95% CI] | $\text{NCR}(16)$ / $\Delta\text{AUROC}_{\text{nat-rot}}(16)$ | $S_{\text{off}}$ / $\Delta S_{\text{off}}$ | $r_{\text{eff}}/d$ | Blind Pred (`bpb` $\text{Rel}\Delta$) | Gate Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.6-35B-A3B` | Preflight MoE | — | — | — | — | — | — | Goodfire `~0.029` (nats) | PENDING |
| `Qwen3-0.6B` | Qwen Dense | — | — | — | — | — | — | — | PENDING |
| `Qwen3-1.7B` | Qwen Dense (`d=2048, d_act=6144`) | — | — | — | — | — | — | — | PENDING |
| `Qwen3-4B` | Qwen Dense | — | — | — | — | — | — | — | PENDING |
| `Qwen3-4B-Base` | Base Control | — | — | — | — | — | — | — | PENDING |
| `Qwen3-8B` | Qwen Dense | — | — | — | — | — | — | — | PENDING |
| `Qwen3-14B` | Qwen Dense | — | — | — | — | — | — | — | PENDING |
| `Qwen3-32B` | Qwen Dense (Total Match) | — | — | — | — | — | — | — | PENDING |
| `Qwen3-30B-A3B` | Qwen MoE (`d=2048, d_act=6144`) | — | — | — | — | — | — | — | PENDING |
| `Qwen3-30B-A3B-Base` | Base MoE Control | — | — | — | — | — | — | — | PENDING |
| `gemma-4-E2B` | **Sealed** Gemma Dense | — | — | — | — | — | — | *commit pre-W3* | PENDING |
| `gemma-4-E4B-it` | **Sealed** Gemma Dense | — | — | — | — | — | — | *commit pre-W3* | PENDING |
| `gemma-4-26B-A4B-it` (Dense branch) | **Sealed** Within-Layer Dense | — | — | — | — | — | — | *commit pre-W3* | PENDING |
| `gemma-4-26B-A4B-it` (MoE branch) | **Sealed** Within-Layer MoE | — | — | — | — | — | — | *commit pre-W3* | PENDING |
| `gemma-4-31B-it` | **Sealed** Gemma Dense (Total Match) | — | — | — | — | — | — | *commit pre-W3* | PENDING |

---

## 12. Artifacts, Sample Paths, Figures, and Closeout Rules

- **Fixed artifact root per wave:** `studies/scaleregime/results/<wave>/<attempt>/` mirrored to `s3://pg-lineage-769063704696/results/scaleregime/<wave>/<attempt>/`:
  - `metrics.json` (single source of truth for every printed number)
  - `controls.json` (identity, positive control, orthogonal-norm check, match rates)
  - `verdict.json` (computed strictly from gate results and frozen rules)
  - `samples/<model_slug>_<instrument>.jsonl` (real prompts, gold tokens, top tokens, probabilities, 1 low-loss & 1 high-loss per arm)
  - `figures/` (`fig1_sparsity_bpr_ladder.{png,pdf}`, `fig2_dense_vs_moe_within_layer.{png,pdf}`, `fig3_probe_capture_and_spillover.{png,pdf}`, `fig4_gemma4_blind_prediction.{png,pdf}` — each generated by script from `metrics.json`, with the null drawn on the panel)
- **Claims Ledger:** `studies/scaleregime/CLAIMS_LEDGER.md` (updated same day whenever any artifact contradicts a claim).
- **Closeout & Independent Audit:** After Wave 3 fills the Prediction Grid, a different model runs `result-review` directly on the raw `metrics.json`, `controls.json`, and `samples/` files before writing `studies/scaleregime/RESULTS.md` and updating `README.md` and `meta/META.md`. Any public essay or video cites only audited `RESULTS.md` numbers and regenerated figures.
