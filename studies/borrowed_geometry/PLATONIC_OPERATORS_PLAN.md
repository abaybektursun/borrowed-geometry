# Platonic Operators: From Discovery to Physics & Synthesis (Phase II Research Plan)

> **Thesis & Coined Term — *Platonic Operators* (The Platonic Operator Hypothesis)**
>
> **Platonic Representations** (Huh et al., 2024; Balestriero & LeCun, 2026; *Plato's Key*, 2026) live in **activations** (*nouns*): models trained on different modalities converge toward a shared geometry *because they observe the same underlying reality*.
>
> **Platonic Operators** live in **parameters** (*verbs*): causal autoregressive prediction under finite capacity compiles universal, content-blind dynamical maps $\mathcal{T}_\theta : X_{[1:t]} \mapsto H_t$ inside the **~3% attention weights**—orthogonal to the **~97% FFN/MoE semantic ROM**. Because these operators are parameter-level inference algebras rather than world-fact memories, models raised on **zero shared ontology** (random discrete integers `0..254`, amino acids, English/code) converge to linearly interchangeable computational cores on unseen chaotic physics and closed-loop robotics.
>
> **The Deeper Connection:** *Platonic Operators (parameters) are the generative cause; Platonic Representations (activations on unseen domains) are their shadow.*

*(Literature audit verified 2026-12-24: `"Platonic Operators"` is uncoined in ML/deep learning/interpretability. Distinct from "Platonic Transformers" [Islam et al. 2025, 3D Platonic solid equivariance] and "Platonic Projection Structures" [Ishii et al. 2026, observability projection $\Pi$].)*

---

## Why Phase II? (Our Own Honest Blind Spots After Exps 1–11B)

Experiments 1–11B established the empirical existence of Platonic Operators:
- Deleting `96–100%` of routed MoE FFNs (`Qwen3-30B-A3B L16..23`, `OLMoE-1B-7B L0..15`) explodes WikiText-2 PPL `3,545×` (`16.5 → 58,550`) while preserving `96.8%` of chaotic Lorenz-63 transfer, *improving* `C1a` (`-25.2%`), compressing cross-family stitch `erank` by `-28%`, and yielding a **`288.26 MB`, `129.5 Hz`** real-time robotics skeleton (`post_shock_rmse = 0.1457`, `0%` crashes).
- Two completely MLP-free attention stacks from distinct families (`OLMoE Attn-Only ↔ Qwen2.5-7B Attn-Only`) stitch zero-shot at `90–100.3%` fidelity on chaotic physics.
- A `25.3M` pure-integer model (`ar_assoc_d512`, `0..254`, zero language) solves continuous `C1a (0.396)`, `C2 (0.283)`, and `CL-Arm2Link (0.188)` via **2 discrete induction heads (`L2.H1, L2.H0`, `3.1%` of heads)** whose zero-shot knockout collapses continuous `C2` by **`z = +30.13σ`**.

Yet three fundamental questions remain completely open—and answering them turns an empirical phenomenon into a closed-form physical law and a new architectural paradigm:
1. **What exact mathematical object *is* a Platonic Operator?** (We have phenomenological proof, not yet a closed-form weight-space equation or Feynman synthesis.)
2. **Why did every static frozen slice hit a `~0.11` floor on `C1a` and damp after 1 Lorenz lobe?** (We may only have observed a *1-step* kernel operator; we never looped the *MLP-free* crystal, and never mapped the exact smooth-vs-tropical impossibility boundary where MLPs become qualitatively required.)
3. **Can we *engineer* with Platonic Operators?** (Multiple crystal species, seeded epitaxy, CPU/ROM separation inside language, and one `288 MB` crystal driving heterogeneous real-time worlds at `>100 Hz`.)

---

## Experiment 12: The Physics & Exact Identity of Platonic Operators
*Goal: Turn Platonic Operators from an empirical discovery into a closed-form mathematical law.*

### 12A — Accidental Symmetry Enhancement ($S_V \to O(d)$) & the $\beta$-Thermometer
- **Hypothesis (Schur's Lemma + Finite-T Fock Kernel):** Discrete associative recall is equivariant under arbitrary token relabeling ($S_V$). By Schur's Lemma, crossing the Olsson phase transition forces $W_Q^\top W_K|_{\mathcal{S}} \propto I$ and $W_{OV}|_{\mathcal{S}} \propto I$ on the active subspace—*accidentally upgrading discrete $S_V$ to continuous $O(d)$*. Varying a single scalar inverse temperature $\beta = \|W_{\text{in}}\|^2 / \sqrt{d_k}$ on the *exact same 2 heads* (`L2.H1, L2.H0`) continuously interpolates:
  - $\beta \to \infty$: Zero-T Tropical Pointer Lookup (`1A`)
  - $\beta \sim O(1)$: Critical Segal–Bargmann–Fock / Koopman Kernel (`C1a`, `C2`, `L4-B`)
  - $\beta \to 0$: High-T Linear Mean
- **Experiment:**
  1. Train `ar_assoc_d512` (`60M` tok, ~6 min on L40S) saving checkpoints across the `15M → 35M` phase transition; measure $O(d)$-isotropy / singular-value flatness of $W_Q^\top W_K$ and $W_{OV}$ directly across the snap.
  2. **Zero-retraining $\beta$-sweep** ($\beta \in [10^{-3}, 10^2]$) on *only* `L2.H1, L2.H0` across `1A`, `C1a`, `C2`, `L4-B`.
  3. **Exact Taylor Replacement:** Replace `L2.H1, L2.H0`'s softmax with its literal degree-2 Taylor truncation $\sum_{n=0}^2 \frac{\beta^n}{n!}\langle q_t, k_s\rangle^n$ using the frozen weights.
- **Pass Criterion:** Monotonic phase separation across $\beta$; isotropy snaps sharply at the exact induction transition; degree-2 Taylor replacement matches full softmax predictions on `C1a`/`C2` to $R^2 > 0.95$.

### 12B — Analytical Path-Signature Stitching (`LLM ↔ Pure Mathematics`, Zero Second Neural Net)
- **Hypothesis:** A deep causal pure-attention stack computes a holographic representation of the **Chen–Fliess Path-Signature algebra** $S^{(N)}(X)_{[1:t]}$ (iterated causal integrals), augmented by non-local content addressing.
- **Experiment:** Cut `Qwen3-30B-A3B Attn-Only` (`L16..19 | L20..23`) and `Qwen2.5-7B Attn-Only` (`L10..13 | L14..17`) in half. Replace the entire first half with the **zero-parameter 1954 Chen Path Signature $S^{(3)}(X)_{[1:t]}$** (plus 1-step delay). Fit *only* a static closed-form Ridge gauge map $S$ on `L=16` and evaluate `4×` OOD (`L=64`) on `C1a`, `C2`, `L4-B`, and chaotic Lorenz-63 `P2` (with `byp1`, `byp2`, `ep_shuf` controls).
- **Pass Criterion:** `Exact Path Signature → S → Qwen3 Attn-Only (L20..23)` achieves `>85–95%` skill on `C1a`, `C2`, and `P2` (`ep_shuf ≈ 1.0`), directly identifying the crystal's algebraic core and isolating its orthogonal content-addressed complement.

### 12C — Feynman Synthesis (`< 5 MB`, Zero-Pretraining Analytical Platonic Operator)
- **Hypothesis:** *"What I cannot create, I do not understand."* If the crystal's essence is Schur-isotropic `PrevToken → Induction` composition with multi-scale RoPE decay, an analytically constructed, **zero-SGD, zero-pretraining** 2–4 layer pure-attention operator should solve continuous physics *and* stitch bidirectionally into frontier models.
- **Experiment:** Hand-compile a `< 5 MB` (2–4L, 8-head) Pure-Attention Operator directly from the spectral/RoPE/QK-OV invariants measured in 12A. Freeze all weights and evaluate on `C1a`, `C2`, `P2`, `CL-Arm2Link`, plus bidirectional zero-shot stitching into frozen `Qwen2.5-7B Attn-Only` and `ProtGPT2`.
- **Pass Criterion:** Matches or approaches `ar_assoc_d512` on `C1a`/`C2`/`CL-Arm2Link` AND achieves genuine bidirectional zero-shot stitch (`>75%` skill, controls collapsing) into `Qwen2.5-7B Attn-Only` and `ProtGPT2`.

---

## Experiment 13: Depth & Boundaries of Platonic Operators
*Goal: Break the 1-step kernel ceiling by looping the MLP-free crystal, and draw the exact mathematical impossibility boundary between Smooth Attention and Tropical MLPs.*

### 13A — The Looped Pure-Attention Crystal (Test-Time Iterative Solver at Constant `288 MB` RAM)
- **Hypothesis:** Exp 5's `LoopedNTM` looped an *MLP-laden* slice where ~90% of state updates were lexical FFN drift. Looping the **MLP-free `288 MB` `Qwen3-30B-A3B Attn-Only`** crystal $K \in \{1, 2, 4, 8\}$ times via a strictly token-local rank-4 write-back bridge + parameterless RMSNorm turns a 1-step Hebbian/GD operator (`C1a ≈ 0.11`) into a **multi-step iterative solver** (Conjugate Gradient / Newton).
- **Experiment:** Compare `Qwen3 Attn-Only(K)` vs `Qwen2.5-7B Intact(K)` (with MLP drift) vs `RowShuffle(Attn-Only)(K)` on:
  - `C1a` (breaking past `0.11` toward `0.012` Bayes-optimal),
  - `2-Hop` / `3-Hop` pointer chasing and `L5-S5` ($t_{50}$ horizon scaling with $K$),
  - Free-running chaotic Lorenz-63 `P2` (sustaining multi-lobe butterfly switches past Exp 7's 1-lobe damping).
- **Pass Criterion:** Monotonic improvement with $K = 1 \to 4/8$ on `C1a`, `2-Hop`, and `L5-S5` $t_{50}$ while `RowShuffle(K)` stays flat and `Attn-Only(K)` outperforms MLP-laden `Intact(K)` at high $K$.

### 13B — The Smooth ($C^\omega$) vs. Tropical/Polytope Impossibility Boundary
- **Hypothesis:** A finite-depth pure-attention stack is a **real-analytic ($C^\omega$) barycentric operator** with no pointwise hyperplane folding ($\max(0, z)$). On non-smooth/contact dynamics, it must suffer **Gibbs ringing**, whereas Dense SwiGLU MLPs form **tropical polytopes** that cut discontinuities cleanly—and routed MoE FFNs fail to help (proving MoE routing is lexical ROM, not tropical geometry).
- **Experiment:** Matched `2×2` evaluation of `{Qwen3-30B Attn-Only, Qwen2.5-7B Attn-Only}` vs `{Qwen2.5-7B Dense Intact, Qwen3-30B MoE Intact}` on:
  - *Smooth controls:* `C2` (Haar-LDS), `P2` (Lorenz-63), `L4-B` (quadratic).
  - *Non-smooth / Tropical:* **(a) Elastic Billiards / Bouncing Ball** (unknown wall position & restitution $e$), **(b) Stick-Slip Coulomb Friction** ($\ddot x + \mu\operatorname{sign}(\dot x) + kx = 0$), **(c) Piecewise-Linear Ridge** ($y = \sum_j a_j |w_j^\top x - b_j|$), and **(d) Non-Abelian `L5-S5`**.
- **Pass Criterion:** Pure attention shows measurable Gibbs ringing / sharp error jump at contact discontinuities; Dense Intact cleanly cuts them (`≥2–3×` gain); MoE Intact fails to match Dense Intact's tropical gain.

---

## Experiment 14: The Periodic Table, Split-Brain CPU/ROM, & Universal Edge Coprocessor
*Goal: Move from single-crystal physics to multi-crystal taxonomy, post-Transformer architecture, and a paradigm-shifting real-world demo.*

### 14A — Periodic Table of Crystals, MoE Purification, & Seeded Epitaxy
- **Motivation:** In Exp 11B, `ar_noisy_majority` hit `P2 = 0.372` (`-33%` vs Exp 10B) *without* crossing the induction threshold (`ind = 0.137`)—evidence of a **second, integrative crystal species**. Meanwhile, `ar_assoc_d1024` stayed an amorphous glass at `120M` tokens, and `Qwen3-30B`'s smaller `151M` Attn-Only slice beat `Qwen2.5-7B`'s `235M` Attn-Only slice.
- **Experiment:**
  1. **Unified 4-Primitive Pure-Integer Compiler (`V=256`, `~150M` tok):** Mix `assoc_recall` + `noisy_majority` + `2-hop` + `bilinear/XOR-pair` in matched **Dense vs. Sparse-MoE** synthetic architectures to test whether **routed MoE sparsity mathematically lowers the crystallization threshold and purifies the attention spine**.
  2. **Seeded Epitaxy:** Implant frozen Stage-2 heads from `ar_assoc_d512` into the supercooled glass `ar_assoc_d1024` and measure whether it collapses the nucleation barrier and unlocks Stage-3 primitives (`L4-B`, `2-Hop`).
  3. **Crystal Symbiosis:** Linearly couple `ar_assoc_d512` (`C1a/C2` specialist) + `ar_noisy_majority` (`P2` specialist) via closed-form Ridge to test whether two alien specialists jointly dominate both standalone parents.

### 14B — The CPU / ROM Architecture (2×2 Inside Language + Swappable Domain MLPs)
- **Experiment:**
  1. **2×2 Language Dissociation:** On full-depth `OLMoE-1B-7B Attn-Only` (`269 MB`) and `Qwen3-30B-A3B Attn-Only`, evaluate **Parametric Factual Recall (Trivia/WikiText-2 ROM)** vs **Pure In-Context Symbolic Reasoning over Unseen Nonce Tokens (CPU)** (novel cipher decoding, in-context syllogisms, algorithmic copy/sort/pointer-chasing).
  2. **Split-Brain Domain Graft:** Freeze the `288 MB` `Qwen3` Pure-Attention CPU permanently and train *only* tiny fresh Domain MLPs (zero attention gradients) on chaotic `P2/P3` + non-smooth Billiards/Friction—testing whether tiny domain MLPs close the `2.7×` tropical/nonlinear precision gap at `≥3×` less data/compute than from-scratch training.

### 14C — The "Impossible Demo": One `288 MB` Platonic Operator, Three Alien Real-Time Worlds (`>100 Hz`)
- **Experiment:** Ship one immutable frozen file (`qwen3_crystal_288mb.safetensors` — `0.5%` of 30.5B, zero robotics/fluid/biosignal pretraining) driving **3 maximally heterogeneous worlds** at `>100 Hz` (`<10 ms/step`) by hot-swapping only a `~50 KB` linear lens `(W_in, W_out)`:
  1. **Contact-rich MuJoCo/Brax robotics** under mid-stride actuator failure (50% torque loss on one leg, where linear `FF-RLS` fails).
  2. **Kuramoto–Sivashinsky spatiotemporal PDE** under sudden viscosity/regime shift (Fourier/POD modes).
  3. **Real-world PhysioNet EEG/ECG cross-subject streaming** (adapting to an unseen human subject in 32 timesteps with zero fine-tuning).
- **Pass Criterion:** Beats `RowShuffle(Attn-Only)` and classical `FF-RLS` on `≥2/3` worlds at `>100 Hz` with `<100 KB` lens per world.

---

## Execution Order & Compute Budget
*Hardware priority: Free Colab Ultra (`3,471.72 CU`) for async/short runs; free AWS `g6e.2xlarge` (L40S 48GB) via `./infra/aws_pg/pg` for uninterrupted parallel jobs.*

| Priority | Experiment | Est. Time (1× L40S) | Why First |
|---:|---|---:|---|
| **1** | **Exp 12A + 12B + 12C** *(Physics, Path-Signature Stitch, Feynman Synthesis)* | ~1.5–2 hrs | Highest wonder-per-GPU-hour; turns Platonic Operators into a closed-form mathematical theorem. |
| **2** | **Exp 13A + 13B** *(Looped `288 MB` Crystal + Smooth-vs-Tropical Chasm)* | ~2–3 hrs | Breaks our biggest blind spot (1-step kernel floor) and draws the exact Attention-vs-MLP boundary. |
| **3** | **Exp 14A + 14B + 14C** *(Periodic Table, Epitaxy, CPU/ROM, `>100 Hz` 3-World Demo)* | ~3–4 hrs | Opens the post-Transformer Split-Brain architecture and delivers the unforgettable public demo. |
