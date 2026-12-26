# Field & Frontier Radar — *Platonic Operators* Connection Map (Dec 2026)

Live map connecting our **Platonic Operators** program (Phases I–V, Exps 1–17) to the 2024–Dec 2026 literature across 5 adjacent research fronts. Updated following our 4-expert adversarial novelty audit (Dec 2026).

---

## 1. Platonic Representations, Causal Interfaces & Cross-Model Stitching
- ***Plato's Key: The Shared Geometry of Language Models*** — Cheng, Liu, Sul, Baig, Yau, Ré (Stanford / Hazy Research, Dec 2026, `arXiv:2612.33762`): Closed-form centering + Orthogonal Procrustes + uniform scale fitted on `<5k` shared factual prompts aligns 12 LLMs at 72.5% ceiling.
- ***A Shared Causal Interface for Variable Binding Across Language Model Architectures*** — Xu & Li (Dec 2026, `arXiv:2612.32943`): Closest dynamic-computation competitor; scaled-orthogonal Procrustes across 5 Transformer families, Mamba, RWKV-7, `Qwen3-30B-A3B`, and looped Ouro-2.6B on shared text variable-binding prompts.
- ***"Cross-Model Stitching Transfers Answers, Not Computation"*** — Anonymous (Sep 2026, ICLR 2027 sub #40828): Argues standard mid-layer stitches transfer precomputed answers rather than unfinished intermediate computation.
- ***Proving and Improving the Platonic Representation Hypothesis with JEPAs*** — Balestriero & LeCun (Oct 2026, `arXiv:2610.39302`): Formalizes PRH as a theorem for JEPAs *iff* models observe shared-world "good views."
- ***Five Architectures*** — Anthonio et al. (Oct 2026, `arXiv:2610.33495`) & ***PRH in Jacobian-Space*** — Murphy & Brostow (Nov 2026, `arXiv:2611.33304`): Cross-architecture + Mamba Procrustes and Jacobian-space alignment on shared text.
- ***Revisiting the Platonic Representation Hypothesis: An Aristotelian View*** — Gröger, Wen, Brbić (ICML 2026, `arXiv:2602.14486`): Shows global CKA is scale-confounded; mandates **permutation null-calibration**.
- ***Affine Residual-Stream SAE / Steering Transfer*** — Chen, Merullo, Stolfo, Pavlick (Jun 2025, `arXiv:2506.06609`): Linear/affine transfer of steering vectors across models.

**Uncontested Delta of *Platonic Operators*:** Every paper above aligns models via **shared human text/semantic prompts**. *Platonic Operators* demonstrates **zero-shared-ontology operator convergence** (`UniRef50 amino acids ↔ FineWeb English ↔ pure discrete integers ↔ 0-pretraining-SGD 2 MB Feynman v2 ↔ MusicGen audio ↔ 30B LLMs`) on unseen continuous physics up to rigid orthogonal rotation ($sR, R \in O(d)$), directly refutes ICLR 2027 #40828 via topological `L_prev | L_ind` cuts with airtight double-necessity bypasses (`Exp 17A.5`), shows direct weight-space $W_V/W_K/W_{OV}/W_{QK}$ conjugation (`+15.8σ` to `+41.2σ`, `Exp 17C.3`), and directly tests semantic (*Plato's Key*) vs. algorithmic (`R_test_tone`) gauge alignment (`Exp 17C.1` with 2-seed stability & input-locked `R_PK` controls).

---

## 2. Weight-Only Induction Order Parameters, Phase Transitions & Temperature Laws
- ***The Communication Map of a Transformer*** — Richard Zhe Wang (Aug 2026, `arXiv:2608.22007`): Unsigned Frobenius K-composition coupling across Pythia up to 6.9B.
- ***A Geometric Invariant of Attention Predicts Head Specialization from Weights Alone*** — Miguel P. Bento (Nov 2026, `arXiv:2611.12206`): Zero-forward-pass single-head RoPE geometric invariant $\rho$.
- ***Optimal Attention Temperature for Shifted ICL*** — Demir & Doğan (ICML 2026, `arXiv:2511.01292`) & ***Bayesian Phase-Transition Order Parameters for Copy Heads*** — Lavie et al. (Jun 2026, `arXiv:2606.12058`).
- ***Induction Heads in Protein LMs*** — Kesten-Pomeranz et al. (Feb 2026, `arXiv:2602.23179`) & Kantroo et al. (`arXiv:2504.17068`): Analyzes induction/copy heads in protein LMs including `ESM-2`.
- ***Next-Token Pretraining Implies ICL*** — Riechers et al. (`arXiv:2505.18373`), ***Predicting the Emergence of Induction Heads*** — Aoyama et al. (`arXiv:2511.16893`), & ***Self-Play Pretraining with Zero Data*** — Cowsik et al. (Sep 2026, `arXiv:2609.30063`).
- *(Citation hygiene note: verify exact arXiv IDs for Fittschen et al. "What Survives the Reset" and Cheng/Guo/Hambly "Transformers with Signatures" before final bibliography freeze — previously listed IDs `2611.35333` and `2611.31439` had arXiv index collisions.)*

**Uncontested Delta of *Platonic Operators*:** Wang (`2608.22007`) is unsigned Frobenius coupling and Bento (`2611.12206`) is single-head $W_Q^\top W_K$; neither rejects anti-identity repulsion (`Mixed Integers 1B`) nor detects 2-layer orthogonal-slot induction (`Feynman v2`). Our signed, RoPE-filtered 2-layer Wilson loop ($\Phi_{\text{Platonic}}$) + effective inverse temperature ($\beta_{\text{eff}}$) is benchmarked head-to-head against Wang & Bento across 95 checkpoints (`Exp 17A.1`), directly predicts a finite-temperature unlock of frozen `UniRef50 Proteins 1000M` (`C1a` `1.094 → 0.296` at $\beta=8.0$ on only `top8_ind_L6_8`, `RowShuffle=1.006`, `Exp 17A.2`), and cleanly separates Species I local moving-frame shortcuts from Species II global kernel crystals (`Shuffled-P2`, `Exp 17A.3`).

---

## 3. Memory vs. Computation, MoE Carving & Inverted 4-Shell Anatomy
- ***Towards Efficient MoE (MoE Layer Drop)*** — He, Dong, Ding, Li (TMLR 2024, `arXiv:2406.02500`): Shows sparse MoEs tolerate whole-layer MoE dropping far better than dense FFNs.
- ***What Does Layer Pruning Remove?*** — Lima et al. (Dec 2026, `arXiv:2612.27951`): Shows middle-late pruning breaks MCQ letter formatting before underlying facts, while early-half pruning destroys factual recall (directly motivates our Cloze STEM & asymmetric single-sided carves).
- ***Unveiling Super Experts*** — Su et al. (Jul 2025, `arXiv:2507.23279`): Identifies 3 Super Experts in `Qwen3-30B-A3B` `L0..2` driving attention sinks (cleanly separated from our `K=40` `L4..7 / L40..43` outer-shell cliff).
- ***Sparsity Moves Computation*** — Smithline & Mascioli (May 2026, `arXiv:2605.09403`): Claims sparse MoE routing moves computation into Attention even with *frozen random routing* (directly refuted in continuous physics by `Exp 14A`, where only *learned dynamic routing* purifies Attention while frozen random routing collapses).
- ***A Controlled Study of Attention-Only Transformers*** — Cactus Compute (Jul 2026, `arXiv:2607.18363`), ***LayerTrim*** — Lim et al. (`arXiv:2610.19121`), ***What We Keep of What We Forget*** — Ali et al. (`arXiv:2610.41366`), **`@shonuudle` 97% MoE Carving** (Dec 2026), **UvA `KOFF`** (`arXiv:2605.29075`), **DeepSeek `Engram`** (`arXiv:2601.07372`), & **Stanford `Cartridges`** (`arXiv:2506.06266`).

**Uncontested Delta of *Platonic Operators*:** `Exp 17B-Pivot` isolates deep sparse MoE vs. dense Qwen3 (`Qwen3-8B/14B-Base` Dense put `0.95–0.97` induction heads in mid-50%, whereas `Qwen3-30B-A3B-Base` evacuates 8/8 top induction heads to the outer shells `outer_shell_frac = 1.000`, `max_mid50 = 0.353`), eliminates the 0-shot `" __"` blank-token confound (`0.0%` blank rate via zero-overlap 2-shot Trivia + format-free Cloze STEM), proves **95% factual retention after deleting 19.34B middle-layer MoE params (`K=32`, `L8..39`)** with `0.0004%` zero-rotation `bias_only` calibration, and maps early vs. late shell responsibility via 6 asymmetric single-sided carves + 48-layer logit lens.

---

## 4. Looped Transformers & Causal-vs-PrefixLM Iterative ICL
- ***CausalLM Is Not Optimal for In-Context Learning*** — Ding et al. (ICLR 2024, `arXiv:2308.06912`): Proves causal linear attention reduces to suboptimal online GD vs. PrefixLM.
- ***Looped Transformers under the Jacobian Lens*** — Wang et al. (Sep 2026, `arXiv:2609.01924`).
- ***Scaling up Test-Time Compute with Latent Reasoning*** — Geiping et al. (NeurIPS 2025, `arXiv:2502.05171`), ***Iso-Depth Scaling Laws*** — Schwethelm et al. (`arXiv:2604.21106`), ***LoopICL*** — Balef & Eggensperger (`arXiv:2609.36108`), ***Normalized GD*** (`arXiv:2605.06609`), ***Power Method*** (`arXiv:2606.00605`), ***Bypassing the Exponential Dependency*** — Chen et al. (`arXiv:2410.11268`).

**Uncontested Delta of *Platonic Operators*:** Scoped cleanly to **zero-shot looping of a frozen, carved-out, MLP-free attention crystal** (`Exp 13A` + `Exp 17A.3` exact `fp64` Volterra nilpotent ceiling for stateless scalar residual feedback, citing Ding et al. 2024) plus **`Exp 17D` zero-leakage causal vs. upper-induction Prefix-LM mask switching** on the exact same frozen weights.

---

## 5. Frozen-LLM Transfer, Scientific Operator Learners & Weight-Space Transfer
- ***Frozen Pretrained Transformers (FPT)*** — Lu et al. (2021) & ***Are Language Models Actually Useful for Time Series?*** — Tan et al. (NeurIPS 2024 Spotlight): Challenged non-causal frozen-LLM transfer claims (answered decisively by our `18σ–534σ` single-head causal knockouts, `2%` head sufficiency, and prospective `Mistral L12–17 → L15–20` prediction).
- ***Transformers Learn In-Context by Gradient Descent*** — von Oswald et al. (2023) & Goel & Bartlett (2024): Analytical ICL constructions (establishing our framing of `Feynman v2` strictly as a 0-pretraining-SGD **calibration standard / meter bar** for cross-paradigm stitching, not a new standalone ICL algorithm).
- ***Decoding Transformer Dynamics via Koopman Subspaces*** — Kayal et al. (Nov 2026, `arXiv:2611.29113`), ***Poseidon*** (`arXiv:2405.19101`), ***Chronos-2*** (`arXiv:2510.15821`), ***Real-TabPFN*** (`arXiv:2507.03971`), ***Cross-LoRA*** (`arXiv:2508.05232`), & ***SliceGPT/QuaRot*** (`arXiv:2401.15024` / `2404.00456`).
