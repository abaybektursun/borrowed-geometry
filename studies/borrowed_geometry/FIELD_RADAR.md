# Field & Frontier Radar — *Platonic Operators* Connection Map (Dec 2026)

Live map connecting our **Platonic Operators** program (Phases I–V, Exps 1–17) to the 2024–Dec 2026 literature across 6 adjacent research fronts. Updated following our 4-expert adversarial novelty audit (Dec 2026) and the 6 memory-vs-reasoning papers bridge.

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

---

## 6. Reasoning Core vs. Semantic Encyclopedia (Memory–Compute Separation, 2024–2026)
- ***Procedural Knowledge in Pretraining Drives Reasoning in Large Language Models*** — Ruis, Mozes, Bae et al. (UCL & Cohere, ICLR 2025, `arXiv:2411.12580`): EK-FAC data attribution on Command R 7B/35B shows factual QA relies on query-specific answer documents, whereas simple math reuses shared procedural "how-to" documents across distinct questions.
- ***Mixture of Parrots: Experts Improve Memorization More Than Reasoning*** — Jelassi, Mohri, Brandfonbrener, Malach et al. (Harvard/MIT/MSR, ICLR 2025, `arXiv:2410.19034`): Scaling MoE expert count $E$ monotonically improves factual memorization while graph/math reasoning plateaus under a width bottleneck.
- ***From Memorization to Reasoning in the Spectrum of Loss Curvature*** — Merullo, Vatsavaya, Bushnaq, Lewis (Goodfire, Oct 2025, `arXiv:2510.24256`): K-FAC weight editing on MLPs suppresses low-curvature memorization (`3–16%` verbatim retention) while preserving **logical reasoning (`95–106%`)** and open-book QA (`93–99%`), dropping closed-book QA (`74–86%`) and **math (`66–74%`)**.
- ***Pretraining with Hierarchical Memories: Separating Long-Tail and Common Knowledge*** — Pouransari, Grangier, Thomas, Kirchhof, Tuzel (Apple, ICLR 2026, `arXiv:2510.02375`): 160M Anchor SLM + 18M dynamically fetched **FFN-Memory block** (from a 4.6B–21B bank) matches a `>2×` dense model; explicitly proves **FFN blocks outperform LoRA and KV-memory** as the ROM primitive.
- ***Conditional Memory via Scalable Lookup (Engram)*** — Cheng, Tian, Zeng, Dai et al. (DeepSeek-AI & PKU, Jan 2026, `arXiv:2601.07372`): Adding an $O(1)$ hashed $N$-gram lookup table at **Layer 2** alongside MoE (iso-params/FLOPs) boosts knowledge (`MMLU +3.4`) **and general reasoning (`BBH +5.0`, `MQ-NIAH +12.8`)**, giving ~7 layers of free effective depth (`Engram-27B L5 ≈ MoE-27B L12` by CKA) by offloading static BPE/$N$-gram reconstruction out of early layers.
- ***On Memorization of Large Language Models in Logical Reasoning*** — Xie, Huang, Zhang, Li, Kumar et al. (UIUC/Google/Princeton, IJCNLP-AACL 2025, `arXiv:2410.23123`): Fine-tuning on Knights & Knaves logic puzzles increases rote template memorization ($\mathsf{LiMem}$) while simultaneously improving OOD logical reasoning — both coexist and dynamically switch.

**Connection to *Platonic Operators* (Updated with Phase V `Exp 17A–17D`):**
- **Engram (`2601.07372`)** mechanistically explains our **Exp 15C Outer BPE Shell** and **Exp 17B-Pivot Inverted 4-Shell MoE Anatomy**: early layers (`L0..L6`) burn MLPs + Attention decoding static BPE $N$-grams, which is why full-depth `0%`-MLP (`OLMoE L0..15`) collapses to `0%` on discrete text while middle-layer `0%`-MLP (`Qwen2.5-7B L10..17`: `100.0%/98.4%`; `Qwen3-30B-A3B L8..39`, `-19.34B` MoE params deleted: `95%` 2-shot Trivia intact before `L40..46` logit-lens ignition) stays intact.
- **Apple (`2510.02375`)** independently validates our **Exp 15B/15C Split-Brain SwiGLU ROM cartridge** primitive; **Mixture of Parrots (`2410.19034`)** mirrors our **~97% MoE Semantic ROM** (`Exp 10A/11A`, `SCALEREGIME`), while **Exp 14A** adds the positive flip side (**Learned-Router MoE Purification**) and **Exp 17A.4** further reveals that late-training `Pythia 70M–12B` (`300B` tokens) is actually rescued (`0.131–0.205`) via probed circuit slicing + zero-weight-update `β`-heating (`β=0.25–0.5`, countering intact-MLP logit freeze `RMS 378–3,438`).
- **Goodfire (`2510.24256`)**'s `66–74%` math drop warns that symbolic arithmetic relies more heavily on MLP lookup + piecewise-linear carry kinks (`Exp 13B`) than pure logic/induction or smooth physics.
- **Unique novelty of *Platonic Operators*:** None of these 6 papers delete **100% of MLPs** (`3,545×` PPL blowup with continuous physics & real-time control intact), prove **zero-shared-ontology rigid $O(d)\times\mathbb{R}_+$ Procrustes isometry** (`UniRef50 Proteins ↔ English ↔ 0-SGD Feynman v2 ↔ Qwen3-30B`, `0/6` null false positives, `64×` RRR channel compression), derive the **weight-only signed Wilson loop $\Phi_{\text{Platonic}}$ & two-sided finite-temperature phase law** (`103` checkpoints / `10` families), or characterize the **$C^\omega$ vs. tropical polytope Lie–Trotter boundary** (`Exp 13B/15A`).

**Actions Unlocked (Phase VI Hard Science):**
1. **Engram Attention Purification (`Exp 17E` — `Exp 14A` + Paper #5):** Train matched iso-token architectures (`Dense`, `Sparse MoE`, `Dense + L2-Engram`, `Sparse MoE + L2-Engram`) on FineWeb-Edu (`0 → 100M` tokens) and strip `100%` of MLPs & Engram tables (`0%`-MLP pure attention core) to test whether Layer-2 hashed $N$-gram offloading accelerates Platonic Operator nucleation, raises $\Phi_{\text{Platonic}}$, purifies `C1a / C2 / Shuffled-P2`, and keeps attention logit RMS inside the Critical Fock Band.
2. **Goodfire Math vs. Logic `0%`-MLP Dissociation (`Exp 17F` — `Exp 15C/17B-Pivot` + Paper #3):** Evaluate middle-layer `0%`-MLP `Qwen2.5-7B` (`Rung 1` RMSNorm) and carved `Qwen3-30B-A3B` (`K=0..40`) across Pure Symbolic Logic vs. Multi-Digit Carry Arithmetic vs. Open-Book QA vs. Closed-Book Trivia.
