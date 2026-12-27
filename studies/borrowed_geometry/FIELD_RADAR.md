# Field & Frontier Radar — *Platonic Operators* Connection Map (Dec 2026)

Live map connecting our **Platonic Operators** program (Exps 1–16) to the latest 2024–2026 papers, preprints, and open-source projects across 6 adjacent research fronts.

---

## 1. Platonic Representations & Cross-Model Stitching
- ***Plato's Key: The Shared Geometry of Language Models*** — Cheng, Liu, Sul, Baig, Yau, Ré (Stanford / Hazy Research, Dec 2026, `arXiv:2612.33762`): Closed-form centering + Orthogonal Procrustes + uniform scale fitted on `<5k` shared factual prompts aligns 12 LLMs at 72.5% ceiling.
- ***Proving and Improving the Platonic Representation Hypothesis with JEPAs*** — Balestriero & LeCun (Oct 2026, `arXiv:2610.39302`): Formalizes PRH as a theorem for JEPAs *iff* models observe shared-world "good views."
- ***Revisiting the Platonic Representation Hypothesis: An Aristotelian View*** — Gröger, Wen, Brbić (ICML 2026, `arXiv:2602.14486`): Shows global CKA is scale-confounded; mandates **permutation null-calibration**.
- ***Looped Transformers under the Jacobian Lens*** — Wang et al. (Sep 2026, `arXiv:2609.01924`): Tracks recurrent workspace survival via Jacobian spectral lenses.

**Connection to *Platonic Operators*:** *Plato's Key* and Balestriero–LeCun prove shared-ontology *representation* (activation) convergence. *Platonic Operators* shows zero-shared-ontology *operator* (parameter) convergence (`0..254` integers ↔ amino acids ↔ English/code) on unseen continuous physics, where English activations sit orthogonal (`R² = 0.024`). **Action:** Include *Plato's Key*'s Orthogonal Procrustes + uniform scale alongside Ridge in Exp 12B/12C and report permutation null-calibration.

---

## 2. Memory vs. Computation, MoE Carving & Attention-Only Models
- **`@shonuudle` 97% MoE Carving** (Dec 2026, `ParkingSoman/Cale_Experimentation`): Training-free removal of ~97% of MoE neurons from Qwen 35B MoE strips trivia while preserving reasoning.
- ***Sparsity Moves Computation: How FFN Architecture Reshapes Attention in Small Transformers*** (May 2026, `arXiv:2605.09403`): Proves sparse MoE routing forces substitutable computation into Attention—even with *frozen random routing*.
- ***A Controlled Study of Attention-Only Transformers*** — Cactus Compute (Jul 2026, `arXiv:2607.18363`): Attention-only transformers match standard models on ICL/context-grounded ops; the sole persistent deficit is parametric world-knowledge recall.
- ***LayerTrim*** — Lim et al. (Oct 2026, `arXiv:2610.19121`) & ***What We Keep of What We Forget*** — Ali et al. (Oct 2026, `arXiv:2610.41366`): Attention-preserving MLP trimming rescues reasoning; naive MoE pruning breaks math/code without low-rank replacement.

**Connection to *Platonic Operators*:** Independent convergence on our ~3% Attention CPU vs. ~97% MoE ROM split; `2605.09403` directly explains why `Qwen3-30B`'s smaller `151M` Attn-Only slice beats `Qwen2.5-7B`'s `235M` Attn-Only slice. **Action:** Add a frozen random-router MoE arm in Exp 14A and frame Exp 14B's 2×2 Language Dissociation as the causal counterpart to Cactus Compute & `@shonuudle`.

---

## 3. Looped Transformers & Iterative ICL Solvers
- ***Scaling up Test-Time Compute with Latent Reasoning*** — Geiping et al. (NeurIPS 2025, `arXiv:2502.05171`).
- ***Bypassing the Exponential Dependency*** — Chen et al. (AISTATS 2025, `arXiv:2410.11268`), ***Normalized GD*** (`arXiv:2605.06609`), ***Power Method*** (`arXiv:2606.00605`).
- ***Iso-Depth Scaling Laws for Looped Language Models*** — Schwethelm et al. (Apr 2026, `arXiv:2604.21106`, recurrence exponent $\varphi = 0.46$).
- ***LoopICL*** — Balef & Eggensperger (Sep 2026, `arXiv:2609.36108`): Looping a single block matches heavy tabular foundation models at 90% fewer params.

**Connection to *Platonic Operators*:** All prior looped-transformer works train recurrently from scratch with MLPs intact. **Exp 13A** tests *zero-shot looping of a frozen, carved-out, MLP-free `288 MB` attention crystal*, eliminating MLP lexical drift (measured via Wang et al.'s Jacobian spectral radius).

---

## 4. Path Signatures, Koopman Subspaces & Scientific Operator Learners
- ***Transformers with Signatures: Towards Universal In-Context Learning in Path Space*** — Cheng, Guo, Hambly (Nov 2026, `arXiv:2611.31439`): Constructs a 2-head/layer causal softmax transformer that emulates in-context Lasso over Chen path signatures.
- ***Decoding Transformer Dynamics via Koopman Subspaces*** — Kayal et al. (Nov 2026, `arXiv:2611.29113`): Extracts near-linear Koopman spectral subspaces from LLM layer trajectories.
- ***Poseidon*** (`arXiv:2405.19101`), ***Chronos-2*** (`arXiv:2510.15821` / `2610.41956`), ***Real-TabPFN*** (`arXiv:2507.03971`): Domain-pretrained scientific operator learners.

**Connection to *Platonic Operators*:** `2611.31439` gives the exact theoretical bridge for **Exp 12B** (`Chen Path Signature S^(3) → Qwen3 Attn-Only`), proving pretrained LLMs *spontaneously* compile holographic path signatures rather than needing precomputed signature inputs. **Action:** Include an in-context Ridge on $S^{(3)}(X)$ baseline in Exp 12B.

---

## 5. Synthetic / Zero-Language Pretraining & Induction Phase Transitions
- ***What Survives the Reset: Induction Circuits in Natural-Language Pre-Pretraining*** — Fittschen et al. (Nov 2026, `arXiv:2611.35333`): Transfer across total tokenizer/embedding resets survives specifically via transferred induction circuits.
- ***Self-Play Pretraining with Zero Data*** — Cowsik et al. (Sep 2026, `arXiv:2609.30063`): Zero-human-text byte-program self-play yields power-law scaling and cross-modal ICL.
- ***Next-token pretraining implies ICL*** — Riechers et al. (`arXiv:2505.18373`) & ***Predicting the Emergence of Induction Heads*** — Aoyama et al. (`arXiv:2511.16893`).

**Connection to *Platonic Operators*:** Independently validates zero-language induction compilation. *Platonic Operators* goes further via $S_V \to O(d)$ accidental symmetry enhancement (Exp 12A), `z = +30.13σ` causal head knockout on continuous physics (Exp 11B), zero-SGD analytical compilation (Exp 12C), and surgical 2-head Seeded Epitaxy into a supercooled glass (Exp 14A).

---

## 6. Reasoning Core vs. Semantic Encyclopedia (Memory–Compute Separation, 2024–2026)
- ***Procedural Knowledge in Pretraining Drives Reasoning in Large Language Models*** — Ruis, Mozes, Bae et al. (UCL & Cohere, ICLR 2025, `arXiv:2411.12580`): EK-FAC data attribution on Command R 7B/35B shows factual QA relies on query-specific answer documents, whereas simple math reuses shared procedural "how-to" documents across distinct questions.
- ***Mixture of Parrots: Experts Improve Memorization More Than Reasoning*** — Jelassi, Mohri, Brandfonbrener, Malach et al. (Harvard/MIT/MSR, ICLR 2025, `arXiv:2410.19034`): Scaling MoE expert count $E$ monotonically improves factual memorization while graph/math reasoning plateaus under a width bottleneck.
- ***From Memorization to Reasoning in the Spectrum of Loss Curvature*** — Merullo, Vatsavaya, Bushnaq, Lewis (Goodfire, Oct 2025, `arXiv:2510.24256`): K-FAC weight editing on MLPs suppresses low-curvature memorization (`3–16%` verbatim retention) while preserving **logical reasoning (`95–106%`)** and open-book QA (`93–99%`), dropping closed-book QA (`74–86%`) and **math (`66–74%`)**.
- ***Pretraining with Hierarchical Memories: Separating Long-Tail and Common Knowledge*** — Pouransari, Grangier, Thomas, Kirchhof, Tuzel (Apple, ICLR 2026, `arXiv:2510.02375`): 160M Anchor SLM + 18M dynamically fetched **FFN-Memory block** (from a 4.6B–21B bank) matches a `>2×` dense model; explicitly proves **FFN blocks outperform LoRA and KV-memory** as the ROM primitive.
- ***Conditional Memory via Scalable Lookup (Engram)*** — Cheng, Tian, Zeng, Dai et al. (DeepSeek-AI & PKU, Jan 2026, `arXiv:2601.07372`): Adding an $O(1)$ hashed $N$-gram lookup table at **Layer 2** alongside MoE (iso-params/FLOPs) boosts knowledge (`MMLU +3.4`) **and general reasoning (`BBH +5.0`, `MQ-NIAH +12.8`)**, giving ~7 layers of free effective depth (`Engram-27B L5 ≈ MoE-27B L12` by CKA) by offloading static BPE/$N$-gram reconstruction out of early layers.
- ***On Memorization of Large Language Models in Logical Reasoning*** — Xie, Huang, Zhang, Li, Kumar et al. (UIUC/Google/Princeton, IJCNLP-AACL 2025, `arXiv:2410.23123`): Fine-tuning on Knights & Knaves logic puzzles increases rote template memorization ($\mathsf{LiMem}$) while simultaneously improving OOD logical reasoning — both coexist and dynamically switch.

**Connection to *Platonic Operators*:**
- **Engram (`2601.07372`)** mechanistically explains our **Exp 15C Outer BPE Shell**: early layers (`L0..L6`) burn MLPs + Attention decoding static BPE $N$-grams, which is why full-depth `0%`-MLP (`OLMoE L0..15`) collapses to `0%` on discrete text while middle-layer `0%`-MLP (`Qwen2.5-7B L10..17`) recovers `100.0% / 98.4%`.
- **Apple (`2510.02375`)** independently validates our **Exp 15B/15C Split-Brain SwiGLU ROM cartridge** primitive; **Mixture of Parrots (`2410.19034`)** mirrors our **~97% MoE Semantic ROM** (`Exp 10A/11A`, `SCALEREGIME`), while our **Exp 14A/16B** adds the positive flip side (**MoE Purification / Quarantine** vs. Pythia dense parallel-residual entanglement).
- **Goodfire (`2510.24256`)**'s `66–74%` math drop warns that symbolic arithmetic relies more heavily on MLP lookup + piecewise-linear carry kinks (`Exp 13B`) than pure logic/induction or smooth physics.
- **Unique novelty of *Platonic Operators*:** None of these 6 papers delete **100% of MLPs** (`3,545×` PPL blowup with `129.5 Hz` closed-loop robotics & continuous physics intact), prove **zero-shared-ontology rigid $O(d)\times\mathbb{R}_+$ Procrustes isometry** (`UniRef50 Proteins ↔ English ↔ 0-SGD Feynman v2 ↔ Qwen3`), or characterize the **$C^\omega$ vs. tropical polytope Lie–Trotter boundary** (`Exp 13B/15A`).

**Actions Unlocked:**
1. **Engram Attention Purification (`Exp 14A/16B` extension):** Test whether adding a Layer-2 hashed $N$-gram Engram table during pretraining purifies the stripped `0%`-MLP Platonic Operator even further than MoE and suppresses `Exp 16B` dense late-training entanglement (plus bypasses the `Exp 15C` Outer BPE Shell).
2. **Goodfire Math vs. Logic `0%`-MLP Dissociation (`Exp 15C` extension):** Evaluate middle-layer `0%`-MLP `Qwen2.5-7B` (`Rung 1` RMSNorm) across Pure Logic vs. Multi-Digit Arithmetic vs. Closed-Book Trivia + plug-in SwiGLU arithmetic cartridge.
