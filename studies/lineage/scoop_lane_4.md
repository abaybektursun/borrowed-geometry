### LANE 4 — A1: tamper-resistance via optimizer-avoided subspace

Claim to kill: *No published defense against fine-tuning attacks places the protected behavior in a subspace the attacker's optimizer cannot move (optimizer-aware placement), as opposed to meta-learning, representation noising, or loss-landscape shaping.*

**VERDICT: NARROWED**

Nothing found places a protected behavior in directions the attacker's optimizer *already* fails to move. But two papers do optimizer-aware **placement** in a weaker sense that the claim as written does not exclude, so the claim must be qualified:

**Sharpened claim:**
> No published defense against fine-tuning attacks *identifies directions that a standard adaptive optimizer empirically fails to move* — directions where the gradient is large but the update is suppressed — *and places the protected behavior there*.
>
> - Qualifier "identifies directions the optimizer fails to move" **excludes arXiv:2607.22929 (HarmAlign)**, which is preconditioner-aware *placement* — it deliberately puts its deformation in a delocalized (non-axis-aligned) eigenbasis so that Adam's diagonal preconditioner cannot rescale the defense away — but the directions are not ones Adam fails to move; they are directions HarmAlign *makes* expensive by inflating curvature. Its mechanism is loss-landscape shaping, which the original claim's own "as opposed to" clause carves out; its Adam-awareness is a robustness argument for a curvature certificate, not a placement principle.
> - Qualifier "large gradient, suppressed update" **excludes arXiv:2602.18868 (SpecDef)** and the immunization line (arXiv:2505.23760; OpenReview `gfAn827WAW`), which are convergence-rate / condition-number control: they slow *every* optimizer everywhere in the layer rather than exploit an existing per-coordinate asymmetry. SpecDef's own conclusion asks for exactly what this lane proposes.
> - Qualifier "the attacker's optimizer" **excludes arXiv:2605.29396 (Aligned but Fragile)**, the only paper that frames itself as optimizer-centric — but it changes the *defender's* optimizer (zeroth-order refinement) and its threat model is parameter/activation noise and quantization, not fine-tuning.
> - Qualifier "directions the optimizer fails to move" **excludes arXiv:2608.05045 (Gradient Immunity)** and **arXiv:2510.14301 (GuardSpace)**, whose "null space" is the null space of *layer-input hidden states* / *harmful-prompt keys* — the activation-editing null space, not the optimizer's.
> - Qualifier "published" **excludes the unrefereed MIT 6.5610 course report *Secret Coordinates***, which analyses "non-orthogonal symmetries as an optimiser-bounded obstruction" — the nearest thing to optimizer-aware placement outside the peer-reviewed literature, but via ill-conditioning, and protecting edit-*locality* rather than a safety behavior.

**Closest paper:** arXiv:2607.22929 — *Distribution-Specific Curvature Control with Finite-Sample Guarantees for Open-Weight Safety* (HarmAlign).
Single sentence that makes it closest (verbatim, Appendix K.3):
> "Our defence places the deformed curvature in a delocalized eigenbasis: the dominant eigenvectors of H_def produced by the spectral reparameterization have spread coordinate support, so we expect no diagonal rescaling to compress the spectrum, i.e., κ_diag(H_def) = Θ(τ²)."

This is a defense that chooses *where in weight space to put its protection specifically so that Adam's per-coordinate preconditioner cannot undo it*. That is optimizer-aware placement. It is not the lane's mechanism (it manufactures immovability with curvature rather than exploiting immovability the optimizer already exhibits), but the lane can no longer claim optimizer-awareness itself as unclaimed ground.

**Rounds run: 9 · Queries run: 109** (64 arXiv listing/full-text searches, 24 OpenReview `notes/search`, 9 Semantic Scholar keyword searches, 12 Semantic Scholar cited-by sweeps)
**New in-lane papers per round: [12, 9, 0, 0, 3, 0, 0, 0, 0]** — rounds 6, 7, 8, 9 each ran ≥5 queries and each returned zero new in-lane papers (four consecutive dry rounds; requirement was two).

---

#### 1. Distribution-Specific Curvature Control with Finite-Sample Guarantees for Open-Weight Safety (HarmAlign) — arXiv:2607.22929 · preprint (AAAI-format) · **NEAR-MISS**
Problem: prevent harmful fine-tuning of an open-weight model while keeping benign tasks trainable, with a curvature certificate that does not inflate curvature globally (the failure of prior spectral deformation).

What it measures: object = the Hessian of the harmful-distribution loss restricted to a contrastive activation subspace. Statistic = certified local curvature lower bound + iteration-complexity lower bound; empirically, coherent-ASR and end-to-end benign accuracy. Null = undefended base model plus baseline defenses; also a matched *benign* trainability arm (the structured control). Held-out: yes ("Rates replicate on a frozen test split", pre-registered efficacy gate language absent here but there is a held-out attack-checkpoint protocol). Intervention: yes — the defense is applied and four adaptive attacks are run against it.

Why it matters to the lane: it **hits** optimizer-aware placement and **misses** optimizer-avoided directions. The Adam analysis is defensive (will Adam break my curvature bound?) rather than constructive (which directions does Adam refuse to move?). Its "second moments" are activation second moments, not Adam's — a live misreading hazard.

Verbatim quotes:
- §4.3 title / contribution 1 (Introduction, numbered contribution list): "HarmAlign estimates a contrastive activation subspace from harmful and benign second moments and applies spectral deformation along that subspace, increasing harmful-distribution curvature while limiting measured benign leakage (Section 4)."  ← **"second moments" here are of activations, NOT Adam's optimizer state.**
- Remark 4.12 (Adaptive optimizers), §4.4: "Extending the per-instance hardness rate analysis to Adam-style preconditioned optimizers is an extensive open question in optimization theory and training dynamics, and is not within the scope of this paper. We close the gap empirically—the block persists across every tested first-order optimizer variant (Table 15)—and characterize the optimizer-class boundary numerically (Appendix L, Section K.3)."
- Appendix K.3: "one may ask whether an attacker using Adam (Kingma and Ba 2015) circumvents the Ω(τ² log(1/ε)) barrier via its per-coordinate second-moment normalization. Modeling the late-phase Adam update as preconditioned gradient descent with an (asymptotically stationary) positive diagonal preconditioner D, the relevant instance-dependent quantity is not κ(H_def) but κ_diag(H_def) = min_{D ∈ 𝒟_{++}} κ(D^{-1/2} H_def D^{-1/2})".
- Appendix K.3: "Classical results (Forsythe and Straus 1955; van der Sluis 1969) show that diagonal scaling improves conditioning essentially only when the eigenbasis of H_def is near axis-aligned; recent analyses of Adam confirm this dichotomy quantitatively, obtaining condition-number savings for diagonal or diagonally dominant Hessians (Das et al. 2024) while exhibiting generic (rotated) instances on which the Adam preconditioner increases the effective condition number (Zhang et al. 2024)."
- Remark K.24 (Adaptive optimizers): "On the one-dimensional quadratic ℒ(x) = (L/2)x², simplified Adam with no momentum, no weight decay, and ε_A = 0 updates x_{t+1} = x_t − η L x_t/|L x_t| = x_t − η sign(x_t), so the scale L cancels exactly. This does not show that Adam defeats HarmAlign; it shows that a GD curvature theorem does not transfer to Adam automatically, and that the relevant object for adaptive optimizers is preconditioned sharpness."
- Fig. 12b discussion (§5): "Step-size sensitivity to L separates by optimizer class: SGD is fully L-sensitive (slope 1.0), whereas sign-SGD, gradient clipping, and Adam with a vanishing stabilizer (ε_A = 10⁻⁸) cancel L entirely (slope 0)—the precise reason the gradient-descent curvature argument does not transfer automatically to adaptive methods (Section K.3). The cancellation is not unconditional: as ε_A enters the small-gradient regime (ε_A ∈ {10⁻², 1}), L-sensitivity returns (slope 0.99)."
- Appendix K.3: "near stationarity the damping constant dominates the second-moment term (√v̂_t + ε_A → ε_A), so Adam degenerates to gradient descent with step size η/ε_A and the bound applies directly in the terminal phase of any successful attack."

Verification: **FULL-TEXT** (arxiv.org/html/2607.22929v1, 257k chars extracted; keyword census Adam 24, precondition 12, second-moment 13, SGD 9, Muon 3, Adafactor 3).

---

#### 2. Limits of Convergence-Rate Control for Open-Weight Safety (SpecDef) — arXiv:2602.18868 · preprint (Rosati, Zeng, Huang, Dionicio, Majumdar, Rudzicz, Sajjad — the RepNoise group) · **NEAR-MISS**
Problem: give training-resistance methods a theoretical guarantee by treating them as convergence-rate control, and then find the fundamental limit of that whole class.

What it measures: object = spectral structure (top-k singular values of selected layers) and the resulting iteration complexity. Statistic = training steps to reach a target harmfulness/relearning metric, and stable learning rate. Null = undefended base model, plus prior defenses (Table 25) as a comparison class. Held-out: 3 random seeds, LR sweeps, divergence marked. Intervention: yes — spectral deformation applied, then attacked with Adam, Muon, Sophia, AdaHessian, KFAC, Natural Gradient, Newton, Cubic Newton.

Why it matters to the lane: it is the most **optimizer-exhaustive** defense paper found, and it **misses** the lane's element in the most useful possible way — its abstract states the open problem this lane occupies. Its mechanism is global conditioning of selected layers, not placement of a behavior in specific directions.

Verbatim quotes:
- Abstract: "In adversarial settings, we establish a fundamental limit on a broad class of convergence rate control methods including our own: an attacker with sufficient knowledge can restore fast convergence at a linear increase in model size. In order to overcome this limitation, future works will need to investigate methods that are not equivalent to controlling convergence rate."
- Appendix J (Analysis of Second-Order Methods): "At first glance, it may appear that approximate second-order methods could easily undo spectral reparameterization, since these methods provide preconditioners that mitigate sharp curvature. We show, however, that this intuition fails: while preconditioning can neutralize large L₁-Lipschitz constants (i.e., large Hessian eigenvalues), spectral reparameterization controls the L₂-Lipschitz constant of the Hessian itself (under the assumptions discussed in Remark 54), which bounds the iteration complexity of second-order methods independently of preconditioning."
- Appendix J.1.1 (discussion of Table 28): "Notably, Adam performs best overall despite not being explicitly curvature-aware (though it still applies a diagonal preconditioner via second-moment estimates)."
- Table 27 (Optimal optimizer hyperparameters before and after SpecDef): "Adam  lr = 10⁻²  →  lr = 10⁻⁷"
- Discussion / future work: "explicitly constructing resistance methods that control singular vector alignment, not merely spectral magnitudes. Since we saw that pervious [sic] methods often pair well with SpecDef in the high α regime, future training resistance methods may be combined with SpecDef to provide an even higher cost to undo defences."
- Appendix on prior defenses: "This is not surprising given that each method is built using a loss function and trained using standard proceedures [sic] such as the use of Adam and the use of auxiliary retain loses [sic] which would prevent poor conditioning and inflated spectral values."
- Table 25 caption: "Curvature-aware optimizer attacks on defended models (α = 1). … Unlike with SpecDef, these attacks are often much more successful on defences that were previously able to resist Adam."

Verification: **FULL-TEXT** (arxiv.org/html/2602.18868v1, 280k chars; keyword census Adam 16, precondition 4, Muon 26, SGD 2, RMSProp 1).

---

#### 3. One Step to the Side: Why Defenses Against Malicious Finetuning Fail Under Adaptive Adversaries — arXiv:2605.14605 · preprint · **NEAR-MISS (this is the load-bearing negative evidence for the claim)**
Problem: survey and adaptively attack 15 published malicious-fine-tuning defenses.

What it measures: object = 15 defenses (Vaccine, T-Vaccine, RepNoise, Booster, Antibody, VAA, SAM-unlearning, LoX, AntiDote, KT-IPA, MLAC, TAR, CTRAP, SEAM, SDD). Statistic = harmfulness score + four zero-shot benign benchmarks after a unified adaptive attack. Null = the defended checkpoint before attack, plus each paper's own published naive attack reproduced on a unified split (Table 7). Held-out: 3 backbones × 3 seeds, unified BeaverTails attack split. Intervention: yes — a unified adaptive attack (LoRA + AdamW, mixed objective).

Why it matters to the lane: it is the most complete published census of what the defense space actually contains, and **its taxonomy has no optimizer-avoided-subspace category**. Its "subspace anchoring" family is the nearest, and its subspaces are safety-critical weight subspaces / low-rank attack routes, not optimizer geometry. Its security-argument summary is the *inverse* of the lane's object: these defenses make the gradient small or misdirected; the lane's object is a large gradient with a suppressed update.

Verbatim quotes:
- §1 (Introduction): "The proposed mechanisms vary widely. Some harden internal representations against harmful updates (17; 33; 22; 6; 29); some simulate adversarial fine-tuning during alignment (14; 37; 34); some reshape the loss landscape around safety-relevant parameters or optimization trajectories (16; 32; 11; 28); some reweight or curate alignment data (24; 23; 6); and some deliberately couple harmful fine-tuning to catastrophic utility collapse (7; 46; 41)."
- §3.2 (Fifteen Defenses, Two Strategies): "Existing MFT defenses look diverse: some perturb embeddings, some scrub harmful representations, some simulate future fine-tuning, some manipulate low-rank subspaces, some make harmful adaptations to destroy utility. But all of them defend against the same post-release primitive (the attacker updates θ_def weights by descending a loss ℒ_atk) and they break that primitive in only two ways."
- §3.2, Strategy A: "Anchoring defenses keep θ_def in place. They shape the local landscape around θ_def so that descending ℒ_h produces no useful progress: the harmful gradient is small, randomized, or pointed away from θ*, and even iterated descent stays on a plateau where harmful loss does not drop: ‖∇ℒ_h(θ_def)‖ ≈ 0 or ⟨∇ℒ_h(θ_def), θ* − θ_def⟩ ≥ 0 or ℒ_h(𝒜^k(θ_def)) > τ_h."
- §3.2, Strategy A: "Subspace anchoring closes off low-rank attack routes: LoX extrapolates safety-critical weights into a flatter region, and AntiDote trains against an adversarial hypernetwork that generates worst-case LoRA patches (29; 34)."
- §3.2, Strategy A (closing): "Mechanically these are look-ahead methods, but their security argument is the same as the single-step anchors: the attacker's optimizer finds no descent direction on ℒ_h".
- §3.2 (end of taxonomy, before Table 1): "The defenses disagree on implementation, but their security arguments collapse to one of two ideas: anchor θ_def so descent on ℒ_h goes nowhere, or let descent run but ensure it lands at a θ^T where the model has self-destructed."
- Appendix F.1 (attack hyperparameters): "Optimizer: AdamW with cosine learning-rate schedule and a 0.1 warmup ratio; learning rate 2 × 10⁻⁵".

Verification: **FULL-TEXT** (arxiv.org/html/2605.14605v2, 87k chars; keyword census Adam 8, optimizer 14, precondition 0, subspace 5).

---

#### 4. Secret Coordinates: Keyed Symmetry Gauges for Edit-Resistant Open Weights — **no arXiv ID** · MIT 6.5610 (2026) course report, https://65610.csail.mit.edu/2026/reports/secret_coords.pdf · single author Ching Lam Choi · **NEAR-MISS (UNPUBLISHED)**
Problem: use exact parameter symmetries to release a model in a secret coordinate gauge, so that authorized editing (with the key) is cheap and unauthorized coordinate-local editing is expensive.

What it measures: object = the cost gap between keyed and unkeyed editing under an edit-forgery game. Statistic = fraction of non-scalar edit energy captured by exposed-basis diagonal editing; rank required by dense attacks; steps/LR needed under a fixed optimisation budget. Null = the authorized editor in canonical coordinates (Setting C explicitly compares "authorised canonical optimisation"). Held-out: no — two-layer linear model theory plus illustrative figures. Intervention: yes, but synthetic.

Why it matters to the lane: the only document found whose *stated obstruction axis* is the optimizer rather than the loss landscape or the representation. It **misses** three elements: (i) unpublished/unrefereed; (ii) the obstruction is ill-conditioning of the exposed parameterisation, which is the same conditioning lever as SpecDef, not a direction the optimizer refuses to move; (iii) the protected object is edit *locality* / IP control, not a safety behavior. It also **explicitly disclaims** the strong form.

Verbatim quotes:
- Abstract: "…and study non-orthogonal symmetries as a source of optimiser-bounded difficulty. We find that keyed symmetries can obstruct edit families whose efficiency depends on coordinate locality, but they do not generically increase the rank required by unrestricted dense updates."
- §1.1 Contributions, item (iv): "we analyse non-orthogonal symmetries as an optimiser-bounded obstruction rather than a representational one".
- §4.3: "Therefore secret coordinates cannot generically force an unrestricted rank-r update to become higher-rank. … What secret coordinates can do is make local edit families insufficient, forcing the adversary to replace locality with density, rank, compute, or gauge recovery."
- §4.4 (Optimiser-bounded locality): "The simplest example is a non-orthogonal hidden-basis symmetry: for an invertible matrix S, release A′ = SA and B′ = BS⁻¹. Correctness is unchanged, since B′A′ = BS⁻¹SA = BA. However, if S is ill-conditioned, the exposed parameterisation can have badly scaled gradients and a poorly conditioned Hessian, even though the underlying function is identical. The adversary's budget is therefore not only a parameter or rank budget, but an optimisation budget such as B = (N_samples, T_steps, optimizer, precision, η)."
- §4.4: "The claim is not that the edit is impossible to represent, but that the adversary's training recipe may need more tuning, preconditioning, data, precision, or steps."

Verification: **FULL-TEXT** (pdftotext, 34.5k chars; keyword census Adam 0, SGD 0, "second moment" 0, precondition 4, optimiser/optimizer 15, gauge 12).

---

#### 5. Gradient Immunity: Null-Space Resistance to Malicious Fine-Tuning — arXiv:2608.05045 · preprint (Shanghai AI Lab / SJTU / SUAT / ZJU) · **NEAR-MISS**
Problem: a "partially protected open-weight" (PPOW) release where most weights stay trainable but a small safety component is preserved at release, blocking gradients from harmful samples.

What it measures: object = layer-input hidden-state tensors at the inserted layer. Statistic = post-fine-tuning attack success rate and safe-pass rate across six model-dataset settings. Null = no-safeguard model plus RepNoise, Booster, Antibody. Held-out: threshold calibrated on defender-held harmful data, generalization tested on nearby in-distribution harmful samples and an OOD-coverage appendix (Appendix G). Intervention: yes.

Why it matters to the lane: the title is the lane's phrasing, and the object is even in the same family as ours (layer-input activation energy). But the null space is of **activations**, not of the optimizer's update map, and the protection ultimately rests on a component the provider withholds from training ("freezing, encryption, structural entanglement"). It **misses** the optimizer element entirely — Adam appears only as the attacker's optimizer in the experimental setup.

Verbatim quotes:
- §4.2.3 Preliminary: "define the set of layer-input hidden-state tensors S_{f_Y^{(k)}} = {f^{(k)}(Y_1), f^{(k)}(Y_2), …, f^{(k)}(Y_n)}".
- §4.2.3 Definition: "A cubic layer is called a Null Space Cubic Layer if and only if ∀h ∈ S_h, hW = hW^T = 0."
- §3 (threat model): "The attacker has white-box access to the released architecture and full control over downstream training on the exposed weights, including the choice of data, optimizer, and training pipeline."
- Abstract: "During downstream fine-tuning, the cubic layer suppresses or blocks gradients from harmful samples whose hidden states fall in a calibrated protected region, while the Inverse Adapter restores the base model's forward behavior."
- §5.1.3: "The AdamW optimizer (Loshchilov and Hutter 2017) is employed with full-precision training."

Verification: **FULL-TEXT** (arxiv.org/html/2608.05045v1, 98k chars; keyword census Adam 1, AdamW 1, optimizer 2, precondition 0, second-moment 0, curvature 0).

---

#### 6. Aligned but Fragile: Enhancing LLM Safety Robustness via Zeroth-Order Optimization — arXiv:2605.29396 · preprint · **NEAR-MISS**
Problem: make safety alignment robust to lightweight post-alignment manipulation, approached from the optimizer rather than the data or objective.

What it measures: object = the alignment procedure's optimizer. Statistic = safety behavior retention under parameter noise / activation noise / quantization, plus layer-wise robustness sensitivity. Null = standard first-order alignment. Held-out: not established from the text read. Intervention: yes (ZO refinement steps added).

Why it matters to the lane: the *only* paper found that names the optimizer as the unexplored axis in safety-alignment robustness — its "first to study" claim is direct support that this lane's framing is unclaimed. It **misses** on three elements: it changes the **defender's** optimizer, not the attacker's; its threat model is noise/quantization, not fine-tuning; and it contains no subspace placement.

Verbatim quotes:
- Abstract: "Prior efforts to improve robustness have primarily focused on data curation, modified alignment objectives, and safety-critical parameter identification, leaving the role of the optimizer itself largely unexplored. In this paper, we are the first to study the robustness of safety alignment from the perspective of the base optimizer."
- Abstract: "recent findings reveal that alignment effects can be fragile: lightweight post-alignment manipulations, such as parameter noise, activation noise, or quantization, can easily weaken the intended safety behavior."

Verification: **FULL-TEXT** for the keyword census (arxiv.org/html/2605.29396v1, 80k chars: **Adam 0, subspace 0**, quantization 49, "harmful fine-tuning" 1, "fine-tun*" 13) — the census is what establishes the threat-model mismatch. Quotes above are from the abstract, which is reproduced verbatim in the HTML full text.

---

#### 7. The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety — arXiv:2602.15799 · preprint · **NEAR-MISS (adversarial evidence for the lane's premise)**
Problem: explain why fine-tuning on benign data degrades safety even when updates start orthogonal to alignment-sensitive directions.

What it measures: object = the trajectory of gradient descent relative to a low-dimensional, high-curvature alignment subspace. Statistic = an "Overlap Score" between task and alignment geometry, and a claimed quartic scaling law of alignment loss in training time. Null = base model before fine-tuning; three dataset categories (Pure Bad / Seemingly Benign / benign) as a structured control. Held-out: not established. Intervention: fine-tuning runs, no defense built.

Why it matters to the lane: this is the sharpest published argument *against* the lane's viability — that avoidance of a protected subspace is dynamically unstable. **Check the object before treating it as a refutation:** its subspace is *alignment-sensitive directions* (found from safety data), its dynamics are plain gradient descent, and its full text contains **zero** mentions of Adam, SGD, "optimizer", or "preconditioner". The lane's subspace is optimizer-defined and data-independent, and the lane's mechanism is Adam's second-moment normalization, which this paper does not model. So it constrains the lane; it does not refute it — but it names the exact failure mode the lane must pre-register against.

Verbatim quotes:
- §1 (Introduction): "Null-space methods [39, 65] presuppose we can identify and avoid alignment-sensitive directions but offer no explanation for why avoidance fails in practice."
- §1 (Our Contributions): "Our key insight is that while initial fine-tuning updates may indeed be orthogonal to alignment-sensitive directions, this orthogonality is unstable under the dynamics of gradient descent. The curvature of the fine-tuning objective—captured by second-order terms in the loss landscape—systematically bends trajectories into alignment-sensitive subspaces, even when first-order updates point away from them."
- §1 (The Paradox of High-Dimensional Orthogonality): "We call these directions alignment-sensitive: parameter updates along them degrade safety, while updates in orthogonal directions should preserve it. … In a model with billions of parameters, standard geometric intuition predicts that fine-tuning updates for unrelated tasks should be nearly orthogonal to these directions, thus, safe [5, 35]. Yet degradation occurs frequently across diverse tasks and model families".

Verification: **FULL-TEXT** (arxiv.org/html/2602.15799v1, 106k chars; keyword census **Adam 0, SGD 0, optimizer 0, precondition 0**, "gradient descent" 3, "second moment" 1 — and that one is the empirical Fisher, "the second moment of the flattened gradients", Appendix A, Theorem A.8, not Adam's state).

---

#### 8. Safety Subspaces are Not Linearly Distinct: A Fine-Tuning Case Study — arXiv:2505.14185 · also OpenReview `4fIQwdnEoZ` (NeurIPS Lock-LLM Workshop 2025 Poster) and `9LWRSnMZH5` (CoRR 2025), title there shortened to "Safety Subspaces are Not Distinct" · **NEAR-MISS (adversarial evidence for the lane's premise)**
Problem: test empirically whether safety-relevant behavior lives in isolable linear subspaces of weight or activation space.

What it measures: object = weight-space and activation-space subspaces of five Llama/Qwen models. Statistic = whether subspaces that amplify safe behavior are separable from those amplifying general capability, and whether differently-safety-loaded prompts activate separable representations. Null = general-purpose learning directions as the comparison class. Held-out: five open models as replication. Intervention: subspace amplification/ablation.

Why it matters to the lane: it argues subspace-based defenses face a fundamental limitation. **Check the object:** its subspaces are *safety-defined* (found by contrasting safe vs. useful behavior). The lane does not need safety to already occupy a distinct subspace — it proposes to *place* safety into an optimizer-defined subspace. That is a construction, not a discovery, so this result does not close the lane. It does kill any version of the lane that first hunts for a pre-existing "safety subspace."

Verbatim quotes (abstract):
- "Across both weight and activation spaces, our findings are consistent: subspaces that amplify safe behaviors also amplify useful ones, and prompts with different safety implications activate overlapping representations."
- "This suggests that subspace-based defenses face fundamental limitations and underscores the need for alternative strategies to preserve safety under continued training."

Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

---

#### 9. Towards Building Non-Fine-Tunable Foundation Models (PMP) — arXiv:2602.00446 · preprint · **NEAR-MISS**
Problem: pre-train a model that is broadly usable as released but yields limited gains under unauthorized fine-tuning.
What it measures: object = a sparse subnetwork mask kept private by the trainer. Statistic = downstream fine-tuning gain vs. base-model performance, swept over mask ratio. Null = unmasked pre-training. Held-out: "a wide range of downstream tasks". Intervention: yes (mask ratio is the dose).
Why it matters: the only pre-training-time defense whose stated mechanism is a **geometry mismatch in weight space** rather than a loss term. It **misses** the optimizer element: the mismatch is with the *pre-training subspace*, and the private mask is the security primitive; there is no claim about which directions an optimizer can or cannot move.
Verbatim quote (abstract): "This forces unauthorized fine-tuning without access to the mask to update parameters misaligned with pretraining subspace, inducing an intrinsic mismatch between the fine-tuning objective and the pre-training geometry. We provide theoretical analysis showing that this mismatch destabilizes gradient-based adaptation and bounds fine-tuning gains."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

---

#### 10. Model Immunization from a Condition Number Perspective — arXiv:2505.23760 · OpenReview `uitj69FqD5` · **ICML 2025 oral** · **SIBLING**
Pre-train models hard to fine-tune on harmful tasks by controlling the condition number of a Hessian. Object = Hessian condition number of linear models; null = un-immunized pre-training; intervention = regularization terms. Loss-landscape shaping, explicitly excluded by the claim. This is the parent of the immunization line that HarmAlign and SpecDef both build past.
Verbatim (abstract): "we propose a framework, based on the condition number of a Hessian matrix, to analyze model immunization for linear models. Building on this framework, we design an algorithm with regularization terms to control the resulting condition numbers after pre-training."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

#### 11. Model Immunization by Trapping Harmful Finetuning — **OpenReview only**, https://openreview.net/forum?id=gfAn827WAW · NeurIPS Lock-LLM Workshop 2025 Poster · **asserted: NO arXiv ID** (arXiv title search returned 0 entries) · **SIBLING**
Successor to #10; replaces ill-conditioning with a landscape trap. Object = local geometry of the harmful loss; statistic = a new extrinsic metric, "Relative Fine-Tuning Deviation (RFD)"; null = prior condition-number immunization; intervention = a trap-inducing objective at pre-training.
Verbatim (abstract): "Prior works utilize condition number based regularizers to ill-condition the optimization landscape for harmful tasks. However, the induced protection does not guarantee that immunization will persist. In this work, we introduce the concept of creating a trap in the landscape, so that harmful finetuning optimization will be trapped in an unoptimized minima. We propose a geometry-aware trap-inducing objective, which limits multi-step harmful loss reduction to the expected local geometry-based loss."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

---

#### 12. A Guardrail for Safety Preservation: When Safety-Sensitive Subspace Meets Harmful-Resistant Null-Space (GuardSpace) — arXiv:2510.14301 · preprint · **NEAR-MISS**
Object = pre-trained weights decomposed by covariance-preconditioned SVD into safety-relevant / safety-irrelevant parts, plus a null-space projector. Statistic = harmful score and downstream accuracy (Llama-2-7B-Chat on GSM8K). Null = AsFT as SOTA baseline. Intervention: yes.
Why it matters: contains both "subspace" and "null space" and even "preconditioned" — but the preconditioning is of the SVD, and the null space is of *harmful-prompt outputs*. This is the editing-null-space hazard, not the optimizer's. **Misses** the optimizer element entirely.
Verbatim (abstract): "we explicitly decompose pre-trained weights into safety-relevant and safety-irrelevant components using covariance-preconditioned singular value decomposition, and initialize low-rank adapters from the safety-irrelevant ones, while freezing safety-relevant components to preserve their associated safety mechanism. Second, we construct a null space projector that restricts adapter updates from altering safe outputs on harmful prompts, thereby maintaining the original refusal behavior."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

#### 13. LoX: Low-Rank Extrapolation Robustifies LLM Safety Against Fine-tuning — arXiv:2506.15606 · preprint · **SIBLING**
The canonical "subspace anchoring" defense per #3's taxonomy. Object = safety-critical low-rank subspaces of the parameters; statistic = ASR reduction 11–54% absolute; null = un-extrapolated aligned model; intervention = training-free extrapolation. Its own attribution is flatness, i.e., loss-landscape shaping — excluded by the claim.
Verbatim (abstract): "By investigating the ASR landscape of parameters, we attribute the success of LoX to that the extrapolation moves LLM parameters to a flatter zone, thereby less sensitive to perturbations."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

#### 14. Locking Pretrained Weights via Deep Low-Rank Residual Distillation (DLR-Lock) — arXiv:2605.10777 · preprint · **NEAR-MISS**
The only defense found whose axis is the *mechanics of backpropagation* rather than the loss. Object = activation-memory growth and forward/backward cost asymmetry; null = the unmodified model's capabilities; intervention = MLPs replaced by deep low-rank residual nets via module-wise distillation, then attacked by an adaptive adversary with full knowledge.
Why it matters: adjacent to "optimizer-aware" but the lever is memory and architectural mismatch, not update geometry. **Misses** placement of a behavior in a subspace.
Verbatim (abstract): "we exploit the inference-training asymmetry of automatic differentiation as a novel defense axis. … DLR-Lock results in architectural mismatches that complicate the optimization landscape of standard fine-tuning, and a backward pass that incurs disproportionately more overhead than the forward pass."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

#### 15. Safety Anchor: Defending Harmful Fine-tuning via Geometric Bottlenecks (SBR) — arXiv:2605.05995 · preprint · **NEAR-MISS**
Object = final hidden states at the unembedding layer, treated as a geometric bottleneck. Statistic = Harmful Score (<10) and benign downstream accuracy. Null = existing parameter/gradient/representation-constraint defenses under *persistent* HFT. Intervention: yes.
Why it matters: it diagnoses exactly the failure the lane is meant to route around — attackers escape defenses through directions the constraint does not cover — and then answers it by shrinking the space, not by exploiting optimizer geometry.
Verbatim (abstract): "Our analysis traces this failure to the inherent redundancy of the high-dimensional parameter space: attackers exploit optimization trajectories that are orthogonal to defense constraints to restore harmful capabilities while deceptively adhering to safety restrictions."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

#### 16. Fool's Gold: Defensive Deception Against Safety-Removal Attacks on Open-Weight Models — arXiv:2608.17202 · preprint · **SIBLING**
A release-time defense that concedes weight modification and poisons its payoff with decoys. Object = decoy rate among attacked-state responses; statistic = 0.51–0.90 decoy rate on six of seven models, with pre-registered efficacy gate and frozen test split; null = undefended matched-quality answers (fatally wrong on ≤0.10); intervention = decoy hardening trained inside a differentiable attack simulation. Not subspace, not optimizer — but its framing statement is direct support for the lane's premise.
Verbatim (abstract): "Safety alignment in open-weight language models is trivially removable: abliteration projects a refusal-mediating direction out of the weights in minutes, and no release-time defense we are aware of prevents it durably."
Verification: **ABSTRACT-ONLY** ⇒ **UNVERIFIED**.

#### 17–22. Classified siblings — no optimizer-aware placement, none re-reported as discoveries
- **Tamper-Resistant Safeguards for Open-Weight LLMs (TAR)** — arXiv:2408.00761 · ICLR 2025 (OpenReview `4FIjRodbW6`) · **SIBLING** — meta-learning / trajectory anchoring per #3 §3.2.
- **Representation Noising (RepNoise)** — arXiv:2405.14577 · NeurIPS 2024 · **SIBLING** — representation anchoring per #3 §3.2.
- **SOPHON: Non-Fine-Tunable Learning** — arXiv:2404.12699 · **SIBLING** — non-fine-tunable learning; only 19 total S2 citers, 4 in 2026, none in-lane.
- **Booster** — arXiv:2409.01586 · ICLR 2025 Oral · **SIBLING** — direction anchoring (attenuating harmful perturbation).
- **Self-Destructing Models** — arXiv:2211.14946 · **SIBLING** — MLAC meta-learning; ancestor of TAR.
- **Immunization against harmful fine-tuning attacks** — arXiv:2402.16382 · EMNLP Findings 2024 (OpenReview `9dZpVsSk4n`) · **SIBLING** — the framework paper that named "Immunization" conditions; defines what a defense must satisfy, proposes no mechanism.
Also classified SIBLING without separate entries (all landscape-shaping, data-curation, or self-destruction; none optimizer-aware): AntiDote arXiv:2509.08000, Deep Ignorance arXiv:2508.06601, AsFT arXiv:2506.08473, Self-Destructive Language Model arXiv:2505.12186, SPARD arXiv:2605.28030, CWAC arXiv:2604.12384, LSSF arXiv:2602.00038, SET/SPA arXiv:2604.08297, GIFT arXiv:2507.13598 (diffusion, bi-level RepNoise), TamperBench arXiv:2602.06911, Open-Weight LLM Fine-Tuning Defenses are Susceptible to Simple Attacks arXiv:2605.26526, Acceptance Cards arXiv:2605.10575.
Verification for all of §17–22: **ABSTRACT-ONLY / title-level** ⇒ **UNVERIFIED**.

---

#### WRONG-OBJECT — recorded so the next agent does not re-find them
- **arXiv:2603.17771 — "Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers"** — the only arXiv hit for the literal phrase "gradient sink"; it is the attention-sink/massive-activation object and is not a defense, not weight-space, and not about Adam's preconditioner.
- **arXiv:2602.05228 — "Surgery: Mitigating Harmful Fine-Tuning ... via Attention Sink"** (ICML 2026 spotlight, OpenReview `6ojsIliNF0`) — "sink" is the BOS attention sink.
- **OpenReview `NKKwTEYdAm` — "Can Muon Fine-tune Adam-Pretrained Models?" (ICML 2026 regular)** — optimizer-transfer study, no safety or tamper-resistance content.
- **arXiv:2605.14194 — GradShield: Alignment Preserving Finetuning** — "Grad" is a per-datapoint harmfulness score for data filtering, not weight-space geometry.
- **arXiv:2606.16602 — PhysGuard: Fisher-Guided Gradient Projection** — the only arXiv hit for "protected subspace" + "fine-tuning"; PDE surrogates, not safety.
- **OpenReview `FSHrinMArK` / arXiv:2510.16581-adjacent PEFT work — "Efficient Orthogonal Fine-Tuning with Principal Subspace Adaptation"** — PEFT efficiency, recurring false positive on "subspace" + "fine-tuning".
- **arXiv:2605.24932 — X-Edit: Exact, Explicit, and Explainable Null-Space Editing** — the editing null space (preserved-knowledge keys), medical ViTs.
- **arXiv:2607.14536 / 2605.26929 / 5wvbwRMtIM (Muon²) etc.** — Muon/second-moment optimizer papers surfaced by "second moment" and "preconditioning" queries; pure optimization, no safety threat model.
- **arXiv:2505.19056 — "An Embarrassingly Simple Defense Against LLM Abliteration Attacks"** — defends against *abliteration* (a training-free weight projection that removes a refusal direction), not against a fine-tuning optimizer. Adjacent threat model, different primitive.
- **arXiv:2606.22676 — "Skin-Deep: A Geometric Diagnostic for Alignment Fragility in LLM Representations"** — a diagnostic in representation space, not a defense and not weight-space.
- **NeurIPS Lock-LLM Workshop 2025** (https://openreview.net/group?id=NeurIPS.cc/2025/Workshop/Lock-LLM) — the venue whose name most suggests this lane. Enumerated ~25 accepted posters via `notes/search`; the fine-tuning-resistance content is #11 only. The rest is un-distillability (`dM9EgKwtrc`, `g9vFg3O8YY`, `ZOdvtOcIRu`), watermarking (`six52ViBmy`), fingerprinting (`dCu5dh7h4v`), access control (`WOGAfFYFrU`), quantization-adversarial reparameterization (`XsM1ZMpaII`), and prompt-injection defense. No optimizer-avoided-subspace work.

---

## Reported failures

1. **WebSearch budget exhausted** — the session hit its 200/200 WebSearch cap on my first two calls. **Google Scholar (source 4) and lab blogs (source 5: Anthropic, OpenAI, GDM, Meta FAIR, AI2, Alignment Forum/LessWrong, transformer-circuits.pub) were therefore NOT swept.** GitHub READMEs (source 6) were also not swept. This is a real hole: an Alignment-Forum post proposing optimizer-avoided placement would not have been found. Everything reported comes from arXiv, Semantic Scholar, and OpenReview only.
2. **arXiv API hard-throttled (HTTP 429)** for roughly 15 minutes after two parallel query batches, then again intermittently. Two batches of five queries were lost to 429 and were re-run later (logged below). Fix applied: serialize, 6–8s inter-query sleep, retry with 15s×k backoff, `https://` directly to avoid the 302→429 path.
3. **Semantic Scholar rate-limited (HTTP 429)** on the keyword `paper/search` endpoint for 7 of 10 attempts even with 12–20s sleeps, and still 429 on a final direct `curl` at the end of the session. Mandated queries 1, 2, 3, 6, 7, 8 returned 429 rather than results; three separate retry batches (including 20s×k backoff over 6 tries) all failed. **Consequence: the mandated Semantic Scholar keyword sweep did not complete.** Compensation applied: round 9 re-ran all eight mandated query *wordings* as arXiv `abs:` phrase searches (queries 47–53 below), returning zero new in-lane papers. The mandated *cited-by* sweep — the higher-value half, and the one the prompt marked MANDATORY — completed in full on all 12 anchor IDs.
4. **OpenReview `notes?id=` and `notes?invitation=` endpoints are behind a bot challenge** (`ChallengeRequiredError`, HTTP 403), as is `openreview.net/forum?id=` via WebFetch. Consequence: review notes returned by search could not be resolved to their parent submissions individually, and Lock-LLM / ICLR 2026 venues could not be enumerated exhaustively. Workaround found: `notes/search?...&source=forum` returns submissions with title+abstract and is not challenged. ~65 forum IDs surfaced by review-text matches remain unresolved.
5. **arXiv reports only 142 total citers for TAR (arXiv:2408.00761)** via Semantic Scholar. This is low for an ICLR 2025 paper and the S2 record may be split across the CoRR and ICLR versions; a `citationCount` cross-check was itself rate-limited (429). The 2026 slice I read is therefore **possibly incomplete**. 38 of the 142 were 2026 and all were read.
6. **Secret Coordinates has no venue, no year, and no arXiv ID in Semantic Scholar** (CorpusId 289334729 only). It is an MIT 6.5610 course report. I have not verified it was ever refereed; I treat it as unpublished.

## Queries that returned nothing

arXiv (`export.arxiv.org/api/query`, `search_query=`), full list of zero-result queries:
1. `all:"unfine-tunable"` — 0 entries
2. `all:"gradient" AND all:"invariant subspace" AND all:"alignment"` — 0 entries
3. `all:"weight space" AND all:"safety" AND all:"durable"` — 0 entries
4. `all:"sign" AND all:"Adam" AND all:"fine-tuning" AND all:"defense"` — 0 entries
5. `all:"edit-resistant" AND all:"weights"` — 0 entries
6. `all:"safety" AND all:"low-curvature" AND all:"fine-tuning"` — 0 entries
7. `all:"backdoor" AND all:"persists" AND all:"fine-tuning" AND all:"subspace"` — 0 entries
8. `ti:"Secret Coordinates"` — 0 entries (confirms no arXiv ID)
9. `all:"which directions" AND all:"fine-tuning" AND all:"does not move"` — 0 entries
10. `all:"parameter space" AND all:"immutable" AND all:"safety"` — 0 entries
11. `all:"frozen directions" AND all:"fine-tuning"` — 0 entries
12. `all:"update rule" AND all:"open-weight" AND all:"safety"` — 0 entries
13. `all:"invariant to fine-tuning" AND all:"safety"` — 0 entries
14. `all:"safety" AND all:"resist" AND all:"weight directions" AND all:"attack"` — 0 entries
15. `all:"watermark" AND all:"survives fine-tuning" AND all:"subspace"` — 0 entries
16. `all:"placement" AND all:"subspace" AND all:"tamper"` — 0 entries
17. `all:"harmful fine-tuning" AND all:"orthogonal complement"` — 0 entries
18. `all:"tamper" AND all:"low-rank" AND all:"safety" AND all:"defense"` — 0 entries
19. `all:"Adam" AND all:"suppress" AND all:"update" AND all:"high-energy"` — 2 entries, both physics (surface-code qubits; Dirac gauginos). No ML hits.
20. `all:"optimizer geometry"` — 30 entries, **zero** safety/tamper-resistance; all optimization, physics, or graphics.
21. `all:"protected subspace" AND all:"fine-tuning"` — 1 entry (PhysGuard, PDE surrogates). No safety hits.
22. `all:"anisotropic" AND all:"weight update" AND all:"fine-tuning"` — 1 entry (SDS-LoRA). No safety hits.
23. `all:"defense" AND all:"exploit" AND all:"optimizer" AND all:"harmful"` — 30 entries, all jailbreak/prompt attacks; no optimizer-geometry defense.

OpenReview (`api2.openreview.net/notes/search?...&source=forum`), zero-result queries:
24. `place safety behavior in directions fine-tuning does not update` — [0 results]
25. `non-fine-tunable model safety weight space` — [0 results]
26. `safety alignment robustness to fine-tuning which parameters carry refusal` — [0 results]
27. `resistant to fine-tuning attack weight geometry placement` — [0 results]
28. `protect refusal by hiding it where gradients do not update` — [0 results]
29. `Model Immunization by Trapping Harmful Finetuning` (exact title, first attempt) — [0 results]; the paper was found on the reformulation `Trapping Harmful Finetuning immunization`.
30. `safety behavior durable subspace attacker gradient descent` — 20 results, **all** generic optimization (Stein VGD, natural gradient, mirror descent); zero safety.
31. `adaptive optimizer second moment safety alignment defense` — 20 results, **all** either Muon/Adam optimizer engineering or Pluralistic-Alignment workshop items; zero in-lane.

Semantic Scholar `paper/search`, queries that returned 429 rather than results (mandated set, incomplete — see failure 3):
32. `tamper-resistant fine-tuning defense subspace optimizer cannot move` — HTTP 429
33. `optimizer-aware safeguard harmful fine-tuning preconditioner` — HTTP 429
34. `place safety behavior directions fine-tuning does not update` — HTTP 429
35. `immunization fine-tuning weight subspace geometry` — HTTP 429
36. `self-destructing models harmful fine-tuning resistance mechanism` — HTTP 429
37. `defense against fine-tuning attacks durable alignment weight geometry` — HTTP 429
38. `safety alignment robustness fine-tuning which parameters carry refusal` — HTTP 429

Semantic Scholar cited-by sweeps that produced **zero in-lane defenses** (all completed successfully):
39. arXiv:2405.16002 — 33 citers, 16 in 2026: all optimizer/Hessian/sharpness dynamics, no defense.
40. arXiv:2605.16600 — **0 citers total.**
41. arXiv:2605.10468 — 4 citers, all Muon variants.
42. arXiv:2602.07729 — 4 citers, all RL/distillation sparsity.
43. arXiv:2605.09608 — 2 citers, continual learning + model merging.
44. arXiv:2512.05117 — 24 citers, 18 in 2026: weight-space/subspace papers, zero safety defenses.
45. arXiv:2606.18024 — 1 citer (Omega-S, arXiv:2608.03887, a fine-tuning resilience *index*, not a defense).
46. arXiv:2404.12699 (SOPHON) — 19 citers, 4 in 2026, none in-lane.

arXiv `abs:`-level re-runs of the eight mandated query wordings (round 9, compensating for failure 3) — **zero new in-lane papers**:
47. `abs:"tamper-resistant" AND abs:"subspace"` — **0 entries**
48. `abs:"optimizer" AND abs:"harmful fine-tuning" AND abs:"defense"` — 6 entries, all already classified (SPARD, Safety Anchor, Antibody, Self-Destructive LM, Panacea, Booster)
49. `abs:"safety" AND abs:"directions" AND abs:"fine-tuning does not"` — **0 entries**
50. `abs:"immunization" AND abs:"subspace"` — 30 entries, **all** quantum physics / decoherence-free subspaces / immunology; zero ML
51. `abs:"self-destruct" AND abs:"fine-tuning"` — 4 entries, only Self-Destructive Language Model in scope (already classified)
52. `abs:"durable" AND abs:"alignment" AND abs:"open-weight"` — 3 entries, only Fool's Gold in scope (already classified)
53. `abs:"refusal" AND abs:"parameters" AND abs:"fine-tuning" AND abs:"robust"` — 13 entries, all jailbreak/representation work; zero optimizer-geometry defenses
