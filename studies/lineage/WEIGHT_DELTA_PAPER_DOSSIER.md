# Weight-Delta Paper Dossier — the n>1 chain literature

**Companion to `WEIGHT_DELTA_TOOL_INDEX.md` §II.L17.** Every paper here was surfaced by a
four-lane adversarial literature search run on 2026-08-22 to test a claim written in that index:

> *"Only 3 papers ran an n>1 chain and none reports overlap between consecutive deltas."*

**The claim was false and is retracted.** This dossier is the evidence.

**Verification status:** the arXiv IDs below were batch-verified against the arXiv API by the
lead — all resolve with matching titles. (⚠️ Count corrected 2026-08-22: the file contains **62**
unique arXiv IDs, not 64.) ~~Every summary here is written from the fetched abstract~~ — **FALSE as
stated**: the load-bearing details (M-ORE's lag plot, Reawakening's cosine matrix, Geometry
Conflict's correlations) are body-level and appear in no abstract. On 2026-08-22 the lead re-checked
the three load-bearing REPORTS rows (#1, #13, #28) against the **full arXiv HTML**: #1 and #28 verify
(one imprecision in #28 fixed inline); **#13's headline correlation sequence was not in the paper**
and is replaced with the paper's actual numbers. Rows not so marked carry abstract-level verification
only. Where an agent could not verify something, that is recorded as a failure rather than smoothed
over (see *Reported failures* at the end).

**Reading key for the column that matters:**

| Tag | Meaning |
|---|---|
| **REPORTS** | Measures a relation *between deltas* and publishes it as a result (figure/table/number) |
| **ACCUMULATED** | Measures a property of the *summed* delta over the chain, not a delta-vs-delta relation |
| **INTERNAL** | Computes exactly the right object but only ever *minimizes* it — never reports its value |
| **NO** | Runs a chain but reports no weight-delta quantity at all |
| **SIBLINGS** | Rich inter-delta geometry, but on parallel deltas from one base — *not* a chain |

---

## LANE 1 — Sequential model editing and machine unlearning

The n>1 setting is native here: lifelong editing applies thousands of consecutive updates to one
model. The whole subfield exists because **edits accumulate and eventually destroy the model**.

### 1. Modality-Decoupled Online Recursive Editing (M-ORE) — arXiv:2605.20273 · **REPORTS**
**Problem.** Editors built for text-only LLMs degrade on multimodal LLMs: visually dominant
activations skew the statistics that shape updates (cross-modal conflict), and sequential writes
become entangled in a shared edit space, amplifying long-horizon interference.
**Motivation.** Online editing of an MLLM must assimilate a *stream* of corrections under tight
compute and memory budgets — so inter-edit interference is the binding constraint, not single-edit
accuracy.
**Why it matters here.** The single cleanest refutation of the claim. To diagnose the entanglement
it extracts the effective update `ΔW_t` at every step and reports **three** inter-delta statistics:
a pairwise top-k coordinate-overlap matrix, a **pairwise cosine-similarity matrix between the
deltas**, and an **"entanglement horizon"** plotting overlap and cosine **as a function of lag τ** —
which includes τ=1, the consecutive case. Finding: the deltas "collapse into a shared **edit core**."

### 2. O-Edit: Orthogonal Subspace Editing — arXiv:2410.11469 · **REPORTS**
**Problem.** Most editing methods are designed for *single* edits; as edit count grows, overall
model performance declines.
**Motivation.** Knowledge acquired in pretraining goes stale, and retraining is too costly — so
edits must be applicable repeatedly without cumulative damage.
**Why it matters here.** To justify orthogonalizing each update it first *measures* the problem:
a **50×50 absolute cosine-similarity heatmap between `ΔW` matrices** under three editing methods,
reporting in prose that without constraints "there is a **significant overlap in the update
directions**." Also reports a cross-delta activation score `‖(Σ_i ΔW_i − ΔW_j)·k_j‖₂` at 1,500 edits.

### 3. On the Superimposed Noise Accumulation Problem (DeltaEdit) — arXiv:2505.07899 · **REPORTS**
**Problem.** Sequential editing success rates collapse after long-term editing; the model's output
drifts increasingly far from the intended target.
**Motivation.** Diagnose *why* — the authors name the mechanism "superimposed noise accumulation."
**Why it matters here.** Its central metric is a **pure cross-term**:
`noise_e = ‖Σ_{i≤T}Δ_i k_e‖² − ‖Δ_e k_e‖²`, which expands to
`Σ_{(i,j)≠(e,e)} k_eᵀβ_i·(α_iᵀα_j)·β_jᵀk_e`. The `α_iᵀα_j` factor **is** pairwise delta overlap.
Plotted against edit count across a **3,000-edit** chain.

### 4. BetaEdit: Null-Space Constrained Sequential Model Editing — arXiv:2605.09285 · **ACCUMULATED**
**Problem.** Null-space editors rely on an *approximate* null space, which leaks; and they degrade
badly under sequential editing. Prior work showed history-aware strategies help empirically but
nobody knew why.
**Motivation.** Explain the leakage and the history-awareness benefit theoretically.
**Why it matters here.** Runs the longest chains in the lane — **2,000 and 10,000** edits — and plots
**cumulative weight perturbation** `‖Σ_t Δ_t‖_F` with **stars marking onset of complete corruption**,
plus a knowledge-leakage residual. Its history-aware update uses a Gram matrix `Σ_{s<t} k_s k_sᵀ` to
project new updates orthogonal to past edit directions. ⚠️ The *pairwise* `⟨Δ_t,Δ_s⟩` appears only in
a proof sketch — the plotted quantity is the accumulated norm.

### 5. AlphaEdit — arXiv:2410.02355 · **INTERNAL**
**Problem.** Locate-then-edit perturbations inevitably disrupt previously preserved knowledge,
especially in sequential editing.
**Motivation.** Make the perturbation provably harmless to preserved knowledge by projecting it onto
the null space of that knowledge's representation.
**Why it matters here.** The canonical "uses a projection, never reports the overlap" case. It has
the projector `P` onto `null(K₀K₀ᵀ)` and a past-edit term `‖Δ̃PK_p‖²`, but its *reported* diagnostics
are representation-space (marginal-distribution overlap, Hausdorff distance) — never delta geometry.

### 6. Model Editing at Scale leads to Gradual and Catastrophic Forgetting — arXiv:2401.07453 · **ACCUMULATED**
**Problem.** Editing methods are evaluated on one or a few edits, using reliability/specificity/
generalization — which says nothing about practical utility.
**Motivation.** The authors' explicit argument: "for model editing to have practical utility, we
must be able to make **multiple** edits to the same model."
**Why it matters here.** The paper that put scale on the agenda. Plots `‖W_T − W_0‖` vs edit count:
it rises gradually to ~1,400 edits, then **spikes**, coinciding with catastrophic forgetting.

### 7. PRUNE: Perturbation-Restrained Sequential Model Editing — arXiv:2405.16821 · **ACCUMULATED**
**Problem.** General abilities degrade as edits accumulate — a direct obstacle to continual learning.
**Motivation.** Identify the *numerical* quantity responsible. Their answer: the **condition number**
of the edited matrix, a measure of numerical sensitivity.
**Why it matters here.** Reports `κ(W+ΣΔ)` rising rapidly with edit count — an accumulated-matrix
property along a chain.

### 8. MOSE: Multiplicative Orthogonal Sequential Editing — arXiv:2601.07873 · **ACCUMULATED**
**Problem.** The dominant paradigm *appends* an update matrix to the original, damaging condition
number and norm. Subsequent fixes "remain within the additive framework."
**Motivation.** Escape additivity entirely by using an orthogonal *transformation* instead.
**Why it matters here.** A **non-additive delta object** (see index §II.L16b) applied to a chain, plus
reported Frobenius-norm and condition-number trajectories over 4,000 edits.

### 9. SPHERE: Energy-Regularized Sequential Model Editing on Hyperspheres — arXiv:2510.01172 · near-miss
**Problem.** Sequential editing destabilizes representations and induces catastrophic forgetting.
**Motivation.** Hypothesis that **hyperspherical uniformity** — uniform distribution of neuron
weights on a hypersphere — keeps a model stable while still absorbing updates.
**Why it matters here.** Longest chain found anywhere: **15,000 edits**. ⚠️ Its pairwise object is
**neurons within one matrix**, not two deltas — a near-miss, recorded so it is not miscounted.

### 10. Orthogonal Subspace Projection for Continual Machine Unlearning — arXiv:2604.12526 · **REPORTS**
**Problem.** Deletion requests arrive *sequentially*; naively stacking LoRA modules causes parameter
collision and strong interference.
**Motivation.** Remove data influence repeatedly without erasing what should be retained.
**Why it matters here.** Reports the **dimension of the remaining free orthogonal subspace** after
`k` accumulated deltas — a span-growth curve across a 30-task chain. It "depletes linearly" for ~15
tasks, then "saturates near 23 dimensions." (Vision models, not LLMs.)

### 11. O³: On Large Language Model Continual Unlearning — arXiv:2407.10223 · **INTERNAL**
**Problem.** Unlearning requests emerge continuously; accumulated utility loss eventually becomes
unacceptable.
**Motivation.** Handle a *stream* of unlearning requests without destroying the model.
**Why it matters here.** Second "internal-only" case: an orthogonal regularization loss between LoRA
column spaces of successive requests, whose value is never reported — the ablation shows only task
accuracy.

### 12. Revisiting Parameter-Based Knowledge Editing — arXiv:2606.00570 · near-miss
**Problem.** Editing methods overlook fundamental theoretical limits and are rarely evaluated
realistically.
**Motivation.** A "dimensional Collapse Hypothesis" explaining how localized edits propagate along
**fragile directions** in representation space, causing global interference and reasoning collapse.
**Why it matters here.** Reports **minimum principal angle** `θ_min` between top-k subspaces —
⚠️ of *hidden states* before vs. after each edit, not between weight deltas.

---

## LANE 2 — Continual / sequential model merging and task arithmetic

**Critical scope distinction.** Most papers here run a sequential chain of **merges** over deltas
that were each fine-tuned **in parallel from the same base**. The merged model evolves; the
fine-tuning does not chain. Only **MagMax, Weight Weaving, and Geometry Conflict** run a genuine
`Δ₁ → Δ₂ → …` fine-tuning chain.

### 13. Geometry Conflict — arXiv:2605.09608 · **REPORTS** ★ strongest in lane
**Problem.** It is unclear *when* sequential updates enable capability transfer and when they cause
catastrophic forgetting. Existing mitigations "offer limited criteria for determining when
incorporating new updates is beneficial or harmful."
**Motivation.** Find a predictive geometric criterion, computable before you pay for the update.
**Why it matters here.** Runs a real sequential post-training chain (Qwen3 0.6B–14B), defines a
normalized **Bures–Wasserstein** "geometry conflict" `γ_ij = d_B²(B_i,B_j)/(tr B_i + tr B_j + ε)`
between projected `ΔᵀΔ + λI` covariances (Eq. 4), and — decisively — computes the **state-relative**
variant that compares each incoming delta against the *accumulated training state*. It does not
define SAR; it compares against Marczak et al.'s SAR and finds them non-redundant (ρₛ = 0.27).
~~Reports ρ vs retention loss of 0.60/0.70/0.75/0.79 across scales as the headline result.~~
**⚠️ CORRECTED 2026-08-22 (lead, full-text check): that sequence appears nowhere in the paper.**
Verified numbers: global state-active gap |ρₛ| = **0.59** with retention loss, vs update norm 0.48
and isolated active-pair conflict 0.30 (Fig. 2a); state/global signals **0.68/0.70** for Seq. SFT vs
0.40/0.42 for EWC (Fig. 2b); the global gap itself rises 0.16 → 0.86 from 0.6B to 14B (Fig. 1b).

### 14. Weight Weaving — arXiv:2510.13921 · **REPORTS**
**Problem.** Merging depends critically on scaling hyper-parameters λ; principled data-free ways to
set them are scarce, so researchers tune λ "using privileged data from the evaluation set."
**Motivation.** Set λ without touching evaluation data.
**Why it matters here.** Its Appendix A3 plots the **pairwise cosine matrix between task vectors of
a 10-task sequential chain against a matched independent-FT control**, and states the result:
sequential fine-tuning yields task vectors "**not almost orthogonal**, contrasting the
near-orthogonality" of parallel FT. ⚠️ Task vectors are **cumulative** (`θ_t−θ_pre`), so consecutive
ones share their whole earlier path — the high cosine is partly a **nesting artifact**, uncontrolled,
and the paper says outright the implications "remain an open question."

### 15. MagMax — arXiv:2407.06322 · **REPORTS**
**Problem.** Continual learning normally fights forgetting *during* task training.
**Motivation.** Invert that: allow sequential fine-tuning to proceed freely, then integrate via
maximum-magnitude weight selection at merge time.
**Why it matters here.** Tests a **preregistered hypothesis (ℋ2)** that sequential fine-tuning
*reduces* sign conflicts, counting conflicts among top-20% magnitude entries, sequential vs
independent, at n up to **50**. Same phenomenon as Weight Weaving with opposite valence (fewer
conflicts = easier merging) — two independent groups measuring consecutive-delta alignment and
disagreeing only about whether it is good news.

### 16. MADE-IT: Adaptive Continual Model Merging — arXiv:2604.22464 · **REPORTS**
**Problem.** A "saturation-redundancy dilemma": backbone-centric merging saturates fixed capacity,
while MoE variants expand indiscriminately and need a data-driven router.
**Motivation.** Grow capacity only when the incoming task genuinely needs it.
**Why it matters here.** Uses **projection-based subspace affinity** `𝒜_𝒮 = (1/r)Σcos²φ_i` (mean
squared cosine of principal angles) to gate expert creation — and reports the distributions. Contains
a **methodologically important argument**: raw cosine "clusters tightly around zero due to inherent
orthogonality of high-dimensional parameters," while the subspace measure "exhibits a remarkably
smoother distribution with a broader dynamic range." *A dynamic-range case for preferring subspace
overlap to vector cosine.*

### 17. OPCM — arXiv:2501.09522 · **INTERNAL** ⚠️ commonly misread
**Problem.** Merging methods assume all models are available simultaneously; they suit neither
sequential arrival nor tight memory, and suffer task interference.
**Motivation.** Constant-memory sequential merging without retraining.
**Why it matters here.** **This paper is not a falsifier of the claim, contrary to a natural
reading.** Its reported cosine matrices are among *independent* task vectors ("most off-diagonal
elements show very low cosine similarity, 0.01–0.05"). Its actual consecutive-delta relation is
**proved identically zero by construction** (Thm 5.1) and never measured — a projection it performs,
not an overlap it observes. Its `λ(t)=√t` is an adaptive scaling factor enforcing a *bounded*
distance, not an observed diffusion exponent.

### 18. Localize-and-Stitch — arXiv:2408.13656 · **REPORTS** (on parallel tasks)
**Problem.** Global merging arithmetic across all parameters causes task interference.
**Motivation.** Merge *locally* — find the tiny regions that matter and stitch only those.
**Why it matters here.** Reports **Jaccard overlap of task-delta support masks** (majority of pairs
below 5%) alongside cosine of masked task vectors (almost 1) — support-level rather than
subspace-level overlap.

### 19. NUFILT: Null-Space Filtering for Data-Free Continual Merging — arXiv:2509.21413 · wrong object
**Problem.** How to get both stability (no interference with earlier tasks) and plasticity (faithful
adaptation) without access to task data.
**Why it matters here.** Its subspace affinity is between **data representation subspace and
task-vector subspace** — not delta-vs-delta.

### 20. SAFE-Merge — arXiv:2608.01184 · wrong object
**Problem.** Existing continual-merging methods suppress interference among *downstream* tasks but
overlook erosion of the **pretrained general knowledge** itself.
**Why it matters here.** Its "general-subspace overlap" is against the **pretrained weight matrix's**
singular subspace, not another delta.

### 21. Merge before Forget — arXiv:2512.23017 · siblings
**Problem.** LoRA continual-learning methods retain and freeze old adapters, growing memory without
bound, and still suffer task interference.
**Why it matters here.** Reports cosine of LoRA `A` and `B` across 15 tasks — but **15 independent**
LoRAs, not the chain.

### 22. MergeSlide — arXiv:2511.13099 · **INTERNAL**
**Problem.** Lifelong learning on gigabyte-scale Whole Slide Images, where data transfer alone is
prohibitive.
**Why it matters here.** Describes novelty-after-projection qualitatively; never plots or tabulates it.

### 23. Demystifying Mergeability — arXiv:2601.22285 · **SIBLINGS**
**Problem.** The factors driving merging success are poorly understood; recent work treats
mergeability as an intrinsic model property.
**Motivation.** Show it depends on **both the merging method and the partner tasks**, via
L1-regularized linear optimization over interpretable pairwise metrics.
**Why it matters here.** Reports inter-delta quantities, but for simultaneous merging — no chain.

### 24. No Task Left Behind (defines SAR) — arXiv:2502.04959 · **SIBLINGS**
**Problem.** A significant performance gap persists between merged and single-task models.
**Motivation.** Find which properties of task matrices enable effective merging. Answer: **alignment
between singular components of task-specific and merged matrices** correlates strongly with gain.
**Why it matters here.** Source of the **Subspace Alignment Ratio**, which Geometry Conflict later
adapts to a sequential chain. ⚠️ SAR projects onto the **merged** matrix's subspace, not another
task's — an error corrected in the index by audit C1.

### 25. TIES-Merging — arXiv:2306.01708 · **SIBLINGS**
**Problem.** Fine-tuned models proliferate, each doing one task and none benefiting from the others;
merging suffers **interference** between parameter changes.
**Motivation.** Resolve interference explicitly — trim, elect sign, disjoint-merge.
**Why it matters here.** Where the sign-conflict instrument MagMax reuses originates.

### 26. Editing Models with Task Arithmetic — arXiv:2212.04089 · **SIBLINGS**
**Problem.** Steering pre-trained model behavior (improve a task, mitigate a bias) normally means
retraining.
**Motivation.** Introduces the **task vector** — a direction in weight space obtained by subtracting
pre-trained from fine-tuned weights, composable by arithmetic.
**Why it matters here.** The foundational definition `Δ = θ_ft − θ_pre` that the entire lane, and
much of this index, is built on.

---

## LANE 3 — Training-trajectory and optimization-dynamics geometry

A single run's step sequence **is** a sequence of consecutive deltas, so this lane is squarely in
scope — and it is where the claim fails hardest.

### 27. GAC: Gradient Alignment Control — arXiv:2603.01501 · **REPORTS** ★ most direct
**Problem.** Asynchronous execution is essential for scaling RL to LLM workloads, but naively
applying asynchrony to policy-gradient updates induces severe training instability.
**Motivation.** Diagnose *why* asynchrony destabilizes, then control it.
**Why it matters here.** The most literal possible form of the disputed object, as a **headline
diagnostic**: `cos(g_t, g_{t−1})`. Async training "exhibits persistently high cosine similarity
between **consecutive** policy gradients, in contrast to the near-orthogonal updates observed under
synchronized training."

### 28. Reawakening knowledge — arXiv:2403.09613 · **REPORTS** ★ most relevant to our program
**Problem/finding.** Training dynamics in a structured non-IID setting where documents are presented
**cyclically**. Networks normally suffer catastrophic interference — but sequentially fine-tuned LLMs
show **anticipatory recovery**, recovering from forgetting on documents *before* encountering them
again.
**Motivation.** Characterize this surprising phenomenon.
**Why it matters here.** Runs a cyclic chain of sequential fine-tunes (Pythia-1B, T=100 documents ×
5 epochs in §3.1; 50–200 elsewhere) and publishes the **pairwise cosine matrix of weight residuals**
(Fig. 8c, epochs 2–4). Crucially it **names and solves the exact trap our program would hit**: raw
checkpoint cosines "are all very close to 1 … due to the proximity of model weights along the same
optimization trajectory," so it high-pass filters. ⚠️ Precision fix 2026-08-22 (full-text check): the
residual is a **sliding-window** mean, `w_res(t) = w(t) − (1/T)Σ_{n=t−T/2}^{t+T/2} w(n)`, centered
at the current document — not a global trajectory mean. That is a local-detrending control, and it
is a different object from our unrelated-FT or traffic null.

### 29. Gradient Descent Happens in a Tiny Subspace — arXiv:1812.04754 · **REPORTS** ★ canonical
**Problem/finding.** The gradient converges to a very small subspace early in training, spanned by
a few top Hessian eigenvectors (as many as there are classes), and is **mostly preserved over long
periods**.
**Why it matters here.** Source of the canonical **two-time subspace overlap**
`overlap(V_top(t₁),V_top(t₂)) = (1/k)Σ‖P^{(t₁)}v_i^{(t₂)}‖²` — with an explicit **random-vector null**
(`d^{−1/2}`). This statistic has been standard since 2018.

### 30. Identifying Policy Gradient Subspaces — arXiv:2401.06604 · **REPORTS**
**Problem.** Policy-gradient training efficiency could improve by exploiting structure, but it was
unknown whether the supervised-learning low-rank-subspace finding transfers to RL, where the data
distribution is non-stationary.
**Why it matters here.** Reuses the Gur-Ari overlap **swept over t₂** across 3M steps: overlap
"reduces the further apart the two timesteps," yet "remains significantly above zero."

### 31. From Low Rank Gradient Subspace Stabilization to Low-Rank Weights — arXiv:2407.11239 · **REPORTS**
**Problem.** LLM weight matrices are often near low-rank; prior work chases new decompositions.
**Motivation.** Explain the *non-uniform* low-rank structure via gradient-subspace stabilization.
**Why it matters here.** Plots **gradient-subspace similarity between pretraining checkpoints**
(LLaMA-130M, 25,000 steps), plus a Davis–Kahan step-to-step eigenspace rotation bound
`‖U_{t+1}−U_t‖ ≤ ‖ΔH_t‖/γ`.

### 32. Anti-Correlated Noise in Epoch-Based SGD — arXiv:2306.05300 · **REPORTS**
**Problem.** SGD gradient noise is "often assumed to be uncorrelated over time, despite the common
practice of epoch-based training where data is sampled **without replacement**."
**Motivation.** Challenge that assumption directly.
**Why it matters here.** Computes and plots the **exact lag-k autocorrelation of the update noise**
over 20,000 steps, projected onto 5,000 Hessian eigenvectors, finding it **anti-correlated in time**
with magnitude `1/(M−1)`.

### 33. Predictable Gradient Manifolds — arXiv:2601.04270 · **REPORTS**
**Problem.** Worst-case gradient bounds do not capture the structure real training exhibits.
**Motivation.** Formalize the observation that gradients are "temporally predictable."
**Why it matters here.** Takes the SVD of the **gradient-increment matrix**
`H = [g_1−g_0, …, g_T−g_{T−1}]` and defines a "predictable rank" capturing most temporal drift energy.

### 34. The Limiting Dynamics of SGD — arXiv:2107.09133 · **ACCUMULATED (analytic)**
**Problem/finding.** Long after performance converges, networks keep moving through parameter space
by **anomalous diffusion**, distance growing as a power law with a nontrivial exponent.
**Why it matters here.** Writes the decomposition out explicitly:
`E‖Δ_t‖² = ΣE‖δ_i‖² + Σ_{i≠j}E⟨δ_i,δ_j⟩` — the cross-term **is** consecutive-delta overlap in
aggregate, with `E⟨δ_i,δ_j⟩ = η²tr(Cov(v_i,v_j))`.

### 35. Anomalous diffusion dynamics of learning — arXiv:2009.10588 · **ACCUMULATED**
**Problem.** How does SGD find wide minima without getting trapped in poor local ones?
**Motivation.** Explain it through the interaction of SGD with loss-landscape geometry — and show the
motion is *not* normal Brownian diffusion.
**Why it matters here.** Reports the MSD exponent `Δr²(τ) ∝ τ^α`: initially **superdiffusive**
(α>1 ⇔ positive step persistence), later subdiffusive.

### 36. Establishing a Scale for KL Divergence — arXiv:2505.15353 · **ACCUMULATED / reported null**
**Problem.** No consistent scale exists for comparing LMs as distributions across heterogeneous
settings.
**Motivation.** Extend log-likelihood-vector comparison to **training checkpoints** and layers.
**Why it matters here.** On Pythia trajectories (5 sizes × 7 seeds), weights diffuse Brownian-like
(`c_w≈1`) while function-space diffusion is suppressed (`c_q≈0.5`) — a **reported null** on long-lag
weight-space step correlation.

### 37. Comparing Dynamics: DNNs versus Glassy Systems — arXiv:1803.06969 · **ACCUMULATED**
**Problem.** How complex is the loss landscape, and do DNNs resemble glassy physical systems?
**Why it matters here.** Uses the **two-time MSD** `Δ(t_w, t_w+t)` of the weights — the aging
statistic from statistical physics, applied to training.

### 38. On the Periodic Behavior of NN Training with BN and Weight Decay — arXiv:2106.15739 · **REPORTS**
**Problem/finding.** Batch norm + weight decay together produce **periodic** destabilizations that
do not diverge but restart training.
**Why it matters here.** Plots **cosine distance between weights at adjacent SGD steps** against a
theoretical bound. (`w_t` vs `w_{t+1}`, not `δ` vs `δ`.)

### 39. Does SGD really happen in tiny subspaces? — arXiv:2405.16002 · **REPORTS** ★ has an intervention
**Problem.** Given that gradients align with the dominant Hessian eigenspace, can we just *train*
inside it and save compute?
**Why it matters here.** Reports per-step `χ_k(θ_{t+1}−θ_t)` — the fraction of the actual update in
the dominant subspace — and adds a **causal intervention** (Dom-SGD). Result **kills the naive
reading of Gur-Ari**: "the aligned component of each update does **not** contribute to the loss
decrement."

### 40. Rotational Equilibrium — arXiv:2305.17212 · **REPORTS**
**Problem/finding.** Weight decay drives the expected magnitude and **angular update** of each
neuron's weight vector to a steady state.
**Why it matters here.** Reports the expected per-step angular update — a per-step rotation statistic
and a proxy for effective learning rate.

### 41. PCA of high-dimensional random walks — arXiv:1806.08805 · **THE NULL**
**Problem.** Trajectory PCA is a standard visualization — but is the structure it shows real?
**Motivation.** Compare against a high-dimensional random walk, analytically.
**Why it matters here.** The canonical **null** for any trajectory-geometry claim: random walks
reproduce many qualitative PCA properties of training trajectories. Anyone reading structure off a
trajectory PCA must clear this first.

### 42. Catastrophic Forgetting is Low-Rank — arXiv:2606.18024 · **REPORTS** (function space)
**Problem.** Forgetting is studied via parameter drift, replay, or distillation, but none identifies
**which output-space directions are vulnerable**.
**Motivation.** A function-space account in the NTK regime, giving a closed-form predictor of the
forgetting vector *before any new-task gradient step*.
**Why it matters here.** Reports **principal angles between vulnerable subspaces at successive task
boundaries**: mean plateaus at **25.9°** after 4 transitions (individuals rotate up to 83°); 34.0° on
Split-CIFAR-10. ⚠️ NTK subspace, not a weight delta.

### 43. GaLore — arXiv:2403.03507 · **INTERNAL / not measured**
**Problem.** LLM training memory is dominated by weights and optimizer states; LoRA-style methods
underperform full-rank training by restricting the search space.
**Motivation.** Project *gradients* to low rank instead of constraining weights.
**Why it matters here.** Recorded as a negative: subspace **switching frequency is a hyperparameter**
(T=200). No measured overlap between consecutive gradient subspaces is reported anywhere.

### 44. TRGP: Trust Region Gradient Projection — arXiv:2202.02931 · **INTERNAL**
**Problem.** Constraining the new task's optimization space to protect old tasks hurts the new task,
especially when it is strongly *correlated* with old ones.
**Why it matters here.** Computes `‖Proj_{S_j}(∇L_t)‖` across the chain — but against an old task's
**input/representation** subspace, as a thresholded internal selector.

### 45. Gradient Projection Memory (GPM) — arXiv:2103.09762 · **INTERNAL**
**Problem.** Continual learning normally needs network growth, importance weighting, or replay.
**Motivation.** Take gradient steps **orthogonal** to subspaces important for past tasks.
**Why it matters here.** Overlap is **enforced to zero by construction**, never measured as an
observable.

### 46. Weight-Space Geometry of Offline Reasoning Training — arXiv:2606.23740 · **SIBLINGS**
**Problem.** Offline RL losses (RFT, RIFT, DFT, Offline GRPO, DPO) are compared only on downstream
accuracy — are they mechanistically distinct or do they converge to the same update?
**Why it matters here.** Does *exactly* the right measurements — cosine, **principal angles**, LMC,
CKA — but on **six parallel deltas from one Qwen3-4B base**, not a chain. Class F, not G.

---

## LANE 4 — Multi-stage adaptation and model lineage

### 47. Two-Stage Continual + Supervised FT for Tibetan — arXiv:2512.03976 · **REPORTS** ★ true consecutive
**Problem.** Adapting LLMs to low-resource languages is blocked by data scarcity and cross-lingual
drift.
**Motivation.** Two-stage adaptation of Qwen2.5-3B: Continual Pretraining for linguistic grounding,
then SFT for task specialization — keeping all three checkpoints.
**Why it matters here.** One of the very few papers to compute the **true consecutive increment**
`Δ_CPT→SFT` alongside `Δ_Base→CPT` and `Δ_Base→SFT`, concluding "SFT consolidates CPT adaptations
rather than introducing orthogonal shifts." ⚠️ **Overreaches its own statistic:** the `r≈1.0` is a
correlation across 435 per-layer L2 **magnitudes**, not a cosine between delta vectors. Two deltas
can share an identical per-layer magnitude profile and still be orthogonal.

### 48. ReLoRA — arXiv:2307.05695 · **REPORTS (of the sum)** ★ closest to the open gap
**Problem.** Why must we train overparameterized models at all, when costs grow exponentially?
**Motivation.** Reach a **high-rank** update by composing many low-rank ones with periodic restarts.
**Why it matters here.** Explicitly reasons about `rank(A+B) ≤ rank(A)+rank(B)` and reports the
**singular-value spectrum of the sum of consecutive increments** across up to 12 restarts: "ReLoRA
has a much smaller number of near-zero singular values than LoRA." The closest anyone comes to the
still-open gap.

### 49. O-LoRA: Orthogonal Subspace Learning — arXiv:2310.14152 · **INTERNAL**
**Problem.** LLM performance degrades when tasks arrive sequentially (catastrophic forgetting).
**Motivation.** Learn each new task in a subspace orthogonal to previous tasks'.
**Why it matters here.** Computes **exactly the right object** — `O_{i,t} = A_iᵀA_t` over a 15-task
chain — but only as a **loss to minimize**. The unconstrained (λ=0) value is never printed.

### 50. InfLoRA — arXiv:2404.00228 · **INTERNAL**
**Problem.** The stability–plasticity trade-off in PEFT continual learning.
**Motivation.** Design the new delta's subspace to be orthogonal to old-task gradients, eliminating
interference by construction.
**Why it matters here.** Same as O-LoRA: enforced, never measured on an unconstrained chain (n up to 20).

### 51. Unsupervised Model Tree Heritage Recovery (MoTHer) — arXiv:2405.18432 · **REPORTS**
**Problem.** Over a million public models exist; fine-tuning may violate license terms of the
original model or its data, and the heritage structure is unrecorded.
**Motivation.** Recover the **Model Tree** — who was fine-tuned from whom — from weights alone.
**Why it matters here.** An **inverse/decoding** instrument (index §II.L16a) over a lineage: full-FT
lineage distance `ℓ_FT(u,v)=(1/L)Σℓ₂(u_l,v_l)` correlates with true tree distance at **ρ=0.99**, plus
a LoRA rank distance bounded by `r₁+r₂`.

### 52. Neural Lineage — arXiv:2406.11129 · **REPORTS**
**Problem.** "Given a well-behaved neural network, is it possible to identify its parent?"
**Motivation.** Introduce neural lineage detection as a task.
**Why it matters here.** The authors **ran the chain**: 7 ResNet18 roots fine-tuned down 3
generations (300 networks), then detected lineage between all descendant–ancestor pairs using ℓ₁
weight distance, CKA, and a **linearized fine-tuning-step approximation**.

### 53. We Should Chart an Atlas of All the World's Models — arXiv:2503.10633 · **REPORTS**
**Problem.** Millions of public models are undocumented and "effectively lost."
**Motivation.** A **Model Atlas**: a graph of models, attributes, and the weight transformations
connecting them, for forensics and discovery.
**Why it matters here.** Reports an explicit **chain-vs-siblings dissociation**: in **snake** patterns
(sequential chains) "temporal proximity strongly correlates with weight proximity, due to the
sequential evolution. However, this is **not** the case in **fan** patterns."

### 54. Chain of LoRA (COLA) — arXiv:2401.04151 · **NO**
**Problem.** LoRA falls short of full fine-tuning in generalization error on some tasks.
**Motivation.** Iteratively merge and restart LoRA modules — residual learning — to close the gap.
**Why it matters here.** Runs chain lengths 1/2/3 but reports **test accuracy only**; `rank(A+B)`
appears solely as Frank–Wolfe theory.

### 55. Don't Stop Pretraining (DAPT→TAPT) — arXiv:2004.10964 · **NO** ⚠️ misreading hazard
**Problem.** Given broad-coverage pretrained models, is it still worth tailoring to a target domain?
**Motivation.** Systematic study across 4 domains and 8 tasks.
**Why it matters here.** The canonical multi-stage pipeline (RoBERTa → DAPT → TAPT → task FT), but
**no weight-delta quantity at all**. ⚠️ Its "overlap" figures are **vocabulary overlap between
domains** — a live misreading hazard for anyone grepping for "overlap."

### 56. Mitigating the Alignment Tax of RLHF — arXiv:2309.06256 · **NO** ⚠️ misreading hazard
**Problem.** RLHF causes forgetting of pretrained abilities — the "alignment tax."
**Motivation.** Find mitigations that do not trade off against RLHF performance; model averaging
interpolates between pre- and post-RLHF weights.
**Why it matters here.** ⚠️ Its "overlap" is **feature-space** overlap in a theory model, and its
"cosine" is the **learning-rate schedule**.

### 57. Where to start? Intermediate models — arXiv:2211.00107 · **NO**
**Problem.** Fine-tuned models sometimes make better *base* models than the vanilla pretrained one —
but which, and when?
**Motivation.** Systematic analysis of "intertraining" (base → source FT → target FT) across many
English classification tasks.
**Why it matters here.** n=2 chains at scale, but the alignment studied is **between datasets**, not
in weight space.

### 58. Knowledge is a Region in Weight Space — arXiv:2302.04863 · **SIBLINGS**
**Problem.** Research studies single models in isolation; little is known about relationships
*between* models.
**Motivation.** Show that well-performing fine-tuned models occupy well-defined **regions** in weight
space.
**Why it matters here.** Reports cosine between task vectors — all from a single RoBERTa base.

### 59. ParamΔ — arXiv:2504.21023 · unread, no claim made
**Problem.** Post-training demands high-quality data and repeated compute after every base-model
update.
**Motivation.** Transfer post-training knowledge to a newly updated base by direct weight mixing at
zero cost.
**Status.** ID resolves and title matches, but both HTML renderings failed. **No claim is made about
what it measures.**

### 60. Understanding the Effects of Domain Finetuning on LLMs — arXiv:2510.09359 · **SIBLINGS**
**Problem.** How domain fine-tuning reshapes parametric space is not understood; prior work covers
only general-purpose models, leaving domain-specialised LLMs under-explored.
**Why it matters here.** By its own framing Meta-Llama-3 "serves as the pretrained model for the
first two," so the instruct and medical models are **siblings**, not a chain.

### 61. ReCoLoRA — arXiv:2607.07719 · **ACCUMULATED**
**Problem.** Across a task sequence, LoRA-style methods "keep stacking low-rank updates on the same
frozen weight, so each new task tends to overwrite the previous ones."
**Motivation.** Spectrum-aware recursive consolidation with elbow-criterion effective ranks.
**Why it matters here.** One of the three papers the retracted claim cited. It reports **elbow rank
of the accumulated delta** and does not itself report inter-delta overlap — but the index wrongly
generalized that to "the gap to fill." Corrected.

### 62. LoRA vs Full Fine-tuning: An Illusion of Equivalence — arXiv:2410.21228 · **ACCUMULATED**
**Problem.** LoRA matches full FT on downstream accuracy — "but are their learned solutions really
equivalent?"
**Motivation.** Compare through the **spectral properties** of the resulting weight matrices.
**Why it matters here.** Source of the **intruder dimension** concept and the second paper the
retracted claim cited (6-task RoBERTa, cumulative intruder dimensions).

---

## What survives

Across all four lanes, **the sharpened claim was NOT falsified**:

> **Nobody reports principal angles or subspace overlap between TRUE consecutive increments
> `Δ_t = θ_t − θ_{t−1}` in an UNCONSTRAINED chain, against a matched random-subspace null.**

Three lanes converged on this independently. Each qualifier excludes a different near-miss:
**"true consecutive"** excludes Weight Weaving and MagMax (cumulative, nesting artifact);
**"unconstrained"** excludes O-LoRA and InfLoRA (compute it, only minimize it);
**"with a null"** excludes arXiv:2512.03976 (magnitudes, not directions).
**ReLoRA (#48) comes closest**, reporting the singular spectrum of the *sum* of consecutive increments.

## Reported failures

- **"Neural Phylogeny"** (Yu & Wang, ICLR 2025) is squarely in-lane and cited by Model Atlas, but an
  arXiv title search returns **0 entries** — verified independently by the lead. It appears to exist
  only on OpenReview/ICLR proceedings. **No arXiv ID is asserted for it.**
- **arXiv:2504.21023** (ParamΔ) resolves with a matching title, but both HTML renderings failed. No
  claim is made about its contents.
- **HSE** ("Hippocampal-like Sequential Editing", NeurIPS 2025) exists on OpenReview; no arXiv ID
  could be confirmed, so none is asserted.
