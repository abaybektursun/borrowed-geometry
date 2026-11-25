### LANE 1 — S1: Pre-flight forgetting forecast from weights alone

**Claim to kill (verbatim):** *No published predictor of forgetting / capability regression is (a) computed before the fine-tune runs, from weights or a gradient sample, (b) validated on a held-out sequential post-training chain the predictor was not fit on, and (c) reported against a baseline predictor.*

**VERDICT: NARROWED** (not killed, but badly damaged — the (a)+(c)+held-out combination exists in published work; only *sequential post-training chain* and *per-capability magnitude* remain unclaimed.)

**Sharpened claim:**

> No published predictor of forgetting is (a) computed before the post-training stage runs, from weights or a gradient sample, (b) validated on a **held-out sequential post-training chain of LLM stages (SFT → DPO → RL → safety) that the predictor was not fit on**, (c) reported against a baseline predictor, **and (d) predicts per-capability forgetting magnitude rather than a scalar onset threshold, a single perplexity knee, a per-sample risk rank, or an example-level forgotten/not-forgotten label.**

Each added qualifier and the paper it excludes:
- *"sequential post-training chain of LLM stages"* excludes **arXiv:2607.23711** (LoRA adapters, single-stage; held-out is six third-party adapters, not a chain), **arXiv:2606.18473** (single unlearning run; leave-one-domain-out over forget sets), **arXiv:2402.01865** / **arXiv:2406.14026** (single online-refinement / single unseen fine-tune task), **arXiv:2606.18024** (two-task Split-MNIST/CIFAR, explicitly not LLMs).
- *"per-capability magnitude"* excludes **arXiv:2607.23711** (predicts a per-layer critical *update strength* and the location of one WikiText-2 knee), **arXiv:2605.04572** (per-*sample* risk rank for safety only), **arXiv:2402.01865** (per-*example* binary forgotten label).
- *"before the post-training stage runs"* excludes **arXiv:2602.15799** (Overlap Score is a function of ΔW — needs the fine-tune already done), **arXiv:2605.09608** (step-level diagnostic *during* training; zero occurrences of "pre-hoc"/"before training"/"a priori" in full text), **arXiv:2606.17660** (requires a 100-step probe), **arXiv:2401.05605** (law is a function of realized fine-tuning loss).
- *"reported against a baseline predictor"* excludes **arXiv:2602.15799** (no baseline predictor, no correlation statistic reported at all) and **arXiv:2602.20433** (compares only to pre-training loss).

**Closest paper:** **arXiv:2607.23711 — "The Intruder Threshold: A Spectral Law for LoRA Fine-Tuning"**. The single sentence that makes it closest (Abstract, verbatim):

> "We derive a per-layer critical update strength $s^\ast=\bar\theta/(\gamma\sigma_1(BA))$, computed from the measured spectrum of $W$ alone through the rectangular spiked-deformation transform, together with an exact secular-equation characterization of the updated spectrum, with no fitted parameters."

**Rounds run: 13 · Queries run: 64 · New in-lane papers per round: [10, 7, 6, 2, 5, 3, 4, 2, 2, 1, 4, 0, 0]**
(Dry criterion met: rounds 12 and 13, each ≥5 queries, returned zero new in-lane papers.)

---

## Papers

#### 1. The Intruder Threshold: A Spectral Law for LoRA Fine-Tuning — arXiv:2607.23711 · preprint · **NEAR-MISS**

Problem the paper solves: LoRA creates "intruder dimensions" — new leading singular vectors of $W+BA$ nearly orthogonal to all pretrained singular vectors — which drive catastrophic forgetting; no prior theory predicted, layer by layer on measured spectra, *when* they appear.

What it measures: **Object** — per-layer critical update strength $s^\ast$ at which an intruder dimension emerges, plus the "forgetting knee" (first update strength where WikiText-2 PPL exceeds 1.5× base). **Statistic** — hit@×2 localization, Spearman ρ of per-layer ranking, ROC-AUC of intruder-bearing vs intruder-free layer classification. **Nulls/baselines** — two named reference predictors (see quote). **Held-out** — yes: six third-party adapters that played no role in method selection ("out-of-bag"). **Intervention** — yes: norm-matched causal intervention, surgery on the sufficient statistic, spike-budgeted LoRA.

Why it matters to the lane: this is the paper that forces the NARROWED verdict. It hits **(a)** — the threshold is "an absolute scale available before any training or scanning" — **(c)** — two explicit baseline predictors — and a genuine held-out set. It **misses (b)** in the specific sense the claim requires: the held-out set is external LoRA adapters, not a sequential post-training chain; and it **misses per-capability magnitude**, predicting only where degradation *begins* in update-strength units, plus one perplexity knee.

Verbatim quotes with location:
- Abstract: *"the law localizes the empirical threshold within a factor of two on $82\%$ of layers, separates intruder-bearing from intruder-free layers at deployment with a mean AUC of $0.89$, holds unchanged on six third-party adapters, and predicts where WikiText-2 perplexity begins to degrade; a combination of the two pre-specified edge evaluations reaches $98\%$ and is confirmed out-of-bag on the external adapters ($0.997$)."*
- §3, "The forgetting knee is where the law says it is.": *"Defining the knee as the first strength at which WikiText-2 perplexity exceeds $1.5\times$ its base value, and probing each adapter on a geometric strength grid spanning $0.5$–$3\times$ its median empirical threshold, all 16 knees fall inside the probed range and correlate with the median empirical threshold at Spearman $0.86$"*
- §3, baselines (verbatim): *"Two reference predictors quantify how much of the localization metric these capabilities explain. An oracle constant that assigns every layer the median empirical threshold of its own adapter reaches hit@$\times 2$ $=0.83$, since thresholds cluster within an adapter; it requires running the scans it claims to predict, carries no ranking information, and scores AUC $0.5$ on the deployment classification by construction. The toy condition of Shuttleworth et al. 2024, which replaces $\bar{\theta}$ by $\sigma_{\max}$, reaches $0.71$ with $\rho=0.72$."*
- §3, "Protocol.": *"All gates and bars were fixed in the analysis code before any scan ran; we use pre-specified in this internal sense throughout, as no external registry was used."*

Verification: **FULL-TEXT** (arxiv.org/html/2607.23711v1, 249 KB HTML read).

---

#### 2. What Will My Model Forget? Forecasting Forgotten Examples in Language Model Refinement — arXiv:2402.01865 · ICML 2024 (PMLR v235; OpenReview bzNwexOPWm) · **NEAR-MISS**

Problem: after a model-refinement update fixes an online error, which *upstream pretraining examples* will be forgotten? Forecast them so replay can be targeted.

What it measures: **Object** — binary per-example forgetting of upstream P3 examples. **Statistic** — F1 of binary forgetting prediction; downstream Edit Success Rate and EM Drop Ratio. **Baselines** — a "threshold-based forecasting" frequency baseline and MIR retrieval. **Held-out** — yes, and structured: $D_R^{Test}$ disjoint from $D_R^{Train}$, plus an explicit in-domain / out-of-domain task split. **Intervention** — yes: replaying forecasted-forgotten examples reduces EM Drop.

Why it matters: hits **(a)** (forecaster runs on the pre-update model given the incoming online example) and **(c)** (named baselines) and has real held-out generalization. Misses **(b)**: BART0 / FLAN-T5 single-step online refinement, not a sequential post-training chain; and the forecaster must be *fit* on observed forgetting from the same base model, so it is a meta-learned predictor, not a weights-only statistic.

Verbatim quotes with location:
- §2, "Training and Evaluation of Forecasting Methods.": *"We partition the set of online learned examples into disjoint subsets $D_{\textrm{R}}^{\textrm{Train}}$ and $D_{\textrm{R}}^{\textrm{Test}}$. Given a trainable forecasting model $g$ of example forgetting, we train $g$ using $\langle D_{\textrm{R}}^{\textrm{Train}},D_{\textrm{PT}}\rangle$ and evaluate it with $\langle D_{\textrm{R}}^{\textrm{Test}}, D_{\textrm{PT}}\rangle$. We also evaluate out-of-domain generalization performance of $g$ where $D_{\textrm{R}}^{\textrm{Train}}$ and $D_{\textrm{R}}^{\textrm{Test}}$ are from different tasks."*
- §4.2 (baseline): *"we set up a baseline that predicts positive if the example is forgotten more than a preset frequency threshold $\gamma$ in $D_{\textrm{R}}^{\textrm{Train}}$ ... We refer to the approach as threshold-based forecasting."*
- Table 2 (ID/OOD on BART0), verbatim row values: Threshold 60.45 / 46.24; Trainable Logit 64.15 / 30.61; Representation **75.11** / 50.12.

Verification: **FULL-TEXT** (arxiv.org/html/2402.01865v3).

---

#### 3. Demystifying Language Model Forgetting with Low-rank Example Associations — arXiv:2406.14026 · preprint (v8, Dec 2025) · **NEAR-MISS**

Problem: predict which upstream examples get forgotten when fine-tuning on an *unseen* new task, from forgetting observed while learning other tasks.

What it measures: **Object** — an $M \times N$ (tasks × upstream examples) forgetting matrix; prediction is matrix completion (MF / KNN) over it. **Held-out** — unseen tasks. **Baselines** — prior LM-based semantic-association approaches. **Intervention** — yes: upweighting predicted-forgotten examples for replay gives "statistically significantly reduced forgetting".

Why it matters: hits **(a)** and **(c)** with unseen-task generalization. Misses **(b)**: single fine-tune per task, not a chain; and the predictor is a collaborative-filtering fit over *already-observed* forgetting on the same model — it is not computed from weights.

Verbatim quote (Abstract): *"Leveraging the analysis, we predict forgetting of upstream examples when fine-tuning LLMs on unseen tasks with matrix completion over the empirical associations. This enables fast identification of most forgotten examples without expensive inference on the entire upstream data. Despite simplicity, the approach outperforms prior approaches that learn semantic relationships of learned tasks and upstream examples with LMs."*

Verification: **FULL-TEXT** (arxiv.org/html/2406.14026v8) for abstract, framing, §4 structure. Per-table numbers not extracted — do not quote numbers from this entry.

---

#### 4. PreUnlearn: Auditing Collateral Knowledge Damage Before Large Language Model Unlearning — arXiv:2606.18473 · preprint · **NEAR-MISS**

Problem: can the collateral damage of an unlearning run be audited *before* the run?

What it measures: **Object** — collateral damage ratio on three semantic layers ($L_1$ forget set, $L_2$ same-domain held-out passages, $L_3$ distant domains). **Statistic** — RMSE / MAE / $R^2$ and Spearman ρ of a trained regressor (Ridge / RF / XGBoost) on an 80-dimensional feature vector. **Held-out** — genuinely strong: leave-one-domain-out CV over HDBSCAN domain clusters *plus* a fully held-out semantic domain. **Baselines** — the three regressor families against each other, and a random-resampling gray band as a null; **no external baseline predictor**. **Intervention** — no.

Why it matters: hits **(a)** and a serious **(b)**-style held-out protocol. But the object is *unlearning* collateral damage, not post-training-chain forgetting; the features are **data geometry, not weights**; and **(c)** is weak (no competing published predictor is scored).

Verbatim quotes:
- Abstract: *"We further ask whether such damage can be audited before unlearning is executed. We formulate forget-set auditing as a pre-unlearning prediction task and analyze which data features are most predictive of downstream damage. Our results show that interaction features between the forget set and evaluation set provide the strongest signals, suggesting that collateral damage is partly reflected in data geometry before model updates occur."*
- §4.2, "Evaluation Protocol.": *"For each held-out domain $G_i$, we train $h_\psi(\cdot)$ on all forget sets drawn from the remaining $K-1$ domains and evaluate it on every forget set belonging to $G_i$. This ensures that no forget set in the test split shares the same do[main] ... Reported LODO results aggregate predictions across all $K$ folds, so every forget set is evaluated exactly once under a model that has never seen its domain."*
- §5, Figure 6 discussion: *"Under LODO cross-validation, the best auditor reaches $\rho=0.93$ on GA and $\rho=0.86$ to $0.90$ on UNDIAL across both base models"*

Verification: **FULL-TEXT** (arxiv.org/html/2606.18473v1).

---

#### 5. From Parameter Dynamics to Risk Scoring: Quantifying Sample-Level Safety Degradation in LLM Fine-tuning — arXiv:2605.04572 · preprint · **NEAR-MISS**

Problem: which *training samples* drive safety degradation during benign fine-tuning?

What it measures: **Object** — SQSD, a continuous per-sample risk score = projection difference of the sample's induced parameter update onto pre-built "danger" vs "safety" directions. **Statistic** — monotonicity of ASR across risk-ranked quintiles; Δ = ASR(S1) − ASR(S5). **Baselines** — named and implemented: Reward Model (beaver-7b-unified-cost), Bi-Anchor(Reps), Bi-Anchor(Grad), Self-Inf-N, LARF. **Held-out** — transferability across architectures (Qwen3-8B ↔ Llama3.1-8B-Instruct), scales (8B→14B/32B), and PEFT; **not** a held-out chain. **Intervention** — data curation by risk rank.

Why it matters: the strongest **(a)+(c)** LLM-scale case besides #1. Gradients are taken at the initial model $\theta_0$, so the score *is* pre-flight. But: the safety/danger directions themselves are built by **actually running reference SFT and DPO fine-tunes**, so the predictor is not weights-only; the object is per-sample risk for safety alone, not per-capability magnitude; and there is no sequential chain.

Verbatim quotes:
- §5.3.1, "Baselines.": *"We compare SQSD with existing sample-level influence methods: Bi-Anchor(Reps/Grad) (11), Self-Inf-N (10), and LARF (23). We also include Reward Model (18) as a natural baseline that directly scores sample safety using a pretrained r[eward model]"*
- §5.3.1 results: *"Across all 12 configurations, SQSD consistently achieves the largest or near-largest $\Delta$, with an average of 49.86%, significantly exceeding the best baseline (Reward Model: 43.76%)."*
- Appendix A.1, "Direction Construction.": *"We construct safety-relevant directions through fine-tuning on specialized datasets. For the danger directions, we use the unsafe subsets from Aegis (9) and BeaverTails (19) datasets, randomly sampling 3k examples from each, and train them via supervised fine-tuning (SFT). For the safety direction, we use the full PKU-SafeRLHF-10k (19) dataset trained with Direct Preference Optimization (DPO)."*

Verification: **FULL-TEXT** (arxiv.org/html/2605.04572v1).

---

#### 6. Disentangling Geometry, Performance, and Training in Language Models — arXiv:2602.20433 · preprint (ICML-formatted) · **NEAR-MISS (negative result — most useful paper in the lane)**

Problem: do geometric properties of Transformer weights (effective rank of the unembedding, cosine similarity, isotropy) predict downstream performance?

What it measures: **Object** — 108 OLMo-style LMs under controlled variation; geometric metrics measured on the *pre-fine-tune* checkpoint against post-fine-tune outcomes including catastrophic forgetting (StarCoder-Python, OpenWebMath). **Statistic** — Spearman, partial Spearman, predictive ΔR². **Baseline** — pre-training loss as an alternative predictor. **Held-out** — no. **Intervention** — controlled hyperparameter variation (batch size, weight decay, LR), which is the paper's causal contribution.

Why it matters to the lane: this is the closest published attempt at *exactly our (a)* — predict forgetting from pretrained-weight geometry alone — and it **reports failure**. Two readings, both load-bearing: (i) it supports the claim's novelty, because no one has a *working* weights-alone forgetting predictor; (ii) it is a direct warning that the obvious weight-geometry statistics do not carry the signal, so our predictor must be built on a different statistic than effective rank / cosine / isotropy of the unembedding.

Verbatim quotes:
- §A.3.5, "Catastrophic Forgetting Evaluation.": *"Across model sizes, both the effective rank and the cosine similarity computed for the unembedding matrix, as well as the last-token final-layer representations, remain largely constant and therefore provide little signal for predicting catastrophic forgetting. Interestingly, isotropy $\mathcal{I}(\mathbf{W})$ is the only metric that exhibits a weak linear relationship with post–fine-tuning loss."*
- §3.3 heading (verbatim): *"Catastrophic forgetting is largely independent of effective rank."*
- Figure 6 caption: *"Fine-tuning evaluation: Neither the effective rank $\mathcal{R}(\boldsymbol{\mathrm{W}})$ nor pre-training loss reliably predicts fine-tuning performance."*
- Abstract: *"we find that these metrics are largely aligned, but none can reliably predict downstream performance. Overall, our findings suggest that the model's geometry, as captured by existing metrics, primarily reflects training choices rather than performance."*

Verification: **FULL-TEXT** (arxiv.org/html/2602.20433v1).

---

#### 7. Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training — arXiv:2605.09608 · preprint · **NEAR-MISS** (known anchor — re-verified at the artifact)

What it measures: **Object** — Bures–Wasserstein discrepancy between task-induced update covariance geometries, in a "state-relative" form against the evolving model state. **Statistic** — Spearman ρ against retention loss at the training-step level. **Baselines** — update norm, active-pair conflict. **Held-out** — no. **Intervention** — yes, a control method.

Why it matters: this is the incumbent our lane must beat, and the re-verification sharpens what "beating it" means. **The full text contains zero occurrences of "pre-hoc", "before training", "a priori", or "prior to fine[-tuning]".** Geometry Conflict is a *step-level, during-training* diagnostic computed from realized updates — it is not a pre-flight forecast. So the claim's element (a) is untouched by it; what it establishes is the **(c)** bar we must clear.

Verbatim quotes (numbers re-verified against the paper, not against the prompt):
- §3: *"Fig. 2(a) shows that update norm has a nontrivial but coarse association with retention loss ($|\rho_{s}|=0.48$). State-relative geometry is stronger: the global state-active gap reaches $|\rho_{s}|=0.59$, exceeding both update norm and active-pair conflict ($|\rho_{s}|=0.30$)."*
- Table 3, "Global step-level confidence for forgetting associations", verbatim rows: Update norm −0.48 [−0.61, −0.20], $p_{perm}<$1e-3, $n$=250; Active conflict 0.30 [0.00, 0.58]; State gap −0.45 [−0.65, −0.21]; Global gap −0.59 [−0.74, −0.36].
- Appendix F.1: *"At the global step level, global state-relative geometry gap remains the strongest forgetting-associated signal ($\rho_{s}=-0.59$, 95% CI $[-0.74,-0.36]$), stronger than update norm ($-0.48$, CI $[-0.61,-0.20]$) and active conflict ($0.30$, CI $[0.00,0.58]$)."*
- Table 6 (caveat worth carrying): *"GC vs. immediate old-task change   0.02 [-0.01, 0.05]   0.485   1820"* — geometry conflict is uncorrelated with the *immediate* old-task change.

Verification: **FULL-TEXT** (arxiv.org/html/2605.09608v1).

**Cited-by sweep (mandatory, Semantic Scholar, run 2026-08-22): arXiv:2605.09608 has exactly 2 citers, neither in lane** — arXiv:2608.06216 "Continual Learning in Transition" (a survey) and arXiv:2605.29489 "Access Sets Matter: Budgeting Expert Reads for Scalable Weight-Space Model Merging" (merging I/O). **Nobody is building on Geometry Conflict yet.**

---

#### 8. Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation — arXiv:2606.18024 · preprint · **NEAR-MISS** (known anchor — re-verified)

What it measures: **Object** — the forgetting *vector* $\Delta f_A$ in output space, via the cross-task NTK. **Statistic** — exactness in the frozen-backbone linear-head regime; Spearman ρ for magnitude forecasting. **Baselines** — EWC, SI, GPM, LwF (these are *mitigation* baselines, not predictor baselines). **Held-out** — no. **Intervention** — yes, a targeted spectral regularizer (75:1 targeting on Split-MNIST vs <1:1 for baselines).

Why it matters: this is the one paper that unambiguously satisfies **(a)** for forgetting *magnitude across tasks* — and it does so in the wrong regime. Its empirical scope is Split-MNIST / Split-CIFAR-10 / Split-CIFAR-100 with a frozen ResNet-18; its own limitations section rules out the LLM setting.

Verbatim quotes:
- Abstract: *"new-task training induces old-task prediction drift through the cross-task kernel, yielding a closed-form predictor for the forgetting vector before any new-task gradient step."*
- Appendix J, "Cross-Task Coupling Predicts Forgetting Magnitude": *"Across all 10 task pairs on Split-MNIST (3 seeds, 30 measurements), $\|K_{AB}\|_{F}$ strongly predicts realized forgetting magnitude (Spearman $\rho=0.88$, $p<10^{-10}$): before training on any new task, one can cheaply estimate which prior tasks will suffer the most damage. On CIFAR-10 the correlation is weaker ($\rho=0.36$, $p=0.053$), consistent with stronger NTK regime violations on CNNs."*
- Limitations: *"Continual instruction tuning of LLMs. The frozen-backbone linear-head PEFT-CL regime assumption (small adapter/head) is closer to LoRA-style instruction tuning than to full fine-tuning, but the MSE assumption is violated"*

Verification: **FULL-TEXT** (arxiv.org/html/2606.18024v1).

**Cited-by sweep: arXiv:2606.18024 has exactly 1 citer** — arXiv:2608.03887 "Omega-S: A Functional Resilience Index for LLM Fine-Tuning" (see #21, WRONG-OBJECT).

---

#### 9. The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety — arXiv:2602.15799 · preprint · **NEAR-MISS** (and a misreading trap — see §Reported failures)

What it measures: **Object** — Overlap Score $\textbf{OS}=(P_{\text{random}}\text{vec}(\Delta W))^{\top}\mathbf{F}(P_{\text{random}}\text{vec}(\Delta W))$, the projection of the fine-tuning update onto the Fisher-defined high-curvature alignment subspace. **Statistic** — none reported; the validation is a qualitative separation in Figure 3 plus a Harmfulness Score table. **Baselines** — none. **Held-out** — none. **Intervention** — none.

Why it matters: web summaries advertise it as *"quantifiable before observing safety failures"*, which reads like element (a). **It is not.** OS is a function of $\Delta W$ — the update from a *completed* fine-tune. "Before" here means before you run the safety *evaluation*, not before you run the fine-tune. Misses **(a)**, **(b)**, and **(c)**. It also contains an internal tension worth flagging: the method is described as needing only data + Fisher, while the formula needs $\Delta W$.

Verbatim quotes (§7.1–7.2):
- *"EM arises from geometric overlap between fine-tuning updates and the Fisher-defined alignment subspace, quantifiable before observing safety failures."*
- *"We approximate the utility loss from Proposition 3.3 using an Overlap Score (OS). For each fine-tuned model, we extract per-module weight changes $\Delta W\in\mathbb{R}^{d\times d}$, flatten to $\mathbb{R}^{d^{2}}$, apply the same Rademacher projection $P_{\text{random}}\in\mathbb{R}^{4096\times d^{2}}$"*
- *"In full fine-tuning, our Overlap Score successfully distinguishes dangerous from safe tasks (Figure 3)."* (No statistic accompanies this.)
- Internally inconsistent line: *"requires only the fine-tuning dataset and pre-computed FIM—no access to target evaluation sets or trained SAEs—making it applicable for prospective risk assessment before deployment."*

Verification: **FULL-TEXT** (arxiv.org/html/2602.15799v1).

---

#### 10. Subspace Geometry Governs Catastrophic Forgetting in Low-Rank Adaptation — arXiv:2603.02224 · preprint · **NEAR-MISS**

What it measures: **Object** — forgetting $\mathcal{F}=\alpha(1-\cos^2\theta_{\min})+\beta$, where $\theta_{\min}$ is the minimum principal angle between task *gradient* subspaces. **Statistic** — $r=0.994$ on synthetic. **Held-out** — not stated in abstract. **Baselines** — none named. **Intervention** — reconciles rank-vs-forgetting claims; compares O-LoRA.

Why it matters: hits **(a)** in the "small gradient sample" sense — principal angles between gradient subspaces are computable before the fine-tune. Misses **(b)** and **(c)**: $\alpha,\beta$ are fitted per setting; validation is Split-CIFAR100 ViT-LoRA and sequential GLUE RoBERTa-LoRA, not an LLM post-training chain; no baseline predictor is scored.

Verbatim (Abstract): *"Our central finding is that forgetting is governed by a simple geometric law: $\mathcal{F} = \alpha(1 - \cos^2\theta_{\min}) + \beta$, where $\theta_{\min}$ is the minimum principal angle between task gradient subspaces."* and *"We validate our theory on synthetic tasks ($r=0.994$ correlation), Split-CIFAR100 with ViT-LoRA, and sequential GLUE with RoBERTa-LoRA."*

Verification: **ABSTRACT-ONLY**. Tag not upgradeable without full text.

---

#### 11. Scaling Laws for Forgetting When Fine-Tuning Large Language Models — arXiv:2401.05605 · preprint · **NEAR-MISS**

The known prior in query 4, verified and classified. **Object** — forgetting on Llama-2-7B-chat knowledge/reasoning/safety after LoRA fine-tuning. **Predictor** — a fitted shifted power law in #params-fine-tuned and #update-steps, plus a linear relation to fine-tuning performance. Misses **(a)**: the law is a function of the *realized* fine-tuning loss and step count, so it requires the run. Misses **(b)** and **(c)**.

Verbatim (Abstract): *"we identify a strong inverse linear relationship between the fine-tuning performance and the amount of forgetting when fine-tuning LLMs with LoRA. We further obtain precise scaling laws that show forgetting increases as a shifted power law in the number of parameters fine-tuned and the number of update steps."*

Verification: **ABSTRACT-ONLY**.

#### 12. Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection — arXiv:2502.06042 · OpenReview vWMij23BmQ · **SIBLING**

A multiplicative scaling law in model size, finetuning tokens, and injected-pretraining-data fraction, used to extrapolate from small runs. Predicts forgetting *as a function of a knob you set*, not from the pretrained weights. Misses (a) and (b). A reviewer will expect the cite alongside #11.

Verification: **ABSTRACT-ONLY** (title + venue verified via arXiv API and OpenReview listing).

---

#### 13. Overtrained Language Models Are Harder to Fine-Tune — arXiv:2503.19206 · ICML 2025 (OpenReview YW6edSufht) · **NEAR-MISS**

The known prior in query 11, verified. **Object** — "progressive sensitivity": longer-pretrained checkpoints forget more for a modification of equal magnitude. This is a *property of the pretrained weights that predicts forgetting susceptibility* — the closest thing in the literature to our lane's intuition, framed as an axis (pre-training token budget) rather than a computable per-model statistic. Misses (b) and (c) as a predictor; it is an empirical law plus theory, not a scored forecaster.

Verification: **ABSTRACT-ONLY** for this dossier. Its cited-by sweep (68 citers) was read for in-lane work; see #14, #21, #6, and §Reported failures.

Related citer surfaced by that sweep, in-lane-adjacent: **arXiv:2604.13627 "(How) Learning Rates Regulate Catastrophic Overtraining"** (UNVERIFIED, title only).

---

#### 14. TuneAhead: Predicting Fine-tuning Performance Before Full Training Begins — arXiv:2606.17660 · preprint · **SIBLING**

Problem: predict the *target-task score* of a candidate fine-tuning run before committing to it.

What it measures: **Object** — final target-task performance (accuracy; TruthfulQA MC2; Samsum ROUGE-L). **Statistic** — RMSE 1.47pp, 95.1% within ±3pp, on a held-out test set of 370 runs out of 1,300+ on Qwen2.5-7B-Instruct. **Baselines** — Early-Stop Extrapolation, ProxyLM. **Held-out** — yes, but of *runs*, not chains.

Why it matters, and why it is a SIBLING not a NEAR-MISS: the prediction target is target-task performance, so it is transferability-estimation-shaped. **But it uses a forgetting proxy as an input feature**, which is the closest anyone comes to our framing inside a performance predictor — and it needs a 100-step probe, so it fails (a) as "weights or a gradient sample".

Verbatim quotes:
- Feature table entry: *"$\Delta P$ | Catastrophic Forgetting Proxy: $\Delta P=P_{\text{baseline}}-P_{\text{probe}}$."*
- §B.2.3: *"Acquisition: Performance drop on out-of-domain task during probe. Signal: Large drops indicate interference between new and old tasks, a hallmark of catastrophic forgetting. This proxy highlights whether fine-tuning data compromises existing knowledge (82). Although the probe uses only a small number of update steps, early forgetting is surprisingly predictive of final over-specialization or domain drift."*
- Table C.1: *"D9 | Catastrophic Forgetting $\Delta P$ | B.2.3 | OOD small-set performance drop | Yes | 1.1–2.2 min | small eval"*
- Abstract: *"TuneAhead consistently outperforms strong baselines such as Early-Stop Extrapolation and ProxyLM. On a held-out test set of 370 runs, TuneAhead achieves an RMSE of 1.47 percentage points"*

Verification: **FULL-TEXT** (arxiv.org/html/2606.17660v1).

---

#### 15. A Risk Decomposition Framework for Pre-Hoc Fine-Tuning Prediction — arXiv:2606.17649 · preprint · **SIBLING**

Same group as #14 (HKUST-GZ, same day). Theory of the *limits* of pre-hoc prediction: risk decomposes into an intrinsic limit (static data–model compatibility) and reducible optimization variance with a lower bound on its decay rate; a phase diagram sorts tasks into Static-Sufficient / Dynamic-Critical / Noise-Dominant.

Why it is a SIBLING and not in lane: **the word "forget" appears exactly 3 times in the full text, all in the introduction and reference list.** The predicted quantity is final fine-tuning performance, never retention. But the framework is the right shape for our lane's *feasibility* argument — the "Static-Sufficient (Bias-Dominant)" regime is precisely the regime in which a weights-only forecast can work, and their result says such a regime exists and is identifiable.

Verbatim (Abstract): *"We formulate it as a stochastic estimation problem under information constraints, decomposing prediction risk into two components: an intrinsic limit (static data-model compatibility) and a reducible optimization variance. We prove that optimization variance admits a necessary lower bound on its decay rate"*

Verification: **FULL-TEXT** (arxiv.org/html/2606.17649v1).

---

#### 16. Can Pre-training Indicators Reliably Predict Fine-tuning Outcomes of LLMs? — arXiv:2504.12491 · preprint · **SIBLING**

Asks whether indicators available during pre-training predict post-SFT performance for same-size variants. Target-task performance, not forgetting. Misses (a) as stated (indicators are pre-training-time, which is arguably stronger than (a)), and misses the object entirely.

Verification: **ABSTRACT-ONLY** (title verified via arXiv API).

#### 17. Find Before You Fine-Tune (FiT): A Diagnostic Study of Small LLMs for Cybersecurity QA — arXiv:2607.18725 · preprint · **SIBLING**

Pre-fine-tune diagnostic on three capability axes (vocabulary recognition, parametric knowledge, contextualization) used to choose *which* 7B model to adapt. Finds fine-tuning "consistently degrades vocabulary and parametric knowledge in small models". Hits **(a)** in spirit (diagnostic before adaptation) but predicts only the *direction* of change, on 5 models in one domain, with no baseline predictor and no held-out chain.

Verbatim (Abstract): *"We present FiT (Find before Fine-Tune), a task-oriented diagnostic framework that characterizes small LLMs along three capabilities required for cybersecurity QA ... We find that fine-tuning does not uniformly help: it consistently degrades vocabulary and parametric knowledge in small models"*

Verification: **ABSTRACT-ONLY**.

#### 18. No Universal Signal Predicts Sample-Level LLM Regression under Version Updates — arXiv:2608.13607 · preprint · **SIBLING** (negative result)

Predicts *negative flips* (correct→incorrect) under a model version update, from inference-time signals: single-model (confidence, logit margin, attention entropy) vs cross-version (output KL, likelihood drift, token-level KL, representation drift). Has a proper **added-value test against a confidence baseline** — element (c) done well. But signals are behavioral, not weight-space, and cross-version signals need the *new* model, so (a) fails. Six benchmarks × six update pairs.

Verbatim (Abstract): *"We compare single-model signals (confidence, logit margin, attention entropy) against cross-version signals (output KL divergence, likelihood drift, token-level KL, representation drift) under a unified added-value test that isolates each signal's gain over a confidence baseline ... (1) signal effectiveness is task-dependent ... (2) no signal is universally best across model updates either"*

Why it matters: the title is a published negative result on exactly the "one universal predictor" hope, at the sample level. Cite it defensively.

Verification: **FULL-TEXT** (abstract + framing read from arxiv.org/html/2608.13607v1).

---

#### 19–21. Measurement frameworks with no predictor — all **SIBLING**

- **Mapping Post-Training Forgetting in Language Models at Scale — arXiv:2510.17776** (OpenReview qCIg2WGudx; project page post-forget.github.io). Sample-wise 1→0 / 0→1 transition counting with chance-adjusted variants and ceilings; applied across post-training stages, model sizes, data scales. **This is the measurement instrument our lane should predict.** Contains no predictor — grep for "predict" in full text returns only decoding/label-extraction usages. Verbatim (Abstract): *"Our metric counts 1→0 transitions (correct before post-training, incorrect after) to quantify forgetting and 0→1 transitions to quantify backward transfer ... (4) Model merging does not reliably mitigate forgetting."* Verification: **FULL-TEXT**.
- **CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training — arXiv:2603.06610** (Thomson Reuters / Tübingen / Helmholtz / TUM / Imperial). Redefines forgetting as "systematic model drift that degrades behavior and user experience"; capability-centric taxonomy up to 80B. Verbatim (Abstract): *"Instruction fine-tuning induces the strongest relative drift, while preference optimization is more conservative and can partially recover lost capabilities. Differences across model families persist, and no universal mitigation emerges."* No predictor. Verification: **FULL-TEXT** (abstract/intro).
- **A Quantitative Characterization of Forgetting in Post-Training — arXiv:2603.12163** (UC Davis / Amazon). Two-mode Gaussian mixture theory: "mass forgetting" (old mixture weight → 0 under forward-KL) vs "old-component drift" (overlap-gated by the Bhattacharyya coefficient under reverse-KL). Theory only, no LLM predictor, no held-out. Verification: **FULL-TEXT** (abstract/intro).

#### 22–23. Chain-structure papers with no predictor — **SIBLING**

- **Chained Tuning Leads to Biased Forgetting — arXiv:2412.16469**. The one paper that studies *chains* directly: task-then-safety vs safety-then-task ordering, and the new metric "biased forgetting". Measurement + mitigation, no forecast. Verbatim (Abstract): *"we first show that models trained on downstream tasks forget their safety tuning to a greater extent than models trained in the opposite order."* Verification: **ABSTRACT-ONLY**.
- **Repeated post-training is not Self-improving: Diagnosing Scientific Amnesia in Continual DPO Pipelines — arXiv:2606.21089**. Chained-DPO diagnosis; the previous checkpoint is both initialization and reference policy. Diagnostic, no predictor. Verification: **ABSTRACT-ONLY**.
- Related, unread: **arXiv:2507.05386 "Reinforcement Fine-Tuning Naturally Mitigates Forgetting in Continual Post-Training"** (UNVERIFIED beyond title), **arXiv:2607.09202 "Interference and Retention in Continual Learning"** (ABSTRACT-ONLY; interference energy = forgetting in the frozen-feature regime, recovered via path-averaged curvature — a mitigation method, IGFA).

#### 24. Transferability estimation — the SIBLING lane a reviewer will demand

All predict *target-task* performance without training, never forgetting. Titles verified via arXiv abs pages:
- **arXiv:2102.11005** — LogME: Practical Assessment of Pre-trained Models for Transfer Learning
- **arXiv:2002.12462** — LEEP: A New Measure to Evaluate Transferability of Learned Representations
- **arXiv:1908.08142** — Transferability and Hardness of Supervised Classification Tasks (H-score / NCE lineage)
- **arXiv:2110.06893** — Newer is not always better: Rethinking transferability metrics, their peculiarities, stability and performance
- **arXiv:2504.20121** — Benchmarking Transferability: A Framework for Fair and Robust Evaluation (UNVERIFIED, title from search listing only)

Verification: **ABSTRACT-ONLY / title-only.** Cite as prior art for the *method shape*, never as forgetting predictors.

---

#### 25–29. WRONG-OBJECT — recorded so the next agent does not re-find them

- **arXiv:2608.03887 — Omega-S: A Functional Resilience Index for LLM Fine-Tuning.** Reads as in-lane ("computed from the weight matrix alone") but is a **training-time regularizer**, not a forecast. Verbatim (Abstract): *"We present Omega-S, a drop-in penalty computed from the weight matrix alone: it needs no previous-task data, no Fisher matrix and no stored copy of the old weights."* Sole citer of arXiv:2606.18024. Verification: FULL-TEXT (abstract).
- **arXiv:2601.18699 — Mechanistic Analysis of Catastrophic Forgetting in LLMs During Continual Fine-tuning.** Web summarizers repeatedly attribute a gradient-alignment forgetting predictor to this paper. **It contains no such thing** — see §Reported failures. Its actual content is CKA + MoE routing-gate drift maps plus a mitigation (Low-Rank Circuit Projection). Verification: FULL-TEXT.
- **arXiv:2510.04202 — Spectral Alignment as Predictor of Loss Explosion in Neural Network Training.** *Very* close to the program's core object — "monitors the distributional alignment between layer inputs and the principal singular vectors of weight matrices" — but the predicted outcome is training divergence / representational collapse, not forgetting. **Flag to the program lead as an unexpectedly close near-prior for the "high-energy layer-input direction" object, in a different lane.** Verification: ABSTRACT-ONLY (title verified).
- **arXiv:2602.22988 — Residual Koopman Spectral Profiling for Predicting and Preventing Transformer Training Instability.** Predicts divergence at initialization with a gradient-based baseline (claimed AUROC 0.995 vs 0.758). Wrong outcome variable; right methodological template. Verification: ABSTRACT-ONLY (title verified).
- **arXiv:2606.31092 — Fora: From Weight-Space to Function-Space Protection in Capability-Preserving Fine-Tuning.** A *mitigation* method, so out of lane 1 — but **flag urgently to the program lead**: FORA estimates "per layer, the principal directions $Q$ of the input-activation covariance" and bars the update from reading them. That is the house object (input-activation energy directions), used as a protection constraint rather than a discovery. Verbatim (Abstract): *"we argue that a capability is characterized more faithfully by the activation subspace it induces than by the singular geometry of the weight matrix, and develop function-space protection ... From label-free calibration inputs, FORA estimates, per layer, the principal directions $Q$ of the input-activation covariance and forms a right projector $P_Q = I - QQ^T$."* Verification: ABSTRACT-ONLY (title verified via arXiv abs page).
- **arXiv:2605.06654 — Optimizer-Model Consistency: Full Finetuning with the Same Optimizer as Pretraining Forgets Less.** Out of lane 1 (no predictor) but **flag to the program lead**: it is a published optimizer→forgetting causal claim with a Muon-vs-AdamW contrast, adjacent to the gradient-sink mechanism. Verification: ABSTRACT-ONLY (title verified).
- Also recorded, all mitigation/measurement, none predictive: arXiv:2602.07892 (Safety Alignment as Continual Learning, orthogonal gradient projection), arXiv:2510.14301 (safety-sensitive subspace / harmful-resistant null space — note the null-space misreading hazard, this is the null space of *preserved-knowledge keys*), arXiv:2505.14185 (Safety Subspaces are Not Linearly Distinct), arXiv:2602.17546, arXiv:2508.02079 (AlignGuard-LoRA), arXiv:2605.02105 (Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting), arXiv:2605.12705 (Early Data Exposure), arXiv:2605.30148, arXiv:2502.02797 (Upweighting Easy Samples), arXiv:2603.07415 (Context Channel Capacity — Split-MNIST hypernetwork theory), arXiv:2606.20431, arXiv:2508.05059 (Learning from Oblivion — weight synthesis, not forecasting), arXiv:2604.11508.

---

## Reported failures

1. **The search summarizer fabricated a predictor and attributed it to arXiv:2601.18699.** Multiple web searches returned confident prose claiming that paper shows *"gradient alignment in the first epoch correlated with final forgetting magnitude"*, that *"67 percent of [Q/K] parameters experienc[e] gradient conflicts compared to 34 percent for value projections and 29 percent for feedforward weights"*, that *"task similarity emerged as the strongest predictor of forgetting severity"*, and that *"negative gradient similarity (less than -0.3) is associated with 2.4 times higher forgetting rates"*. **None of it is in the paper.** Full-text grep of arxiv.org/html/2601.18699v2: `"gradient align"` → 0 hits; `"first epoch"` → 0; `"gradient conflict"` → 0; `"task similarity"` → 0; `67 percent|67%` → 0; `2.4 times|2.4x` → 0. Anyone building a claim on those numbers is building on nothing. This is the same failure mode as the invented "0.60/0.70/0.75/0.79" sequence flagged in the brief.

2. **arXiv:2602.15799's "quantifiable before observing safety failures" is not element (a).** The Overlap Score is defined on $\Delta W$ from a completed fine-tune. "Before" refers to the safety evaluation, not the training run. Two web summaries presented this as a pre-training predictor. The paper also contradicts itself on this point (see #9).

3. **arXiv:2605.09608 (Geometry Conflict) is not a pre-flight predictor and never claimed to be.** Full-text count of `pre-hoc|before training|a priori|prior to fine` = **0**. Its ρ = 0.59 / 0.48 numbers are step-level, during-training. The prompt's framing of it as "the baseline to beat" is right for (c) and irrelevant to (a).

4. **arXiv:2606.17649 does not study forgetting at all** despite ranking first on the query "forecasting which capabilities fine-tuning will degrade". `forget` occurs 3× in the full text, all in the intro sentence and two reference titles.

5. **The arXiv API (export.arxiv.org/api/query) rate-limited and returned zero bytes** for roughly 40 minutes mid-session. Fallback used: `https://arxiv.org/abs/{id}` + `citation_title` meta-tag extraction, and `https://arxiv.org/search/`. All IDs in this dossier were verified by one of those two routes; every ID resolved to a matching title.

6. **The OpenReview search API (`api.openreview.net/notes/search`) appears to index mostly pre-2024 venues.** Three queries (`forecasting+forgetting`, `predicting+forgetting+before+fine-tuning`, `pre-hoc+forgetting`) returned nothing later than 2023 and no in-lane paper. ICLR 2026 / NeurIPS 2025 in-lane submissions were reached instead via Google `site:openreview.net` results embedded in web search, which surfaced qCIg2WGudx (=2510.17776), bzNwexOPWm / u1eynu9DVf (=2402.01865), vWMij23BmQ (=2502.06042), YW6edSufht (=2503.19206), and wKkKkFteiO ("Stop Before You Forget: NTK-Guided Early Stopping for Continual Learning", OpenReview-only, **no arXiv ID found** — an early-*stopping* method, not a pre-flight forecast; UNVERIFIED, abstract not read).

7. **arXiv:2502.04959's cited-by set is entirely out of lane.** The mandated sweep returned ~100 citers, all model merging (CORAM, SAFE-Merge, SWIM-merging, PACT, ResMerge, task-vector geometry, LoRA merging). Recorded so the next agent does not repeat it. Note the paper is *"No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces"* — a merging paper, so this outcome is expected; the anchor may have been mis-specified in the brief.

8. **No lab-blog source produced an in-lane result.** Ai2 (OLMo 2 / Tülu 3 blogs and release notes), Anthropic, OpenAI, GDM, Meta FAIR, transformer-circuits.pub, Alignment Forum and LessWrong were searched via targeted queries (#33, #38). Tülu 3 discusses forgetting as a motivation for its data mixture; no blog publishes a forgetting *forecast*. GitHub READMEs surfaced only `github.com/AuCson/low-rank-forgetting` (code for #3) and `github.com/jiashengsally/llm-regression-signals` (code for #18).

## Queries that returned nothing

Full list of queries that produced **no new in-lane paper** (many returned results; none were in lane):

- arXiv listing `"forgetting before" fine-tuning predictor` — **0 entries returned, literally empty result set.**
- arXiv listing `"a priori" forgetting language model prediction` — 1 entry, unrelated (arXiv:2108.13759, faithful explanations).
- arXiv listing `"predict forgetting"` — 5 entries; only arXiv:2406.14026 in lane (already found); arXiv:2603.04688 is neuroscience, arXiv:2211.02307 is video segmentation.
- arXiv listing `forecasting+catastrophic+forgetting` — 50 entries, 0 in lane.
- arXiv listing `pre-hoc+forgetting` — 7 entries, 0 in lane.
- arXiv listing `predicting+forgetting+fine-tuning` — 50 entries, 1 in lane (2607.23711, the closest paper — found here).
- `export.arxiv.org` API abstract searches on `abs:"predict" AND abs:"forgetting" AND abs:"fine-tuning"`, `abs:"predicting forgetting"`, `abs:"forecast" AND abs:"forgetting"` — **all returned 0 bytes (rate-limited, not empty result sets).**
- OpenReview API: `forecasting+forgetting`, `predicting+forgetting+before+fine-tuning`, `pre-hoc+forgetting` — 45 notes total, 0 in lane, none later than 2023.
- Semantic Scholar cited-by `arXiv:2502.04959` — ~100 citers, 0 in lane.
- Web: `retention prediction across SFT DPO RL stages generalizes to unseen chain predictor beats norm baseline` — 0 relevant; the engine explicitly reported failure to match.
- Web: `"knowledge erosion" OR "capability regression" forecast model update weight geometry deployment` — 0 relevant (returned soil-erosion literature).
- Web: `anticipate capability regression post-training pipeline stage predictor validated unseen chain` — 0 in lane.
- Web: `Ai2 OLMo Tulu report forgetting across post-training stages predict which capabilities regress` — 0 in lane; engine noted "the search results don't contain a specific technical report that details predictions about which capabilities regress".
- Web: `Fisher information pretrained model predicts which benchmark drops after fine-tuning LLM correlation` — 0 in lane across three reformulations by the engine.
- Web: `audit model before training which capabilities at risk weight matrix diagnostic score LLM` — 0 in lane (returned governance/auditing-policy literature).
- Web: `"which skills" OR "which abilities" will degrade predict in advance fine-tuning large model` — 0 in lane (returned arXiv:2310.05492, data-composition effects, descriptive not predictive).
- Web: `data attribution datamodel predicts capability loss post-training language model before run` — 0 in lane; nearest is arXiv:2602.11079 (Probe-Based Data Attribution, UNVERIFIED) which is post-hoc.
- Web: `zero-shot prediction fine-tuning outcome forgetting weights only no training NeurIPS ICML 2026` — 0 in lane.
- Web: `predict forgetting continual pretraining domain adaptation before running estimate LLM prospective` — 0 in lane.
- Web: `"forgetting" predictor validated "held-out" post-training stages 2026 arxiv beats baseline` — 0 new in lane.
- Web: `Adam second moment prevents weight movement high-energy activation directions gradient large weights small` — 0 papers; returned tutorials only. **The gradient-sink phenomenon has no published name and no published paper under this description.**
- Web: `"probe" small number of steps predicts final forgetting LLM extrapolate retention curve` — 0 in lane (returned Ebbinghaus-curve replay methods).
- Web: `"pre-flight" OR "preflight" check before fine-tuning predict degradation language model` — 0 new in lane; the term "pre-flight" does not exist in this literature.
- Web: `forecast forgetting multi-stage post-training pipeline held-out chain predictor evaluation` — 0 in lane.
- Web: `scaling law extrapolate forgetting unseen post-training stage predict retention magnitude` — 0 new in lane.
- Web: `"early warning" signal forgetting before fine-tuning LLM screen training run` — 0 in lane (returned only the fabricated arXiv:2601.18699 summary, see failure 1).
- Web: `alignment forum lesswrong predict capability loss from weights before fine-tuning forecasting` — 0 in lane.
