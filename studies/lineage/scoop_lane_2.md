### LANE 2 — S2: Optimizer mismatch explained by an Adam-avoided subspace

**Claim to kill (verbatim):** *No published work localizes optimizer-mismatch damage (Adam-pretrained → Muon / Shampoo / SOAP / SGD fine-tuning, or the reverse) to a specific weight subspace, or removes the penalty by constraining the new optimizer's updates to a subspace.*

**VERDICT: NARROWED** (not killed). No paper found does either disjunct. But the claim as written is too loose in four places, and the sharpened version below is what survives. Separately, three papers found in this sweep bear adversarially on the *program's* premises (not on this claim) and are recorded in §C — do not skip them.

#### Sharpened claim (each qualifier names the paper it excludes)

> No published work
> (i) measures, **per weight-space direction**, where the damage from an optimizer switch (Adam↔Muon/Shampoo/SOAP/SGD) lands — as distinct from a **scalar** norm/geometry account of that damage (excludes `2605.10468`, whose only weight-space measurement is a scalar L2/cosine distance, Table 17; excludes `2605.06654`, whose account is activation-norm geometry with **no eigendecomposition anywhere in the paper**), from a **margin-geometry** account (excludes OpenReview `INti5Xsbsq`), and from a **stagnation/capacity** localization rather than a damage localization (excludes OpenReview `RUgiEJJ9Fo`);
> nor (ii) removes the optimizer-mismatch penalty by constraining the new optimizer's update to a subspace **identified from the pretrained model or from the previous optimizer's history** — as distinct from a **random/low-rank** subspace (excludes LoRA in `2605.10468` and `2608.14492`), a **prior-task-gradient** subspace (excludes `2605.08949` Muon-OGD, `2606.10406` FOGO, `2601.00231` GRIT), a **curvature/merging** subspace with no optimizer in the story (excludes OpenReview `NrGCh79ANM`), a **coordinate** subset (excludes `2407.20999` MoFO), or a reshaping of **the update's own singular-value distribution** (excludes `2605.19282` Pion, `2606.31591` Evil Spectra, `2510.06627` POME, `2606.13867` Muon^p, OpenReview `bYiOucINlv` DynMuon).

**Decisive negative:** across all of arXiv, `all:"optimizer mismatch" AND all:"subspace"` returns **0 entries**, and `abs:"optimizer mismatch" AND abs:"projection"` returns 1 entry which is a CBCT reconstruction paper. The phrase "optimizer mismatch" appears in only **13** arXiv abstracts total, of which **2** are in lane.

**Closest paper:** `arXiv:2605.06654` — *Optimizer-Model Consistency: Full Finetuning with the Same Optimizer as Pretraining Forgets Less*. The single sentence that makes it closest (§3.2, Assumption 1, Eq. 2, verbatim):

> "Assumption 1 (Approximation of forgetting loss increase). Consider the SFT update ΔW ∈ ℝ^{m×n}. The increase in loss caused by SFT can be approximated by 𝓛_forget(ΔW) ≜ ½ 𝔼[‖ΔW x‖₂²], where x denotes the input activation of pretraining data at θ₀ and the expectation is taken over x."

That functional *is* our object: the damage of a fine-tune update is exactly its action on the pretraining input-activation second moment 𝔼[xxᵀ]. The paper is one eigendecomposition away from the claim — and never takes the step. Verified by grep over the full HTML: `eigen` occurs **0** times, `principal` **0** times, `top-` **0** times, and `subspace` occurs **once, in the bibliography only**.

**Rounds run: 8** (mine) **+ 2 delegated sweeps** · **Queries run: ~64** (mine) **+ ~66** (delegated) · New in-lane papers per round: **[8, 9, 10, 0, 4, 3, 0, 0]**. Two consecutive dry rounds = R7, R8 (12 queries, 0 papers touching either disjunct). R4 was also dry.

---

## §A — Papers that bear directly on the claim

#### 1. Can Muon Fine-tune Adam-Pretrained Models? — arXiv:2605.10468 · ICML 2026 (OpenReview: https://openreview.net/forum?id=NKKwTEYdAm) · **NEAR-MISS**
Problem: Muon fine-tuning of Adam-pretrained checkpoints underperforms; why, and what fixes it.
What it measures: object = downstream task metric + scalar weight displacement; statistic = perplexity/accuracy, plus L2 and cosine distance from the pretrained weights; null = the *matched-optimizer* fine-tune (Adam→Adam) and a Muon-pretrained mirror arm; held-out yes (commonsense benchmarks after MetaMath fine-tuning); intervention yes (LoRA, LoRA rank, LoRA variants).
Why it matters: **owns the phenomenon and explicitly frames the fix as "constraining updates" — but the constraint it tests is magnitude/rank, never direction.** Its entire weight-space evidence is one scalar table.
Verbatim:
- §3.1: "using a mismatched pretrained model shifts the perplexity curve upward and leftward—the optimal learning rate becomes smaller, and the best achievable perplexity is worse. This indicates that the model is more sensitive to update strength under mismatch, and that stronger updates cause more disruption to the pretrained knowledge."
- §4.5: "Full fine-tuning causes substantial forgetting for both optimizers, but Full-Muon forgets more than Full-Adam despite achieving worse fine-tuning performance (Table 3). This suggests that the mismatch does not simply lead to weaker learning but actively disrupts pretrained knowledge."
- §E.5, Table 17 caption: "Distance from pretrained weights relative to Adam (normalized so Adam = 1.0×). Values > 1 indicate the optimizer moves weights farther from the pretrained model than Adam; < 1 indicates closer." Table 17 body, Math/Full-FT: Muon L2 `2.37×`, cosine distance `5.61×`; Muon-PE `2.71×` / `7.36×`. Under LoRA the same numbers invert: Muon `0.83×` / `0.69×`.
- §D.4 (the only "subspace" in the paper) is a *theoretical* device: "To isolate the effect of constraining updates to a low-dimensional adapter geometry, we consider the fixed-subspace surrogate W = W₀ + BA, where A ∈ ℝ^{r×n} is fixed" — an **arbitrary fixed** A, not a subspace identified from the model or from Adam's history.
- §B: "the optimizer mismatch problem was first identified using this implementation (42)" — ref 42 = Liu et al. 2025, *Muon is scalable for LLM training*, arXiv:2502.16982.
Verification: **FULL-TEXT** (arxiv.org/html/2605.10468v1).

#### 2. Optimizer-Model Consistency: Full Finetuning with the Same Optimizer as Pretraining Forgets Less — arXiv:2605.06654 · preprint (2026-05-07) · **NEAR-MISS — CLOSEST**
Problem: why does fine-tuning with the pretraining optimizer forget less?
What it measures: object = activation sparsity + weight singular spectrum + forgetting; statistic = ‖x‖₁/(√d‖x‖₂) activation sparsity, stable rank, singular sparsity; null = cross-optimizer grid over the 𝒜_{α,β} steepest-descent family (SignSGD, AdamW, Muon, 𝒜_{1,1}, 𝒜_{∞,∞}); intervention yes (choice of SFT optimizer); theory: Theorem 1.
Why it matters: it is the **only** paper that supplies a *mechanism* for mismatch damage in terms of the input-activation object, and the only one that offers an intervention beyond "shrink the update". **Missing: any subspace. Its localization is coordinate/norm-level (ℓ₁ vs ℓ₂ activation sparsity), not directional. Its fix is "use the same optimizer family", not a projection.**
Verbatim:
- §3.1: "we can observe that the activations, especially input activations, of models trained by AdamW are much sparser compared to those by Muon."
- §3.1: "Muon is 𝒜_{2,2}, thus regularizes input x by ‖·‖₂ and output y by ‖·‖₂. • Adam is 𝒜_{1,∞}, thus regularizes input x by ‖·‖₁ and output y by ‖·‖_∞."
- §3.1, Table 2: "Optimizer Stable Rank Singular Sparsity / AdamW 65.75 0.837 / Muon 114.72 0.875" ("We take the average of the values over all linear layers in GPT-2.")
- §3.2, Assumption 1 (quoted above) and its derivation: "∇²_W 𝓛_pre(θ₀) ∝ 𝔼[xxᵀ]".
- §3.2, Theorem 1: "we can achieve (near) optimal learning-forgetting tradeoff when taking α₂ = α₁ and β₂ ∈ [2, ∞] for the SFT optimizer 𝒜_{α₂,β₂}, i.e., the least forgetting while achieving the same SFT performance."
- §3.2, Remark 2: "Also note that LoRA generally fails to achieve the best tradeoff under the settings, since its adapter structure cannot fit the optimal choice for activations regularized by any norm."
**Live disagreement worth banking:** that last sentence directly contradicts `2605.10468`'s central claim that LoRA mitigates the mismatch. The two papers are four days apart (2026-05-07 vs 2026-05-11) and neither cites the other. Whoever settles it owns the question.
Verification: **FULL-TEXT** (arxiv.org/html/2605.06654v1).

#### 3. Muon is Scalable for LLM Training (Moonlight) — arXiv:2502.16982 · Moonshot AI tech report · **SIBLING (origin of the phenomenon)**
Problem: scaling Muon; includes the first report of the mismatch.
What it measures: object = SFT benchmark scores under a 2×2 pretrain-optimizer × SFT-optimizer grid, plus SVD entropy of weight matrices; null = the matched cells of that grid; intervention = optimizer choice.
Why it matters: **it names the mechanism as an explicit open problem** — as of Feb 2025 nobody knew why, and §A/§B above show the two 2026 papers still do not localize it.
Verbatim:
- §4 Discussions, "Understanding and Solving the Pretraining-Finetuning Mismatch": "A notable phenomenon observed in practice is the suboptimal performance of models pretrained with AdamW when fine-tuned with Muon, and vice versa. This optimizer mismatch presents a significant barrier to effectively leveraging the extensive repository of AdamW-pretrained checkpoints, thereby necessitating a rigorous theoretical investigation. A precise understanding of the underlying mechanisms is essential for devising robust and effective solutions."
- §3.4: "for over 90% of the weight matrices, the SVD entropy when optimized by Muon is higher than that of AdamW, providing strong empirical evidence for Muon's superior capability in exploring diverse optimization directions."
- §2.1 (**sign/object check, see §C3**): "orthogonalization can ensure that the update matrices are isomorphic, preventing the weight from learning along a few dominant directions (Jordan et al. 2024)."
Verification: **FULL-TEXT** (arxiv.org/html/2502.16982v1). *Caveat: I did not extract Table 6's numbers cleanly from the HTML; do not quote them without re-reading the artifact.*

#### 4. OLion: Approaching the Hadamard Ideal by Intersecting Spectral and ℓ∞ Implicit Biases — arXiv:2602.01105 · preprint · **NEAR-MISS**
Problem: combine Muon's spectral control with Lion's coordinate-wise control in one optimizer.
What it measures: object = pretraining loss + SFT downstream accuracy; null = AdamW and Muon at comparable tuning; intervention yes (the optimizer itself); held-out yes (math benchmarks after Llama-3.1-8B SFT).
Why it matters: **the only published method whose abstract claims to mitigate optimizer mismatch by changing the update geometry.** Missing: the constraint is a *norm-ball intersection* (a non-convex matrix set), not a linear subspace, and it is not derived from anything measured on the Adam-pretrained checkpoint. The mechanism is offered as speculation, not tested.
Verbatim:
- Abstract: "it mitigates optimizer mismatch when fine-tuning AdamW-pretrained checkpoints."
- §5.5: "One plausible explanation is that OLion reduces optimizer mismatch relative to Muon while still retaining spectral control. In particular, the post-orthogonalization sign step introduces an element-wise normalization structure that is closer in spirit to AdamW-style coordinate control, which may make the AdamW-pretrained checkpoint more compatible with OLion than with Muon's purely orthogonal (and less coordinate-normalized) update."
Verification: **FULL-TEXT** (arxiv.org/html/2602.01105v2).

#### 5. Escaping the Subspace Trap: The Role of Optimizer Geometry in Model Width Expansion — OpenReview: https://openreview.net/forum?id=RUgiEJJ9Fo · ICML 2026 Conference Submission · **NEAR-MISS · UNVERIFIED**
**No arXiv ID** — I searched arXiv for "subspace trap width expansion" and "width expansion inherit capabilities optimizer isotropic subspace": 0 results. Existence corroborated independently: the GitHub repo named in the abstract, `github.com/A-PolarBear/Model-Width-Expansion`, has README line 1 = the exact paper title.
Problem: growing a wider model from a pretrained seed (HyperCloning-style) and why the expanded capacity stays unused.
What it measures (from abstract only): object = parameter updates during continual pre-training; claim = they stagnate in a low-dimensional subspace aligned with the initialization.
Why it matters: **it is the single closest published statement to the program's causal mechanism — that the elementwise-adaptive vs isotropic optimizer distinction is precisely a statement about which weight subspace the updates occupy.** Missing for *this lane*: it localizes **stagnation/capacity loss**, not **damage**; the subspace is initialization-symmetry-derived in a width-expansion setting, not activation-energy-derived; and there is no optimizer switch on a fixed model.
Verbatim (abstract, via OpenReview `/notes/search` API): "we identify a phenomenon termed the _**Subspace Trap**_: during continual pre-training, parameter updates largely stagnate within a low-dimensional subspace aligned with the initialization, limiting the effective capacity of the expanded model." · "In particular, element-wise adaptive optimizers remain confined to the trap, whereas optimizers that yield an isotropic geometry of parameter updates can escape."
Verification: **ABSTRACT-ONLY.** openreview.net HTML and `/pdf` are behind a Cloudflare challenge (403 to curl and to WebFetch); `notes?forum=` and `notes?id=` return `ChallengeRequiredError`. Only `/notes/search` is open. **Do not upgrade this tag without the PDF.** Note also the sibling submission SPARKLING (arXiv:2602.02472) says copy-based width initialization "introduces gradient symmetry" — which suggests the Subspace Trap's mechanism is duplication symmetry, not activation energy. That reading is **inference, not quoted from RUgiEJJ9Fo.**

#### 6. Pretraining Data Scale Reverses the AdamW–Muon Fine-Tuning Gap — OpenReview: https://openreview.net/forum?id=INti5Xsbsq · MOSS @ COLM 2026 Workshop · **NEAR-MISS · UNVERIFIED**
**No arXiv ID** (searched; not found).
Why it matters: supplies a **competing, non-subspace mechanism** for the same phenomenon (margin geometry), and reports that the *direction* of the AdamW–Muon fine-tuning gap depends on pretraining token budget. That is a confound for any experiment in this lane run at a single pretraining scale.
Verbatim (abstract): "beyond a sufficiently large pretrain token budget, AdamW outperforms Muon after fine-tuning." · "we show that Muon learns geometrically smaller margins than AdamW, leaving examples more sensitive to weight updates that serve as a proxy for fine-tuning induced updates."
Verification: **ABSTRACT-ONLY** (Cloudflare, as above).

#### 7. Muon^p: Muon with Fractional Spectral Powers — arXiv:2606.13867 · preprint · **NEAR-MISS (and a control that attacks the lane's framing)**
Problem: interpolate between Muon (p=0) and GD via updates UΣ^pV^⊤; especially targeted at fine-tuning.
What it measures: object = validation perplexity + downstream accuracy; **null = a Muon-pretrained checkpoint** (the matched-optimizer arm); intervention yes (p).
Why it matters: **it runs the control that most threatens this lane's premise and reports against the mismatch story.**
Verbatim: "Since Llama3-1B was pretrained using AdamW, finetuning on Muon or Muon^p creates an optimizer mismatch, which can harm finetuning performance [35, 43]. To study this effect, we pretrained a randomly initialized Llama3-1B model using Muon, on 9.83 billion tokens of Fineweb. We then finetuned it using AdamW, Muon, and Muon^p. Table 1 shows that despite matching the pretrain optimizer (and having an advantage), Muon still underperforms Muon^p and Adam, **suggesting that Muon^p's superior finetuning performance on the off-the-shelf pretrained Llama3-1B model results from more fundamental reasons than optimizer mismatch.**"
Also: "In this regime, Muon's gradient updates with p = 0 discards all this directional information, while using 0 < p < 1 keeps Muon's conditioning benefit but restores some preference for [dominant directions]" — a spectral, not subspace, localization; and the object is the **gradient's** singular spectrum.
Verification: **FULL-TEXT** (arxiv.org/html/2606.13867v1).

#### 8. Muon-OGD: Muon-based Spectral Orthogonal Gradient Projection for LLM Continual Learning — arXiv:2605.08949 · preprint · **NEAR-MISS**
Why it matters: this is the closest published instance of the **mechanical shape** of disjunct (ii) — Muon's updates constrained to a subspace to avoid damaging prior knowledge. Missing: the protected subspace is derived from **prior-task gradients** (classic OGD/GPM), not from the pretrained model's geometry or Adam's history; and the paper never frames the problem as optimizer mismatch.
Verbatim (abstract): "By applying orthogonalized momentum updates that avoid protected directions associated with prior tasks, Muon-OGD aims to improve the stability--plasticity trade-off in sequential LLM adaptation."
Its only use of the word "mismatch" is about geometry-of-projection, not optimizers: "The above viewpoints reveal a fundamental mismatch between the geometry underlying modern optimization methods and that used in projection-based continual learning."
Verification: **FULL-TEXT** (grep over arxiv.org/html/2605.08949v2 confirms `Adam-pretrained`=0, `optimizer mismatch`=0, `pretrained with Adam`=0 occurrences).

#### 9. Evil Spectra: How Optimisers can Amplify or Suppress Emergent Misalignment — arXiv:2606.31591 · preprint · **NEAR-MISS**
Why it matters: it (a) localizes an **optimizer-induced harm** to the **singular-value distribution of the weight delta** and (b) **removes it by constraining that spectrum**. That is the closest published (localize → fix) pair in the whole sweep. Missing for this lane: the harm is emergent misalignment, not pretrained-knowledge damage from an optimizer switch; the "localization" is a spectrum-concentration statistic, not an identified subspace; and there is **no optimizer mismatch** — both pretraining and fine-tuning sides are not varied.
Verbatim (abstract): "the choice of optimiser has the largest effect, producing a 7x spread in misalignment rate." · "Muon, the adaptive optimiser that preserves alignment the best, implicitly regularises for a more uniform distribution of singular values of the LoRA adapter. We evaluate this insight by training with an additional loss term that incentivises a flatter singular value spectrum, and find that this substantially recovers alignment for the more EM-prone adaptive optimisers (Adam and Lion), with negligible cost to training loss."
Companion LessWrong post: https://www.lesswrong.com/posts/Wq6CaAbiixoCEzbat/optimiser-choice-can-amplify-or-suppress-emergent-1 — reported by the delegated blog sweep, **not verified by me**: "Adam and Lion concentrate the adaptation into a handful of directions, while Muon (which orthogonalises its updates) spreads it near-uniformly." Treat the LW wording as second-hand until fetched.
Verification: **ABSTRACT-ONLY** (arXiv API; title/ID confirmed).

#### 10. Rethinking Muon Beyond Pretraining: Spectral Failures and High-Pass Remedies for VLA and RLVR (method name: **Pion**) — arXiv:2605.19282 · preprint · **NEAR-MISS**
Why it matters: constrains a new optimizer's update spectrum *explicitly in order to preserve pretrained structure* — the nearest prior art to disjunct (ii) by motivation. Missing: the filter is defined on the **update's own** singular values, not on any subspace measured in the Adam-pretrained weights; the setting is VLA/RLVR post-training instability, not Adam→Muon mismatch damage; and no damage is localized.
Verbatim (abstract): "This design induces a sharp spectral high-pass effect, anchoring dominant singular values at 1 while suppressing noisy tail components toward 0, with controllable filter strength. To preserve pretrained per-head heterogeneity, Pion also supports a per-head mode that applies updates independently across attention heads via a simple reshape, at no extra cost."
Verification: **ABSTRACT-ONLY.** (Note: the delegated sweep reported this paper as titled "Pion"; the actual title is as given above. Corrected here.)

#### 11. Revisiting the Role of Pretrained Weights in Model Merging: On Near-Optimality within the Core Subspace — OpenReview: https://openreview.net/forum?id=NrGCh79ANM · ICML 2026 Conference Submission · **NEAR-MISS · UNVERIFIED**
Why it matters: it **prescribes exactly the fix shape** of disjunct (ii) — protect the dominant singular subspace, inject adaptation into its orthogonal complement — for preserving pretrained generalization. Missing: **no optimizer anywhere in the story**; the setting is training-free model merging.
Verbatim (abstract): "the components of pretrained weights residing in the core subspace—defined by the dominant singular vectors—are essential for maintaining generalization across diverse tasks." · "These findings suggest that task-specific adaptations should be injected primarily into the orthogonal complement of the core subspace, thereby preserving the generalization properties of the pretrained model."
Verification: **ABSTRACT-ONLY** (I re-ran the OpenReview search myself and confirmed title, forum id, venue string, and both quotes).

#### 12. FOGO: Forgetting-aware Orthogonalization Optimizer — arXiv:2606.10406 · preprint · **SIBLING**
Why it matters: an optimizer that does subspace-localized analysis of forgetting *and* an orthogonal-correction fix. But the subspace is the **top-r singular subspace of the momentum buffer B_{t−1}**, the regime is general/continual training, and there is no optimizer switch.
Verbatim: "To capture such fine-grained conflicts, we analyze mismatch within the dominant singular subspace of B_{t−1}." · "FOGO spectrally orthogonalizes momentum updates to prevent dominant directions from monopolizing optimization." · Theorem 1 is titled "Suppression of off-subspace directions."
Verification: **FULL-TEXT** (grep; `Adam-pretrain`=0, `optimizer mismatch`=0).

#### 13. MoFO: Momentum-Filtered Optimizer for Mitigating Forgetting in LLM Fine-Tuning — arXiv:2407.20999 · OpenReview: https://openreview.net/forum?id=fBhgu6PsA7 (ICLR 2025 submission) · **SIBLING**
Why it matters: constrains the optimizer's update to a **coordinate** subset to reduce forgetting — same shape as (ii) but axis-aligned, and forgetting-motivated rather than mismatch-motivated.
Verbatim (arXiv abstract): "MoFO is an extension of greedy block coordinate descent (BCD) methods: in each iteration, MoFO only updates the model parameters with the largest momentum magnitudes, while keeping all other parameters fixed."
Verification: **ABSTRACT-ONLY** (arXiv ID and OpenReview forum both confirmed by me).

#### 14. No Subspace to Track: Non-Identifiability and Optimizer State in Low-Rank Training — arXiv:2607.05872 · preprint · **SIBLING**
Why it matters: the only paper found that treats **Adam's second-moment state under a change of subspace coordinates** as the object — i.e. genuine preconditioner-transport mismatch. Different setting (GaLore-style low-rank training, not a fine-tune optimizer switch), but it is the nearest thing to the "stale/discarded second moment" synonym in the brief.
Verbatim (abstract): "What helps instead follows from treating each refresh as a change of coordinates for Adam's state. Carrying the second moment blindly is provably about (r-k*)/2 worse than the best rotation-blind estimator, while the first moment transports exactly through the rotation."
Verification: **ABSTRACT-ONLY.**

#### 15. GRIT — Geometry-Aware PEFT with K-FAC Preconditioning, Fisher-Guided Reprojection, and Dynamic Rank Adaptation — arXiv:2601.00231 · preprint · **SIBLING**
Why it matters: reprojects the adapter basis onto **dominant Fisher eigendirections** to suppress drift, and models forgetting. Fisher ≈ 𝔼[xxᵀ]⊗… , so this is the same metric object as `2605.06654`'s Assumption 1 — but used to *choose where to put capacity*, with no optimizer-mismatch object.
Verbatim (abstract): "periodically reprojects the low-rank basis onto dominant Fisher eigendirections to suppress drift".
Verification: **ABSTRACT-ONLY.**

#### 16. POME: Post Optimization Model Edit via Muon-style Projection — arXiv:2510.06627 · preprint · **SIBLING**
Why it matters: applies a Muon-style spectral projection **directly to ΔW post-hoc**, decoupled from training. Explicitly optimizer-agnostic, so it neither localizes nor repairs mismatch — but it is the cleanest existing demonstration that reshaping ΔW's spectrum alone changes downstream quality.
Verbatim (abstract): "The core idea is to apply a muon-style projection to ΔW, the difference between the fine-tuned and pretrained weights. This projection uses truncated singular value decomposition (SVD) to equalize the influence of dominant update directions and prune small singular values" · "making it universally compatible with any optimizer".
Verification: **ABSTRACT-ONLY.**

---

## §B — Sibling background (optimizer geometry / basis dependence), recorded so the next agent does not re-find them

- **The Loss Does Not See the Basis, but Adam Does** — arXiv:2608.05136 · **SIBLING**. Cleanest published gauge-level statement: "Gradient descent, momentum, 'shared-scalar' Adam, Muon, and Shampoo satisfy it [gauge-equivariance]. Adam, RMSProp, and the other coordinate-wise methods do not." Weight space, but pretraining-from-scratch, no transfer. ABSTRACT-ONLY.
- **Understanding Adam Requires Better Rotation Dependent Assumptions** — OpenReview https://openreview.net/forum?id=KD4wgunbhO · NeurIPS 2025 Submission · **SIBLING**. "Adam's performance in training transformers degrades under random rotations of the parameter space, indicating a crucial sensitivity to the choice of basis in practice." ABSTRACT-ONLY (verified by me).
- **Outlier-Safe Pre-Training for Robust 4-Bit Quantization of LLMs** — arXiv:2506.19697 · ACL 2025 · **SIBLING**. "OSP combines three key innovations: (1) the Muon optimizer, eliminating privileged bases while maintaining training efficiency" · "OSP models exhibit near-zero excess kurtosis (0.04) compared to extreme values (1818.56) in standard models". Activation space, pretraining, not weight deltas. ABSTRACT-ONLY.
- **Muon Outperforms Adam in Tail-End Associative Memory Learning** — OpenReview https://openreview.net/forum?id=twbMFL0DMp · ICLR 2026 · **SIBLING**. Localizes Muon's *benefit* to VO-attention/FFN modules and singular-spectrum isotropy. ABSTRACT-ONLY.
- **Why Muon Outperforms Adam: A Curvature Perspective** — arXiv:2606.04662 · **SIBLING**. Normalized Directional Sharpness; "Muon attains a smaller average NDS than GD by balancing update energy across curvature groups". ABSTRACT-ONLY.
- **To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters** — arXiv:2603.00742 · **SIBLING**. Muon's speed costs GD's simplicity bias. ABSTRACT-ONLY.
- **Muon Learns More Robust and Transferable Features than Adam** — arXiv:2606.09658 · **SIBLING**. Margins + effective rank of hidden states. ABSTRACT-ONLY.
- **(How) Learning Rates Regulate Catastrophic Overtraining** — arXiv:2604.13627 · **SIBLING**. Forgetting via LR implicit regularization + sharpness; no optimizer switch. ABSTRACT-ONLY.
- **DynMuon: A Dynamic Spectral Shaping View of Muon** — OpenReview https://openreview.net/forum?id=bYiOucINlv · HiLD @ ICML 2026 · **SIBLING**. "positive p helps early by emphasizing high-curvature directions ... while mildly negative p helps later by reallocating update strength toward low-curvature directions". ABSTRACT-ONLY (verified by me).
- **The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks** — OpenReview https://openreview.net/forum?id=DpIc1cpNKG · ICML 2026 · **SIBLING** (verified by me). Supplies the "different implicit bias" premise; margin-maximization, no fine-tuning.
- **Regularizing Optimizer Updates via Feasible-Set Projection** — OpenReview https://openreview.net/forum?id=ZNNXOKeTPj · HiLD @ ICML 2026 · **SIBLING** (verified by me). Generic post-hoc projection of any optimizer's update, motivated by weight-norm growth.

**WRONG-OBJECT (one line each, recorded so nobody re-opens them):**
`2608.14492` sMuon (Muon inside LoRA, math not mismatch) · `2605.22432` AMUSE (river/valley subspaces, pretraining stability) · `2607.16169` Muon in agentic RL (RMS-matched control, no weight space) · `2608.01997` AOS (optimizer switching for convergence speed, momentum transfer, no subspace) · `2608.03919` NAP (quantization affine params) · `2605.19301` iGSP (VLM CL, feature subspace) · `2504.07097` Sculpting Subspaces / `2505.11816` CoSO / `2103.07113` Adam-NSCL (prior-task gradient/feature projection CL, no optimizer swap) · `2511.17100` Geometric-disentanglement Unlearning (retain-gradient subspace, unlearning) · `2511.08401` Source-Optimal Training is Transfer-Suboptimal (ridge regularization, not optimizers) · `2602.04669` Delving into Muon (UΣ^pV^⊤ family, pretraining) · `2603.10067` HTMuon · `2605.05683` Spectral Lens (pretraining diagnostics) · `2605.24770` Muon in ViTs (gradient spectra, pretraining) · `2511.06086` MuonAll · `2607.20548` SOAP/Muon at scale (systems) · `2605.09176` optimizer survey · `2602.02472` SPARKLING (width expansion stability) · `2603.16731` optimizer-state staleness under quantization · `g2l9bg9DWx` 4-bit-Muon-GRASP (quantization error in top singular subspace) · `2601.09865`, `2509.23106` (Muon + quantization) · `2606.23740` Weight-Space Geometry of Offline Reasoning Training (delta subspaces across *losses*, not optimizers) · `2602.11185`→see §C.

---

## §C — Three findings that attack the PROGRAM's premises (not this claim). Read these.

**C1. `arXiv:2605.07302` — *Pretraining Induces a Reusable Spectral Basis for Downstream Task Adaptation* (2026-05-08). FULL-TEXT.**
This paper asks the program's own first question, in the program's own words, and answers the last bullet the **opposite** way.
- Abstract, verbatim: "Prior work has focused on characterizing this optimization subspace, but largely ignored the complementary question: **why do certain directions remain unexplored during finetuning?** Are these stable directions irrelevant to downstream tasks, or do they already encode task-relevant structure that requires no further adjustment?"
- "the leading singular vectors of pretrained weight matrices remain highly stable under finetuning and **are shared across unrelated downstream tasks**, revealing that pretraining establishes a reusable spectral coordinate system."
- "**Our results reveal that the stable directions encode transferable structure rather than irrelevant noise**".
- Appendix I, verbatim: "masking leading singular vectors causes immediate performance degradation, whereas masking from the bottom can remove up to 90% of trailing singular vectors with negligible impact."
**Object check before calling this a contradiction:** their object is the **leading singular vectors of the weight matrix W**; the house object is **layer-input activation energy directions**. Those are different objects and the house claim's ablation null ("random directions matched on removed activation energy") is *not* the null used here (they compare leading-vs-trailing masking, unmatched on energy). But the shape of the finding — *many fine-tunes leave the same leading directions alone, and those directions are heavily read* — is a direct prior for the program's bullet 1 and an inversion of its bullet 4. This must be engaged explicitly, with the two objects measured on the same model.

**C2. `arXiv:2602.11185` — *Spectra: Rethinking Optimizers for LLMs Under Spectral Anisotropy* (2026-01-30). FULL-TEXT.**
Reports the second-moment mechanism with the **opposite emphasis** to the house "gradient sink".
- §2.3, verbatim: "under AdamW-style optimization, spike-dominated second-moment accumulation controls element-wise normalization and **contracts tail update magnitudes**."
- Figure 3 caption, verbatim: "Spike-dominated second-moment accumulation suppresses tail updates (Qwen3-0.6B)."
- §2.3, verbatim: "the spike subspace already explains about 97% of the spectral energy in **V**, while accounting for only about 50% in **M**."
- Abstract: "the spike occupying only about 1.5% of directions yet dominating optimizer statistics."
**Sign/object check:** Spectra says Adam's second moment suppresses the **low-energy tail**, not the high-energy spike — which reads as the opposite of the sink. But (a) their spike is the top singular subspace of the *gradient/momentum matrices*, not the input-activation covariance, and (b) their **V** is the elementwise second moment reshaped, so "the SVD of V" is a third object again. This is a **live tension, not a refutation**, and resolving it is cheap: measure, on one model, whether the directions Adam's ΔW avoids are the top eigendirections of 𝔼[xxᵀ], of the gradient covariance, or of neither.

**C3. Multiple independent sources say *Adam concentrates the update into few directions* — the house claim says Adam's ΔW *avoids* the high-energy directions. These are compatible only if those two direction sets are disjoint.**
- Moonlight §2.1 (FULL-TEXT): orthogonalization "prevent[s] the weight from learning along a few dominant directions" — i.e. non-orthogonalized Adam does concentrate there.
- Evil Spectra (arXiv:2606.31591, ABSTRACT-ONLY): "Muon ... implicitly regularises for a more uniform distribution of singular values of the LoRA adapter", i.e. Adam's adapter spectrum is concentrated.
- Muon^p (FULL-TEXT): "this isotropization especially helps associative-memory layers and tail patterns, because it prevents high-frequency or high-gain directions from monopolizing the update".
The program must state, and then measure, why "the directions ΔW concentrates in" ≠ "the high-input-activation-energy directions". If they coincide, the sink claim inverts.

**C4. An unresolved confound nobody has separated.** Muon has no second moment. So an Adam→Muon fine-tune differs from an Adam→Adam fine-tune in *two* ways at once: different implicit bias, and the absence of any per-coordinate preconditioner adapted to the checkpoint. No paper in this sweep separates them — the closest instrument is `2607.05872`'s treatment of second-moment transport, in a different setting. (This is my inference from the optimizer definitions, **not** a quoted claim from any paper.) A 𝒜_{α,β}-family sweep in the style of `2605.06654` §3.1 with the preconditioner held fixed would isolate it.

---

## Reported failures

1. **arXiv listing search (`arxiv.org/search`) blocked me mid-sweep.** After ~20 queries it returned 0-byte responses. Before that it returned `Bad Request` for any query with more than ~5 terms, which silently ate 5 Round-2 queries (`rotational equilibrium effective learning rate optimizer fine-tuning`, `optimizer state reset fine-tuning pretrained degradation`, `warm start different optimizer pretrained model damage`, `Adam SGD which directions weights move fine-tuning subspace`, `spectral norm geometry versus sign descent geometry fine-tuning knowledge`). I re-ran the intent of all five via the arXiv API in R4–R8. **Consequence: I could not use arXiv listing search for the last four rounds; the API (`export.arxiv.org`) carried them.**
2. **arXiv has no full-text search API.** `all:` in the API covers title+abstract+authors+comments only. The brief's "arXiv full-text search" was therefore approximated with Google `site:arxiv.org` via WebSearch (3 such queries) until the search budget ran out. **This is a real coverage gap: a paper that localizes mismatch damage in a body section without saying so in the abstract would be missed.**
3. **WebSearch budget exhausted (200/200) partway through Round 3**, shared with the two delegated sweeps. Rounds 4–8 used only `export.arxiv.org`, the OpenReview `/notes/search` API, and WebFetch.
4. **Semantic Scholar API returned HTTP 429 on every call after the first two.** I got the anchor's citation list (4 citers, all read) and the citers of `2605.06654`, `2602.01105`, `2605.09608` before it cut off. **I did not obtain "cited by" for `2502.16982`, `2506.19697`, `2605.07302`, or `2602.11185`.** That is the largest remaining hole.
5. **OpenReview is Cloudflare-gated for everything except `/notes/search`.** `notes?forum=`, `notes?id=`, `/pdf?id=`, and the HTML forum pages all return 403 challenge pages to curl and to WebFetch. **Every OpenReview paper in this dossier is therefore ABSTRACT-ONLY and must stay UNVERIFIED.** This includes the two most consequential ones, `RUgiEJJ9Fo` and `INti5Xsbsq`.
6. **Keller Jordan's Muon blog: checked, nothing in lane.** https://kellerjordan.github.io/posts/muon/ — fetched and queried directly. It contains no fine-tuning experiment, no mismatch, no subspace, no basis discussion. Its only relevant line is an open question: "Is it possible that Muon works only for pretraining, and won't work for finetuning or reinforcement learning workloads?" **The lane's question is listed as unanswered on the canonical Muon writeup.**
7. **Not checked (coverage gaps I am declaring):** OpenAI research index (HTTP 403), Meta FAIR blog, AI2 blog, Alignment Forum (searched only indirectly), Google Scholar beyond the delegated sweep's 6 queries.
8. **Second-hand items I did NOT verify myself** and which are flagged inline: the LessWrong Evil Spectra post wording; the LessWrong "Adam optimizer causes privileged basis in transformer LM" post; the `zeroentropy.dev` optimizer-state quote; the Aalto MSc thesis snippet; the unresolved OpenReview rebuttal at forum `7ffJo4vtTY` that reportedly defines "privileged directions" as right singular vectors of W (**worth one manual browser look — it is the only lead that puts "privileged basis" in weight space rather than activation space**). Do not cite any of these without fetching them.
9. **Moonlight Table 6 numbers did not extract cleanly** from the HTML (column alignment ambiguous). Not quoted here.

## Queries that returned nothing (full list)

**arXiv API, exact-phrase / conjunctive — 0 in-lane results:**
- `abs:"optimizer mismatch" AND abs:"subspace"` → **0 entries**
- `all:"optimizer mismatch" AND all:"subspace"` → **0 entries**
- `abs:"optimizer mismatch" AND abs:"projection"` → 1 entry, `2506.19742` NeRF-based CBCT reconstruction (WRONG-OBJECT)
- `abs:"Adam-pretrained"` → **0 entries**
- `all:"stale second moment"` → **0 entries**
- `abs:"pretraining-finetuning mismatch" OR abs:"pretrain-finetune mismatch"` → **0 entries**
- `abs:"second moment" AND abs:"Muon" AND abs:"fine-tuning"` → **0 entries**
- `abs:"implicit bias" AND abs:"fine-tuning" AND abs:"subspace"` → **0 entries**
- `abs:"optimizer transfer"` → 30 entries, all optimal-control / astrodynamics / transfer-learning (WRONG-OBJECT)
- `abs:"switching optimizers"` → 19 entries, all switched-systems control (WRONG-OBJECT)
- `abs:"weight subspace" AND abs:"optimizer"` → 7 entries, none in lane
- `abs:"damage" AND abs:"optimizer" AND abs:"subspace"` → 8 entries, all unlearning / clustering / imaging
- `abs:"Shampoo" AND abs:"fine-tuning" AND abs:"forgetting"` → 1 entry (GRIT, §B) — **no Shampoo mismatch/forgetting paper exists**
- `abs:"SOAP" AND abs:"fine-tuning" AND abs:"pretrained"` → 1 entry, an interatomic-potential paper (WRONG-OBJECT) — **no SOAP mismatch paper exists**
- `abs:"preconditioner" AND abs:"forgetting"` → 3 entries, none in lane
- `abs:"optimizer" AND abs:"catastrophic forgetting" AND abs:"projection"` → 25 entries, all prior-task gradient-projection CL, no optimizer swap
- `abs:"orthogonalization" AND abs:"pretrained knowledge"` → 3 entries, all PEFT
- `abs:"optimizer" AND abs:"basis" AND abs:"fine-tuning"` → 25 entries, all PEFT/LoRA, none on mismatch
- `abs:"optimizer" AND abs:"activation" AND abs:"forgetting"` → 25 entries, only `2605.06654` in lane (already found)
- `all:"mismatch" AND all:"Muon" AND all:"projection"` → 2 entries, neither in lane
- `abs:"optimizer state reset"` → 3 entries, none on optimizer switching damage
- `abs:"privileged basis"` → 7 entries, none in weight space

**WebSearch — returned nothing in lane:**
- `resetting Adam second moment state fine-tuning damages pretrained model stale preconditioner warm start`
- `Adam second moment normalization prevents weights moving high energy activation directions weight delta avoids`
- `site:arxiv.org optimizer mismatch damage localized directions Adam never updated fine-tuning projection removes penalty`
- `constrain fine-tuning updates to subspace Adam already moved preconditioner-aware avoid pretrained knowledge loss` (returned only known CL/PEFT work)
- `"Pretraining Data Scale Reverses the AdamW-Muon Fine-Tuning Gap" arxiv` → **no arXiv version exists**
- `Shampoo SOAP fine-tuning pretrained LLM catastrophic forgetting compared AdamW optimizer choice retention` → no Shampoo/SOAP forgetting work
- `why fine-tuning with a different optimizer breaks pretrained model Keller Jordan Muon blog Moonshot Kimi optimizer mismatch`

**arXiv listing search — malformed (`Bad Request`), re-run via API in R4–R8:** the five long queries listed in Reported failures #1, plus `optimizer implicit bias catastrophic forgetting subspace`, `optimizer mismatch pretraining finetuning implicit bias forgetting`, `Muon fine-tuning pretrained model catastrophic forgetting spectral`, `same optimizer pretraining finetuning forgets less`, `Shampoo SOAP fine-tuning pretrained transformer forgetting AdamW`, `preconditioner mismatch fine-tuning pretrained model`, `subspace trap width expansion` (**0 results — confirms no arXiv version of `RUgiEJJ9Fo`**), `width expansion inherit capabilities optimizer isotropic subspace` (0 results).

**Delegated OpenReview sweep — returned nothing in lane (14 of 31):** `switching optimizers pretrained model forgetting` · `spectral norm update projection continual learning LLM` · `preconditioner mismatch fine-tuning` · `second moment adaptive optimizer subspace weight update` · `Shampoo SOAP fine-tuning forgetting pretrained` · `fine-tuning damages singular directions pretrained weights optimizer` · `which weight directions change during fine-tuning optimizer comparison` · `optimizer transfer continued pretraining different optimizer catastrophic forgetting` · `isotropic anisotropic update pretrained weight directions damage` · `optimizer-aware adaptation legacy checkpoint second-order optimizer` · `null space projection fine-tuning large language model preserve general ability` · `Adam to SGD switch fine-tuning generalization gap weight space` · `GaLore gradient low-rank projection fine-tuning forgetting subspace` · `restrict updates to orthogonal complement dominant singular subspace fine-tuning preserve` · `steepest descent norm choice fine-tuning pretrained model damage localize` · `optimizer state transfer warm start fine-tuning pretrained checkpoint second moment reuse` · `spectral condition number weight matrices fine-tuning optimizer induced damage knowledge` · `constrain optimizer update subspace preserve pretrained knowledge forgetting` (**0**) · `spectral regularization fine-tuning singular value spectrum optimizer mismatch` (**0**) · `high-pass spectral filter optimizer update fine-tuning` (**0**) · `orthogonalized update destroys pretrained spectrum top singular directions` (**0**).

**Delegated blog/GitHub sweep — checked, nothing in lane:** Keller Jordan Muon post · Jeremy Bernstein "Deriving Muon" (https://jeremybernste.in/writing/deriving-muon) · MoonshotAI/Moonlight README · all 67 KellerJordan/Muon issues (only #25 on-topic, an anecdotal LoRA report with no analysis) · all 356 KellerJordan/modded-nanogpt issue titles (pretraining speedruns only) · all 46 MoonshotAI/Moonlight issues · Anthropic research index · Google DeepMind blog · Google Scholar query `thesis "optimizer mismatch" OR "pretraining-finetuning mismatch" Muon Adam weight subspace` (**zero results**).
