### LANE 3 — S3: RL vs SFT delta geometry relative to the sink

**Claim to kill (verbatim):** *No published work (a) compares RL and SFT weight deltas in the same high-activation-energy / consensus-avoided basis, (b) attributes the RL geometry to optimizer normalization rather than to the RL objective, or (c) uses an energy- or spectrum-matched null.*

**VERDICT: NARROWED** — element (a) is dead outright; (b) and (c) survive only in a much tighter form.

**Sharpened claim (each qualifier names the paper it excludes):**

> No published work compares RL and SFT weight deltas **in a basis defined by layer-input activation energy** *(excludes arXiv:2606.07082 and arXiv:2511.08567, which use a weight-magnitude-after-rank-k-SVD "principal weights" basis with no activation statistic anywhere in the paper)*, **for on-policy RL** *(excludes arXiv:2605.16600, which does use an attention-input-activation basis and an eigenvalue-mass-relative diagnostic, but only for SFT / DPO / ORPO deltas — it contains no RLVR, GRPO or PPO)*, **against an energy- or spectrum-matched null** *(excludes every paper in the lane: all use a density/size-matched random mask, α = mask density, or a norm-matched random direction)*, **and attributes the resulting directional avoidance to Adam's per-coordinate second-moment normalization by optimizer swap** *(excludes arXiv:2602.07729, which swaps Adam→SGD in RLVR but measures only ℓ0 sparsity and effective rank, never position in any basis; and excludes arXiv:2602.03839, which states the v_t-suppression mechanism but only as a BF16-visibility condition, with no basis, no SFT arm and no null)*.

**SCOOP status:** No scoop. SCOOP was defined as (a) with (b) or (c). The papers that hit (a) — 2606.07082, 2511.08567 — hit neither (b) nor (c): both attribute the geometry to the **RL objective** (a KL leash / objective-induced update covariance), explicitly *not* to the optimizer, and both use a density-matched random-mask null. The one paper that comes closest to (a)+(c) simultaneously, arXiv:2605.16600, is a **known prior already listed in the brief**, covers no on-policy RL, and attributes the geometry to gradient outer-product anisotropy rather than optimizer normalization.

**Two live threats that are not scoops but bear on the lane's mechanism:**
1. **arXiv:2602.07729 §3, Fig. 2** reports that Adam's second-moment spread is **22× larger in SFT than in RLVR**. If √v is near-uniform across coordinates in RL, Adam's normalization is closer to a global rescale there, which would *weaken* the sink mechanism specifically in RL. Our own RL-vs-SFT contrast must survive this. (Note the object difference: their statistic is a coordinate-wise histogram of √v over all parameters, not a projection onto an activation-energy basis; a narrow scalar histogram does not by itself preclude systematic directional structure. But it is a named prediction we now have to beat.)
2. **arXiv:2509.04259 (RL's Razor), Table 1** already ran a weight-space bake-off against forgetting and reported that sparsity and rank of weight change are **not predictive** ("N/A"), and that Fisher-weighted L2 reaches only 0.58 vs forward-KL's 0.96. Any RL-vs-SFT claim we make in weight space has to explain why that bake-off missed it.

**Closest paper:** **arXiv:2606.07082 — "On the Geometry of On-Policy Distillation."** The single sentence that makes it closest (§3.2, "Update localization"):

> "Conditioned on bf16-visible updates, global update density decreases from SFT to OPD to RLVR: 92.73%, 46.28%, and 27.76%. Principal-mask overlap also decreases monotonically, placing OPD and RLVR below the 30% random baseline."

This is the only paper that places SFT, OPD and RLVR deltas in **one shared basis, from one shared anchor checkpoint, under one shared overlap statistic, against one shared null** — i.e. it does exactly the RL-vs-SFT contrast this lane proposed, in a weight-spectral basis and against a density-matched null.

**Rounds run: 7 · Queries run: 54 (plus 4 mandatory "cited by" sweeps) · New in-lane papers per round: [20, 0, 4, 2, 0, 0, 0]**
(Rounds 5, 6 and 7 each ran ≥5 queries and returned no new in-lane paper — three consecutive dry rounds, one more than required. Round-2 and round-5 finds were all WRONG-OBJECT and are counted as zero.)

---

#### 1. On the Geometry of On-Policy Distillation — arXiv:2606.07082 · preprint (v3) · **NEAR-MISS**
**Missing:** (b) — attributes geometry to the objective, not the optimizer; (c) — density-matched null only. Basis is weight-SVD, not activation energy.

Problem the paper solves: where on-policy distillation (OPD) sits in parameter space relative to SFT and RLVR, and whether OPD is merely an interpolation between them.

What it measures: **Object** — ΔW = W_trained − W_anchor for SFT, OPD and RLVR runs all initialised from one shared SFT anchor checkpoint (`iter_0005375`, Qwen3-8B). **Statistic** — bf16-aware update sparsity; principal-angle rotation of top-k singular subspaces; normalized spectral drift; and coordinate-mask overlap `Overlap(M⋆, M_upd) = |M⋆ ∩ M_upd| / |M_upd|` against `M_princ` (top-α by |W₀| after rank-r reconstruction, r=64, α=0.5) and `M_low`. **NULL USED** — density-matched random mask: "The random baseline is α, since each reference mask contains an α fraction of entries." **Held out** — no; checkpoint analysis. **Intervention** — yes, but on the *objective* (token thinning, off-policy rollouts, objective mixing), not on the optimizer.

Why it matters to the lane: it kills element (a) as written for the weight-spectral basis. It is the single closest published design to the lane's proposal. It does *not* touch (b) or (c): the word "activation" appears zero times, "isotropic" zero times, and Adam appears only in hyperparameter tables (Tables 3–5).

Verbatim quotes:
- §3.1, "Update–mask overlap": *"For M⋆ ∈ {M_princ, M_low}, we report Overlap(M⋆, M) = |M⋆ ∩ M| / |M|, with random baseline α. Sub-random overlap with M_princ indicates depletion from principal weights, while super-random overlap with M_low indicates concentration in low-magnitude regions."*
- §3.2, "Update sparsity": *"In the controlled Qwen3-8B comparison, SFT leaves only 8.1% of weights unchanged at bf16 precision, while RLVR leaves 77.2% unchanged. OPD lies between them at 51.6%."*
- §3.2, "Subspace rotation and spectral drift": *"SFT induces the largest rotation of the pretrained singular subspaces: in the representative layer, its principal angles rise above 10°. OPD shows smaller but nonzero rotation, with representative-layer angles around 1°, while RLVR exhibits the smallest rotations below 0.5°. Spectral drift follows the same ordering: SFT is at the 10⁻³ level, OPD at the 10⁻⁴ level, and RLVR at the 10⁻⁵ level."*
- §3.2, "Update localization": *"Low-magnitude overlap shows a stronger separation: 31.88% for SFT, 53.59% for OPD, and 73.48% for RLVR (Figure 3). Across all three diagnostics, OPD follows the same off-principal direction as RLVR, but with weaker selectivity and larger visible support."*
- §5, mechanism (attribution is to the objective): *"Thus, weakening the OPD term can change the dominant covariance geometry, explaining why objective mixing, unlike token thinning or rollout changes, breaks the OPD-like rank trajectory. Implication. Subspace locking is objective-sensitive rather than runtime-induced."*

Verification: **FULL-TEXT** (arxiv.org/html/2606.07082v3).

---

#### 2. The Path Not Taken: RLVR Provably Learns Off the Principals — arXiv:2511.08567 · NeurIPS 2025 ER Workshop Spotlight (OpenReview N75EWQQnb3); also under review as "Why RL Updates Look Sparse: An Implicit Compass Drives Optimization Bias" (OpenReview Q4mF4tLGbf) · **NEAR-MISS**
**Missing:** (b) — attributes to the RL objective + pretrained geometry + bf16 precision, and never once names Adam as a cause; (c) — density-matched null. Basis is weight-SVD, not activation energy.

Problem the paper solves: why RLVR appears to modify only a small fraction of parameters, and where those modifications land.

What it measures: **Object** — coordinate mask M of nonzero ΔW entries from RLVR runs (DAPO/GRPO on DS-Qwen-1.5B, Llama-3.2-3B, Qwen3-8B-Base, Mistral-Small-24B). **Statistic** — cross-run Jaccard overlap of update masks; consensus ratio; principal-angle rotation and normalized spectral shift NSS; overlap of M with M_princ and M_low. **NULL USED** — density-matched random mask ("random guess baseline overlap ratio as the density of M∙ itself, i.e., α"; Table 2 also reports a "Random Baseline" column for Jaccard). **Held out** — no. **Intervention** — yes, and it is a *geometry* intervention (function-preserving V/O rotation + head shuffle), not an optimizer intervention.

Why it matters to the lane: this is the paper the lane exists to be distinguished from. Sign check: it reports **sub-random overlap with principal weights** — i.e. *avoidance*, the same sign as the sink — but the basis is the top-α magnitude entries of the rank-k SVD reconstruction of W₀ (a weight-energy object), and the null is density-matched. Critical for element (b): the string **"activation" appears zero times** in the full text, **"second moment" zero times**, **"covariance" zero times**, and the four occurrences of "Adam" are three bibliography entries plus one line in Appendix C.1 stating AdamW was the optimizer used. Their causal story runs the opposite way to ours — Gate I is the on-policy RL objective's KL leash.

Verbatim quotes:
- Abstract: *"We mechanistically explain these dynamics with a Three-Gate Theory: Gate I (KL Anchor) imposes a KL-constrained update; Gate II (Model Geometry) steers steps off principal directions into low-curvature, spectrum-preserving subspaces; Gate III (Precision) hides micro-updates in non-preferred regions, making the off-principal bias appear as sparsity."*
- §4.2, "Principal weights as a proxy for high-curvature directions": *"The principal mask, M_princ^(k) = Top_α(s_ij^(k)), is defined as the top-α fraction of weights with the highest score, s_ij^(k) = |W₀^(k)(i,j)|, where W₀^k is the rank-k SVD reconstruction of W₀."*
- §4.2, "Metrics": *"…with a random guess baseline overlap ratio as the density of M∙ itself, i.e., α."*
- §4.2, "Our findings": *"RL updates exhibit a sub-random overlap with principal weights, indicating a strong tendency to avoid them. Conversely, the updates show a super-random overlap with low-magnitude weights due to their low resistance to micro-updates."*
- §1, "Mechanistic explanation" (the only place "high-energy" appears — and it is weight energy, sourced to a rank-k SVD): *"(ii) RLVR avoids principal weights—the high-energy directions indicated by rank-k SVD reconstructions—whereas parameter-efficient SFT targets them (Liu et al. 2025c)."*  **Note:** the SFT half of this micro-level claim is *cited*, not measured by them; their own SFT arm is the macro-level spectral comparison in §4.1.
- Appendix C.1: *"The actor is optimized with AdamW (Loshchilov & Hutter 2017) (constant learning rate 1×10⁻⁶, β₁=0.9, β₂=0.999)."*

Verification: **FULL-TEXT** (arxiv.org/html/2511.08567v1). OpenReview Q4mF4tLGbf verified via api2.openreview.net search (a reviewer summary quotes the Three-Gate structure verbatim; reviewer leans "weak reject"). Both OpenReview records are the same work as the arXiv paper — not a separate result.

---

#### 3. Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs — arXiv:2602.07729 · preprint (v2, 24 Feb 2026) · **NEAR-MISS** *(known prior — listed in the brief)*
**Missing:** (a) — no shared-basis RL-vs-SFT delta comparison; (c) — no null of any kind. It **does** hit (b), but only for the *sparsity/rank* statistic, never for position in a basis.

Problem the paper solves: whether AdamW's momentum and adaptive learning rate are necessary for RLVR, and what SGD does to the update instead.

What it measures: **Object** — ΔW = θ¹ − θ⁰ over a full RLVR run, under AdamW / RMSProp / SGD / SGD+momentum. **Statistic** — update sparsity (ℓ0 with 10⁻⁵ threshold), effective rank (singular values explaining 99% of spectral energy), and the distribution of Adam's √v across parameters. **NULL USED** — **none**; all comparisons are direct optimizer-vs-optimizer. **Held out** — accuracy on math/coding benchmarks. **Intervention** — yes, the optimizer swap itself (AdamW → RMSProp → SGD+m → SGD), which is exactly our intervention, applied to a different statistic.

Why it matters to the lane: it is the only paper that runs the Adam→SGD swap inside RL and reasons from the second moment. But its dependent variable is coordinate *count* and *rank*, not direction relative to any basis, and its SIGN on RL is a threat to us: it argues the second moment is *less* load-bearing in RL than in SFT. "principal" appears twice, "activation" once, "energy" once (as spectral energy of ΔW), "matched" zero, "null" zero.

Verbatim quotes:
- §7, "The absence of adaptive learning rates": *"AdamW adapts the learning rate for each parameter by normalizing updates with an exponential moving average of squared gradients, increasing the effective step size for parameters with historically small gradients and decreasing it for those with larger ones. We conjecture that this effectively amplifies updates with small magnitudes that would otherwise be suppressed by floating-point rounding. This conjecture is further supported by the results in Table 4: both SGD and SGD with momentum, which lack adaptive learning rates, produce highly sparse updates; AdamW and RMSProp, both using adaptive learning rates, induce substantially denser updates."*
- §5, "SGD induces sparser updates than AdamW": *"For example, in the Qwen-3-8B model, AdamW updates approximately 10% of model parameters (corresponding to 90% sparsity), whereas SGD updates only 0.01% of parameters (99.99% sparsity)."*
- §3, "Adaptive Learning rate might not be required" (**the direct RL-vs-SFT optimizer-state contrast, and the threat**): *"As shown in Figure 2, SFT exhibits approximately 22× higher standard deviation in √v compared to RLVR (σ_SFT = 5.11×10⁻⁶ vs. σ_RL = 2.29×10⁻⁷). This difference suggests that the second-moment, central to AdamW's adaptive learning rates may be far less load-bearing in RLVR than in SFT, motivating us to ablate it later in §4.2."*
- §5, effective-rank definition: *"…we perform singular value decomposition (SVD) and compute the number of singular values required to explain 99% of the spectral energy, defined as the sum of squared singular values."*

Verification: **FULL-TEXT** (arxiv.org/html/2602.07729v2).

---

#### 4. Where Pretraining writes and Alignment reads: the asymmetry of Transformer weight space — arXiv:2605.16600 · preprint (v1, 15 May 2026) · **NEAR-MISS** *(known prior — listed in the brief)*
**Missing:** on-policy RL entirely (RLVR / GRPO / PPO / RLHF all appear **zero** times; the "alignment" arm is SFT / DPO / ORPO); and (b) — attributes the geometry to gradient outer-product anisotropy, an explicitly *objective-agnostic* input-covariance effect, with **zero** mentions of Adam, SGD or the second moment.

Problem the paper solves: where in weight space alignment accumulates relative to pretraining, and why.

What it measures: **Object** — ΔW = W_aligned − W_base, and ΔW = W_DPO − W_SFT when isolating the second stage of a two-stage pipeline, across Llama-3.2-3B, Llama-3-8B, Llama-3.1-8B/Tülu, OLMo-2-7B, Qwen2.5-3B/7B, Mistral-7B, with SFT / DPO / ORPO arms. **Statistic** — relative subspace fraction, RSF(W, Π) = [tr(Wᵀ Π_L W) + tr(W Π_R Wᵀ)] / ‖W‖²_F, with Π the projector onto the top-k **attention-input activation** subspace (read pathway) or the unembedding prediction subspace (write pathway); plus a per-direction eigenvalue-mass diagnostic. **NULL USED** — **isotropic** (RSF ≈ 1 under isotropy), plus "matched random or bottom-spectrum directions" for the rank-1 causal edit. **Intervention** — yes, a closed-form rank-1 commitment edit with matched direction controls.

Why it matters to the lane: this is the closest published work to elements (a)+(c) **simultaneously**, and it is the reason the lane's claim must be narrowed to *on-policy* RL. It compares SFT against DPO/ORPO deltas in the same attention-input-activation principal basis (Table 2 reports per-method RSF: e.g. SFT 1.02 vs DPO 1.25 on the Llama-3B group), and it already performs the energy-normalized reading that resolves this lane's central trap — reporting **anti-alignment once eigenvalue mass is accounted for**, while the isotropic-null RSF still reads as elevated.

Verbatim quotes:
- Abstract: *"Alignment deltas concentrate in the read pathway (W_Q, W_K), along principal directions of attention-input activations, while remaining near-isotropic in the write pathway (W_O, W₂) relative to the prediction subspace."*
- §1 (the trap-resolving sentence): *"Alignment deltas show elevated read-pathway RSF (W_Q, W_K) in the principal subspace of attention-input activations relative to an isotropic null. A finer per-direction diagnostic shows that this elevation is not covariance-proportional: alignment deltas are anti-aligned with the top activation PCs relative to their eigenvalue mass, with above-null RSF surviving because activation covariance is highly spiked."*
- §1, attribution (objective-agnostic, gradient-side, **not** optimizer): *"A weight update is a sum of rank-one outer products, δ_t a_tᵀ, so the accumulated delta inherits directional structure from whichever side of the outer product has spectrally concentrated covariance. … because activation covariance is spiked in trained transformers, read-pathway deltas concentrate under many objectives."*
- §B, model set: *"Alignment deltas are computed as ΔW = W_aligned − W_base for single-stage alignment, and as ΔW = W_DPO − W_SFT when we isolate the second stage of a two-stage pipeline."*

Verification: **FULL-TEXT** (arxiv.org/html/2605.16600v1).

---

#### 5. Dense Supervision, Sparse Updates: On the Sparsity and Geometry of On-Policy Distillation — arXiv:2606.13657 · preprint (v2) · **NEAR-MISS**
**Missing:** (b) — it inspects AdamW optimizer state and runs an AdamW-vs-SGD arm, but concludes only about *performance*, never attributing the off-principal geometry to normalization; (c) — density-matched null. Its SFT arm is thin (SFT appears 12 times vs OPD/RLVR throughout).

Problem the paper solves: whether on-policy distillation, which uses dense teacher supervision, still produces on-policy-style weight-space signatures.

What it measures: **Object** — ΔW = W_trained − W_src across LLM and VLM pairs (DeepScaleR RLVR, JustRL RLVR, DS-Qwen OPD, Qwen2.5-VL). **Statistic** — relative delta norm r(W) = ‖ΔW‖_F / ‖W_src‖_F, coordinate support at |Δ| > 10⁻⁵, top-k Frobenius energy / stable rank / numerical rank of ΔW, and overlap of the visible support with the source's principal structure. **NULL USED** — **density-matched random masks**. **Held out** — AIME24/AIME25 validation accuracy, Geo3K. **Intervention** — yes, two: subnetwork-masked retraining, and an AdamW-vs-SGD optimizer swap.

Why it matters to the lane: it is the only paper besides 2602.07729 that touches Adam's second moment in an on-policy setting — and it reads the evidence in the opposite direction to our hypothesis, concluding the coordinate-wise scaling is *useful*. Note "activation" appears zero times; its 39 uses of "energy" all mean Frobenius/spectral energy of ΔW, not activation energy.

Verbatim quotes:
- §1: *"The mask discovered from the full OPD run recovers nearly the same reasoning performance as full training, while density-matched random masks generally perform worse. Second, we compare AdamW and SGD under the same OPD setting and inspect AdamW optimizer states. SGD lags behind AdamW, suggesting that sparse final-update support does not by itself make adaptive coordinate-wise scaling unnecessary."*
- §1: *"This points to the on-policy data distribution, not reward sparsity alone, as a major determinant of post-training update geometry."*
- Optimizer-state analysis (Fig. 6 discussion): *"More importantly, the second-moment coefficient of variation remains large, averaging 4.85, suggesting that AdamW's coordinate-wise scaling is still useful for OPD."*
- Abstract: *"Their visible supports avoid coordinates emphasized by the source's principal structure and favor low-magnitude source coordinates, while the source singular-value spectra change little."*

Verification: **FULL-TEXT** (arxiv.org/html/2606.13657v2).

---

#### 6. Understanding and Exploiting Weight Update Sparsity for Communication-Efficient Distributed RL (PULSE) — arXiv:2602.03839 · preprint · **NEAR-MISS**
**Missing:** (a) — SFT appears **zero** times; (c) — no null; and no basis of any kind ("principal" ×1, "activation" ×1, "energy" ×0). It states the v_t-suppression mechanism more explicitly than any other paper found, then **demotes it**.

Problem the paper solves: cutting weight- and gradient-synchronization bandwidth in distributed RL post-training by transmitting only updates that survive the BF16 cast.

What it measures: **Object** — per-step Adam updates and their BF16 visibility. **Statistic** — fraction of updates absorbed by BF16 rounding (|Δw| < |w|/256); analytic bounds on |m̂_t|/√v̂_t. **NULL USED** — none. **Intervention** — algorithmic (PULSESync / PULSELoCo), not scientific.

Why it matters to the lane: Appendix A.5 Condition 5 is, as far as this sweep found, the closest published statement of the sink's causal step — large past gradients inflate v_t and suppress subsequent motion. But it is framed per-coordinate and for *visibility*, it has no SFT arm, no basis, and no null, and the paper's own summary ranks the second moment **below** weight magnitude and learning rate.

Verbatim quotes:
- Abstract: *"We explain this sparsity by showing that, at typical RL post-training learning rates, Adam updates often fall below the local BF16 rounding threshold."*
- Appendix A.5, "Condition 5: High β₂ (slow second moment decay)": *"With high β₂ (e.g., 0.999), the second moment v_t decays very slowly. A parameter that experienced large gradients in the past will have an inflated v_t, suppressing future updates even if current gradients are moderate."*
- Appendix A.5, "Summary" (the demotion): *"The dominant drivers of sparsity in RL fine-tuning are large weight magnitudes and small learning rates, which interact with BF16 precision…"*

Verification: **FULL-TEXT** (arxiv.org/html/2602.03839v1).

---

#### 7. Reinforcement Learning Finetunes Small Subnetworks in Large Language Models — arXiv:2505.11711 · NeurIPS 2025 · **NEAR-MISS**
**Missing:** any basis at all — "principal" ×0, "activation" ×0, "energy" ×0, "covariance" ×0, "Adam" ×0, "SGD" ×0, "matched" ×0; (b) attributes to on-policy data; (c) chance-level overlap only.

Problem the paper solves: establishing that RL modifies only a small subnetwork and that the subnetwork is consistent across seeds/data/algorithms.

What it measures: **Object** — the support of ΔW over full RL runs (PPO, DPO, SimPO, PRIME). **Statistic** — update sparsity and pairwise subnetwork overlap o₁/o₂. **NULL USED** — chance / "random baseline" overlap (density-matched). **Held out** — test accuracy after masked refinetuning. **Intervention** — masked retraining; ablations of KL regularization, gradient clipping, on- vs off-policy.

Why it matters to the lane: it is the source of the "RL updates are sparse" claim the lane must go beyond, and it is the paper whose sparsity result 2509.04259 later attributed to bfloat16. Its causal conjecture points at **data**, not optimizer — the (b) gap.

Verbatim quotes:
- Abstract: *"The subnetworks from different random seeds, training data, and even RL algorithms show substantially greater overlap than expected by chance."*
- Abstract: *"We conjecture that the this update sparsity can be primarily attributed to training on data that is near the policy distribution; techniques that encourage the policy to remain close to the pretrained model, such as the KL regularization and gradient clipping, have limited impact."*
- §on stress test: *"Despite changes in initialization, the resulting subnetworks show substantial overlap—well above the random baseline. For instance, varying the random seed yields overlaps of o₁ = 60.5% and o₂ = 60.6% … Even under a stress test, where the data, seed, and RL algorithm are all changed, we still observe notable overlaps of 59.1% and 33.2%."*

Verification: **FULL-TEXT** (arxiv.org/html/2505.11711v2).

---

#### 8. RL's Razor: Why Online Reinforcement Learning Forgets Less — arXiv:2509.04259 · ICLR 2026 · **NEAR-MISS (negative result against the lane)**
**Missing:** any basis ("principal" ×0, "energy" ×0, "weight space" as a phrase ×0); no null.

Problem the paper solves: what predicts forgetting under RL vs SFT.

What it measures: **Object** — fine-tuned vs base policy. **Statistic** — forward/reverse KL, TV, distribution-change L2, weight change under several norms, Fisher-weighted L2, spectral norm, sparsity and rank of weight change, activation change L1/L2 — each scored by predictive power for forgetting. **NULL USED** — none; it is a predictor bake-off. **Intervention** — algorithm and objective variation.

Why it matters to the lane: it is the strongest published *negative* on weight-space explanations of the RL/SFT difference, and it explicitly attributes 2505.11711's sparsity to bfloat16. Any lane-3 claim must clear this bar. Note its Fisher-weighted L2 is the nearest published thing to an energy-weighted weight-space statistic in an RL-vs-SFT comparison — and it scores 0.58.

Verbatim quotes:
- §1: *"Prior work has proposed candidates such as the magnitude of weight changes, sparsity of updates, or gradient rank. Across our experiments, however, none of these variables consistently aligned with the observed forgetting behavior (see Section 6)."*
- §6, "Sparsity and rank of updates": *"Motivated by Mukherjee et al. 2025, who argue that RL updates are sparse while SFT weight updates are dense, we explicitly tested this hypothesis. In our setting, however, we found that the reason for the observed sparse updates was the use of bfloat16 for model training."*
- Table 1: *"KL, forward 0.96 ± 0.01 | KL, reverse 0.93 ± 0.01 | TV 0.80 ± 0.01 | Distribution change, L2 0.56 ± 0.02 | Weight change, L1 0.34 ± 0.02 | Weight change, Fisher Weighted L2 0.58 ± 0.02 | Weight change, spectral norm 0.58 ± 0.02 | Sparsity of weight change N/A | Rank of weight change N/A | Activation change, L1 0.52 ± 0.02 | Activation change, L2 0.55 ± 0.02"* — caption: *"Predictive power of alternative variables compared to forward KL. None approaches the explanatory strength of forward KL divergence."*

Verification: **FULL-TEXT** (arxiv.org/html/2509.04259v1).

---

#### 9. The Multiple Ticket Hypothesis: Random Sparse Subnetworks Suffice for RLVR — arXiv:2602.01599 · preprint · **NEAR-MISS**
**Missing:** (a) no shared-basis RL/SFT comparison; (c) its control is a **density-matched random mask**, not energy-matched; (b) attributes to the implicit per-step KL constraint — the objective.

Why it matters to the lane: this is the closest published instance of the "the localization may be an artifact / a matched random control also works" argument that lane-3's query 7 was designed to find. Its verdict is that arbitrary sparse masks at matched sparsity succeed, which weakens privileged-subnetwork readings but says nothing about direction relative to an energy basis.

Verbatim quote (abstract): *"Moreover, different random masks show minimal overlap (≤0.005 Jaccard similarity) and yet all succeed, suggesting pretrained models contain many viable sparse subnetworks rather than one privileged set. We term this the Multiple Ticket Hypothesis. We explain this phenomenon through the implicit per-step KL constraint in RLVR, which restricts updates to a low-dimensional subspace, enabling arbitrary sparse masks to succeed."*

Verification: **ABSTRACT-ONLY** (Semantic Scholar record for arXiv:2602.01599). Tag not upgraded.

---

#### 10. Matching Accuracy, Different Geometry: Evolution Strategies vs GRPO in LLM Post-Training — arXiv:2604.01499 · preprint · **SIBLING**
Compares ES and GRPO deltas from one base under matched accuracy — the right *design* (matched performance, different optimizer/algorithm, compare geometry) applied to the wrong pair for this lane. **SFT ×0, activation ×0, energy ×0, Fisher ×0, Adam ×1.** Null is a **norm-matched random direction** evaluated on held-out tasks — a functional null, not an energy-matched one; "isotropic" ×16 refers to the ES search distribution.
Verbatim (§1): *"…showing how ES can accumulate large off-task movement on weakly informative directions while still making enough progress on the task to match gradient-based RL in downstream accuracy."*
Verbatim (§1, the null): *"…a random direction on held-out tasks, indicating that a substantial fraction of its displacement lies in task-irrelevant dimensions rather than in a sharply task-aligned subspace."*
Verification: **FULL-TEXT** (arxiv.org/html/2604.01499v1). Code: github.com/Bhoy1/ESvsGRPO.

---

#### 11. Weight-Space Geometry of Offline Reasoning Training — arXiv:2606.23740 · preprint · **SIBLING**
Six losses (SFT, RFT, DFT, RIFT, Offline GRPO, DPO) on identical rollouts from one base (Qwen3-4B), attention-only LoRA. Compares deltas **to each other** (cosine, principal angles, LMC, CKA) — not to a base-model energy basis. **Adam ×0, activation ×0, energy ×0, principal ×6, null ×1 (a logit-lens null, unrelated), random ×1 (LoRA init).**
Verbatim (abstract): *"(i) SFT, RFT, and RIFT have nearly colinear weight deltas (cosine ≥ 0.97, top-1 principal angle ~7° median over 144 modules) and comparable GSM8K accuracy (87–88%, n=1319; pairwise McNemar p ≥ 0.15)"*
Verbatim (limitations — a confound the authors flag themselves): *"DPO uses 10× smaller LR … so the update-norm and accuracy gaps reflect loss-function and optimizer choices jointly, and a learning-rate-matched DPO comparison is left for future work."*
Verification: **FULL-TEXT** (arxiv.org/html/2606.23740v1).

---

#### 12–24. Remaining in-lane papers, classified (compact)

| # | Paper | ID / venue | Tag | One-line reason |
|---|---|---|---|---|
| 12 | Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting | arXiv:2510.18874 (v3) · OpenReview kJKnP1aiGS | **SIBLING** | RL-vs-SFT forgetting attributed to mode-seeking / on-policy data; behavioral, no weight-delta basis. ABSTRACT-ONLY. |
| 13 | Reinforcement Learning Fine-Tunes a Sparse Subnetwork in Large Language Models | arXiv:2507.17107 | **SIBLING** | Distinct paper from 2505.11711 with the same finding (5–30% of weights, overlap above chance); no basis, no energy null. ABSTRACT-ONLY. |
| 14 | Sparsity Curse: Understanding RLVR Model Parameter Space from Model Merging | arXiv:2606.18521 | **SIBLING** | Builds on off-principal RLVR sparsity to study merging; attributes to RL stochasticity, no null, no activation basis. ABSTRACT-ONLY. |
| 15 | SFT Conflicts, RL Coexists | arXiv:2608.03573 | **SIBLING** | RL updates near-orthogonal across tasks; attributed to **advantage normalization + on-policy optimization** (objective-side), not Adam; no energy basis. ABSTRACT-ONLY. |
| 16 | SparseRL-Sync: Lossless Weight Synchronization with ~100× Less Communication | arXiv:2605.07330 | **SIBLING** | Measures ~99.3–99.4% per-step sparsity and reproduces the Three-Gate framework as its explanation; SFT ×0, activation ×0, energy ×0, matched ×0. FULL-TEXT. |
| 17 | ISO: An RLVR-Native Optimization Stack | arXiv:2607.19331 | **SIBLING** | Turns "RLVR reuses base spectra" into a fixed-spectrum optimizer; engineering follow-on to 2511.08567, no null, no SFT-basis contrast. ABSTRACT-ONLY. |
| 18 | GeoRA: Geometry-Aware Low-Rank Adaptation for RLVR | arXiv:2601.09361 (ACL) | **SIBLING** | Exploits the anisotropic RL update subspace for adapter init; method paper, no null. ABSTRACT-ONLY. |
| 19 | You Only Need Minimal RLVR Training (RELEX) / Linear Dynamics in RLVR / Implicit Reward Overfitting | arXiv:2605.21468 / 2601.04537 / 2605.06523 | **SIBLING** | Rank-1 and linear-trajectory structure of RLVR deltas; no SFT-in-shared-basis arm, no energy null. ABSTRACT-ONLY. |
| 20 | Learning to Reason in 13 Parameters | arXiv:2602.04118 | **SIBLING** | RL reaches target accuracy with 100–1000× smaller updates than SFT — a *step-size* contrast, the lane's "small effective step" hypothesis, but no basis and no null. ABSTRACT-ONLY. |
| 21 | Preference Tuning as Spectral Update Reorganization | arXiv:2607.20438 | **SIBLING** | Head/tail spectral structure **of the update itself**, not its position relative to base high-energy directions. ABSTRACT-ONLY. |
| 22 | Mechanism-Guided Selective Unlearning for RLVR-Induced Reasoning (MAST) | arXiv:2606.19222 | **SIBLING** | Ranks tensors by "off-principal energy" for unlearning — an application of 2511.08567, not an independent measurement. ABSTRACT-ONLY. |
| 23 | RL Fine-Tuning Heals OOD Forgetting in SFT | arXiv:2509.12235 | **SIBLING** | Spectral analysis of SFT→RL: rotation of singular vectors with stable singular values; no mask/energy null, no optimizer attribution. ABSTRACT-ONLY. |
| 24 | Rotation-Preserving Supervised Fine-Tuning / Knowledge is Not Enough (PaST) / Geometry-Preserving Orthonormal Init | arXiv:2605.10973 / 2601.11258 / 2606.31813 | **SIBLING** | Methods built on "SFT rotates principal subspaces, RL does not"; PaST reports SFT and RL updates are "nearly orthogonal". ABSTRACT-ONLY. |

---

#### WRONG-OBJECT (recorded, one line each)

- **arXiv:2603.17771 — "Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers"** — uses the term **"gradient sink" 25 times**, but it means *token-position gradient concentration* induced by attention sinks under causal masking; RLVR ×0, SFT ×0, "weight update" ×0, "principal" ×0. **The house term is already taken in the literature with a different meaning — do not use it unqualified in a paper.**
- arXiv:2501.17161 — "SFT Memorizes, RL Generalizes" — behavioral generalization (GeneralPoints, V-IRL); no weight-space object.
- OpenReview N2lMNqJsBw — "RL Squeezes, SFT Expands" (ICLR 2026 Poster; **no arXiv ID found**) — reasoning-trajectory and reasoning-graph topology, not weight space.
- arXiv:2603.22117 — "On the Direction of RLVR Updates for LLM Reasoning" — "direction" means the sign of token-level Δlog p, not a weight-space direction.
- arXiv:2605.28860 — "Mechanistic origins of catastrophic forgetting: why RL preserves circuits better than SFT?" — attention-head circuit masks; Adam ×0, principal ×0, random ×0.
- arXiv:2603.03099 — "Why Adam Can Beat SGD: Second-Moment Normalization Yields Sharper Tails" — pure convergence theory; no deltas, no basis, no RL/SFT.
- arXiv:2602.19111 (Astra, activation-space tail-eigenvector LoRA) and arXiv:2606.31092 (Fora, input-activation-covariance capability preservation) — do use an activation-covariance basis, but contain **zero** RLVR/GRPO/SFT delta comparison; out of lane 3.
- arXiv:2603.13985 — "Supervised Fine-Tuning versus Reinforcement Learning: A Study of Post-Training Methods" — a survey; "weight delta" ×0, "principal" ×0.
- arXiv:2606.13276 — "Different Layers, Different Manifolds" — Manifold Muon pretraining; RLVR ×0, SFT ×0.
- arXiv:2602.09689 — "Model soups need only one ingredient" — "high-energy directions" means the update's own top singular directions in CLIP souping; RLVR ×0, SFT ×0, activation ×0.
- arXiv:2605.05683 (Spectral Lens) and arXiv:2606.09658 (Muon Learns More Robust Features) — optimizer/spectra diagnostics with SFT ×0/×1 and "weight delta" ×0.
- arXiv:2603.22446 — "Sparse but Critical" — token-level distributional shift, not weight space.
- arXiv:2606.14388 — "A Low-Rank Subspace Analysis of LLM Interventions" — behavior subspaces in *activation* space for steering side-effects, not fine-tuning deltas.
- arXiv:2607.23711 — "The Intruder Threshold: A Spectral Law for LoRA Fine-Tuning" — LoRA intruder dimensions; no RL arm.
- arXiv:2605.12207 — "Not How Many, But Which: Parameter Placement in LoRA" — uses **size-matched** random masks (density-matched again); LoRA placement, no RL/SFT delta contrast.
- arXiv:2605.19282 (Pion/Muon for VLA+RLVR), arXiv:2605.12492, arXiv:2604.04231 (Subspace Control), arXiv:2608.07786 (spectral lineage fingerprints), arXiv:2605.28819 (PEFT-Arena), arXiv:2512.23165, arXiv:2605.07366, arXiv:2605.00610, arXiv:2607.01763, arXiv:2607.18532, arXiv:2607.22676, arXiv:2602.12395, arXiv:2605.22675, arXiv:2606.04272, arXiv:2608.00220, arXiv:2607.04364, arXiv:2602.11717, arXiv:2606.02437, arXiv:2605.14967, arXiv:2604.06628, arXiv:2602.01058, arXiv:2605.08666, arXiv:2605.05365 — screened from the citation sweeps; all are optimizer/PEFT/merging/behavioral work with no RL-vs-SFT delta comparison in a high-energy basis and no energy-matched null.

---

#### Anchor-ID verification log (all resolved with matching titles)

Batch-checked via `curl -sL "https://export.arxiv.org/api/query?id_list=…"`:

| Given | Resolves to | Status |
|---|---|---|
| 2405.16002 | Does SGD really happen in tiny subspaces? (v3) | ✓ |
| 2602.07729 | Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs (v2) | ✓ |
| 2605.16600 | Where Pretraining writes and Alignment reads: the asymmetry of Transformer weight space (v1) | ✓ |
| 2605.10468 | Can Muon Fine-tune Adam-Pretrained Models? (v1) | ✓ |
| 2605.09608 | Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training (v1) | ✓ |
| 2512.05117 | The Universal Weight Subspace Hypothesis (v2) | ✓ |
| 2606.18024 | Catastrophic Forgetting is Low-Rank: A Function-Space Theory for Continual Adaptation (v1) | ✓ |
| *The Path Not Taken* — **ID was not supplied; located and verified** | **arXiv:2511.08567v1**, "The Path Not Taken: RLVR Provably Learns Off the Principals" | ✓ **corrected/supplied** |
| ~2505.11711 (to verify) | 2505.11711v2, "Reinforcement Learning Finetunes Small Subnetworks in Large Language Models" | ✓ **verified as given** |
| *RL's Razor* — ID not supplied | **arXiv:2509.04259v1**, "RL's Razor: Why Online **Reinforcement** Learning Forgets Less" — note the brief's title said "Online RL"; the paper says "Online Reinforcement Learning" | ✓ **supplied + title corrected** |
| *Retaining by Doing* — ID not supplied | **arXiv:2510.18874v3**, "Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting" | ✓ **supplied** |
| *SFT Memorizes, RL Generalizes* — ID not supplied | **arXiv:2501.17161v2**, "SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training" | ✓ **supplied** |

OpenReview-only records (no arXiv ID asserted):
- **OpenReview N2lMNqJsBw** — "RL Squeezes, SFT Expands: A Comparative Study of Reasoning LLMs", ICLR 2026 Poster. **No arXiv ID found for this title in any search.**
- **OpenReview Q4mF4tLGbf** — "Why RL Updates Look Sparse: An Implicit Compass Drives Optimization Bias" — under-review retitling of arXiv:2511.08567; reviewer leans weak reject. Not an independent paper.
- **OpenReview N75EWQQnb3** — "The Path Not Taken: RLVR Provably Learns Off the Principals", NeurIPS 2025 ER Workshop Spotlight. Same work as arXiv:2511.08567.

---

## Reported failures

1. **`WebFetch` on openreview.net forum pages fails** — returns only a browser-verification interstitial ("Challenge verification required"). Worked around with `api2.openreview.net/notes/search`, which returns note content. `openreview.net/pdf?id=…` also returns HTML (a challenge page), not a PDF — the "RL Squeezes, SFT Expands" PDF could not be read; its abstract came from the OpenReview search API instead, so that record is **ABSTRACT-ONLY**.
2. **`api2.openreview.net` rate-limits at 20 requests / 25 s** (HTTP 429, `RateLimitError`). Truncated the planned per-forum title enumeration for ~30 candidate forum IDs recovered from OpenReview keyword search; those forums were instead covered by Google-restricted-to-openreview.net searches. **Residual risk:** a small number of OpenReview-only submissions matching in-lane keywords were seen only as forum IDs, never as titles. Named specifically: forums `8hkf29PXCn`, `CHsdtzCip6`, `Cy8Qa4gAst`, `DZjbL9BuHs`, `hUii0ju5aA`, `qFDju6ahkk`, `xc6uGzNNVe` (from "RLVR weight update principal directions SFT"), and `4ihkxIeTFH`, `Mlo2kM11ZB`, `WsIDPBcnCN`, `biAqUbAuG7`, `dHxM51W120`, `iBExhaU3Lc`, `jj7b3p5kLY`, `ll6bxOyKf0`, `rzvVm0LsyK` (from "reinforcement learning weight delta geometry optimizer Adam sparsity"). This is the single largest gap in this sweep.
3. **`export.arxiv.org/api/query` intermittently returns 0 bytes** under burst load (silent, not an HTTP error) — several batch metadata calls returned empty and had to be re-issued or replaced by Semantic Scholar's `/paper/batch`.
4. **Semantic Scholar API rate-limits (HTTP 429)** on unauthenticated use; two `/paper/search` keyword queries in round 7 and one `/paper/batch` in round 3 returned `{"message":"Too Many Requests"}`. The batch call was retried successfully against arXiv `/abs/` pages; the two `/paper/search` queries were **not** recovered.
5. **WebSearch budget exhausted at 200/200 calls** partway through round 6. Rounds 6–7 were completed with arXiv API structured/full-text queries and Semantic Scholar instead. Two planned round-6 queries were never run: *"second moment distribution comparison SFT versus RL Adam sqrt v spread coordinate effective step size"* and *"vision language action model RL fine-tuning weight delta principal directions SFT comparison spectral robotics 2026"*. The first is partially covered by having read §3 of arXiv:2602.07729 directly; the second (VLA/robotics RL delta geometry) is **uncovered** — a second residual gap.
6. **Google Scholar was never queried directly** (no tool access that reaches it); workshop/thesis coverage came only via general web search and OpenReview. Theses are therefore under-covered.
7. **Lab blogs**: only the Thinking Machines on-policy-distillation post surfaced as in-scope, and it is a methods explainer, not a weight-space analysis. No Anthropic, OpenAI, GDM, Meta FAIR, AI2, Physical Intelligence, Moonshot, Alignment Forum, LessWrong or transformer-circuits.pub post matching the lane was found. Given #5, blog coverage is thinner than intended.
8. **GitHub** yielded only code repos attached to papers already found (`SagnikMukherjee/sparsity_in_rl`, `GaryStack/Parallel-RL`, `Bhoy1/ESvsGRPO`, `Miaow-Lab/RLVR-Linearity`, `Richard-ZZZ/geometry-preserving-orthonormal-init-rlvr`, `jinhangzhan/RPSFT`, `chrisliu298/awesome-on-policy-distillation`). No standalone unpublished analysis found.

## Queries that returned nothing

**arXiv full-text / abstract searches returning 0 entries** (`export.arxiv.org/api/query`, sorted by submittedDate descending):
- `all:"energy-matched" AND all:"weight update"` → **0 entries**
- `all:"spectrum-matched" AND all:"null"` → 1 entry, `1803.08505` *String dynamics in NS5-F1-P geometries* (hep-th; unrelated) → **0 in-lane**
- `abs:"activation covariance" AND abs:"reinforcement"` → **0 entries**
- `abs:"weight update" AND abs:"SFT" AND abs:"RL" AND abs:"geometry"` → **0 entries**
- `all:"consensus subspace fine-tuning deltas avoid"` → **0 entries**
- `all:"activation energy directions weight update avoid Adam"` → **0 entries**
- `all:"RL SFT update overlap energy matched control"` → **0 entries**
- `all:"high-energy directions" AND all:"fine-tuning"` → 1 entry, `2602.09689` *Model soups need only one ingredient* (CLIP souping; RLVR ×0, SFT ×0) → **0 in-lane**
- `abs:"principal weights" AND abs:"SFT"` → 1 entry, `2511.08567` (already known) → **0 new**
- `abs:"update sparsity" AND abs:"Adam"` → 1 entry, `2602.07729` (already known) → **0 new**
- `abs:"second moment" AND abs:"fine-tuning" AND abs:"subspace"` → 2 entries, both federated-LoRA / LoFT → **0 in-lane**
- `abs:"off-principal"` (run twice, rounds 4 and 7) → 6 entries, all already known: 2606.19222, 2606.18521, 2606.07082, 2603.19339 (retrieval; unrelated), 2511.08567, cond-mat/0009009 (unrelated) → **0 new**
- `abs:"RLVR" AND abs:"optimizer"` → 25 entries, all RL-algorithm/reward-design work; **0 in-lane**
- `abs:"update geometry" AND abs:"reinforcement learning"` → 6 entries, all already known or off-object; **0 new**
- `all:"gradient sink"` → 1 entry, `2603.17771` — the **attention-sink** meaning, not weight space → **0 in-lane** (recorded as WRONG-OBJECT above)

**Web searches returning no in-lane paper:**
- *"deleting high activation energy directions costs less than random matched directions weakly read downstream LLM"* → returned only LLM-pruning and activation-steering work across four automatic reformulations; the search tool itself reported it "was unable to find the specific research." **No published energy-matched deletion control found.**
- *"reinforcement learning updates sparse subnetwork LLM cause Adam adaptive learning rate gradient scale explanation"* → only 2602.07729, 2505.11711, 2507.17107, all already found. **0 new.**
- *"RLVR learns off the principals input covariance activation energy directions weight delta"* → only 2511.08567 and its coverage. **0 new.**
- *"RLVR off-principal geometry reproduced by SFT at matched update norm or matched KL controlled comparison optimizer swap"* → only 2511.08567 / 2606.07082 / 2601.09361. **0 new — no one has run this control.**
- *"consensus across many fine-tunes same base model avoided subspace weight deltas shared directions RL SFT"* → only papers already found. **0 new.**
- *"RLVR sparse update artifact of bfloat16 precision not geometry rebuttal controlled fp32 comparison SFT"* → only Three-Gate/Gate-III restatements. **0 new — no published fp32 rebuttal found.**
- *"Anthropic OR Google DeepMind OR Meta FAIR OR AI2 blog post weight deltas RL fine-tuning geometry principal directions optimizer 2026"* → no lab blog post on this topic. **0 in-lane.**
- *"Alignment Forum LessWrong RL weight updates sparse geometry Adam optimizer explanation fine-tuning deltas"* → returned only arXiv papers already found; **no Alignment Forum or LessWrong post surfaced.**
- *"thesis dissertation 2026 weight space geometry post-training reinforcement learning supervised fine-tuning update subspace optimizer normalization"* → returned only arXiv preprints already found (2606.07082, 2606.13657, 2606.23740, 2604.01499) plus two WRONG-OBJECT items (2603.13985, 2606.13276). **0 new in-lane; no thesis found.**
- *"'optimizer state' second moment v_t suppresses updates high gradient coordinates fine-tuning weight delta direction LLM analysis"* → generic optimizer tutorials plus federated-learning work. **0 in-lane.**
- *"ICLR 2026 'Learning What Reinforcement' …"* → resolved to ReLIFT (interleaved online fine-tuning); training-recipe work, no weight-space object. **0 in-lane.**
- *"Mechanism-Guided Selective Unlearning for RLVR-Induced Reasoning off-principal weight"* → confirmed 2606.19222 is a downstream application of 2511.08567. **0 new.**
- *"github repository code RL vs SFT weight delta analysis principal weights overlap random baseline energy matched null"* → code repos for papers already found. **0 new.**
- *"weight update projected onto input activation covariance eigenvectors fine-tuning avoids high-variance directions LLM"* → Fora, Astra, CorDA, CoQuant — all activation-covariance **PEFT methods** with no RL arm. **0 in-lane for lane 3.**
- Semantic Scholar `/paper/search` for *"RL versus SFT weight update principal directions null baseline"* and *"energy matched null weight delta fine-tuning subspace"* → **rate-limited (429), never returned; not recovered.** Logged as a failure, not as a null result.
