# Literature registry — external papers, claim-level quotes, verification status

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Status:** VERIFIED-COMPLETE (Arm L, 2026-07-12/13). 25 source identities confirmed against
fetched full texts; S25–S28 extracted (Section E); ~130 claim-level adversarial votes cast
(wave-1 identity pass, one per claim) + the 48 digest votes joined + an independent
transfer-scope round on the 9 arm anchors — **0 refutations**. Per-entry status + the corrections
found are in Section F. Claim TEXT is frozen as authored; corrections are dated append-only
notes (the post-critic regeneration analog applied to literature, R-L).

**Original build status:** LIVE REGISTRY (append/complete; never silently edit a verified entry).
Built 2026-07-12 from the deep-research digest `2026-07-12_lit_digest.json`
(sha256 prefix `2e9d361ad21970c5`; produced by a 5-angle search -> fetch -> 3-vote
adversarial verification pipeline, stopped at 77/106 agents on user direction).

**Verification state at build:** 29 sources found; 25 claim-extracted with verbatim
quotes; 48 of 75 planned adversarial votes cast, **0 refutations**; per-claim vote
joining and the remaining 27 votes are CARRY Arm L work. **Citation rule (house
cite-verify gate):** a paper may be cited in any result doc ONLY from this registry,
only at the quoted claim, and only once its entry is marked `verified-complete`.
Tags inside claim text (predicted-by / consistent-with / bounds / tool / caution)
are the dossier's working tags; Arm L confirms each against the fetched source.

Identity lines below are inferred from claim content at build time; Arm L confirms
each against its fetched URL before flipping status to `verified-complete`.

---

## A. Claim bank (25 sources, quotes verbatim from the digest)

### S0 — LoRA Training in the NTK Regime has No Spurious Local Minima
*quality:* primary · *date:* 2024-02-19 (v1); v3 2024-05-28 · *status:* quote-extracted, votes-partial

**S0.C0 (central):** Under the NTK (linearized) regime with N data points, full fine-tuning admits a low-rank optimal solution of rank r <~ sqrt(N). This is the precise lazy-regime prediction of fine-tuning update structure; our 24-fine-tune result (writes 200x less concentrated than lazy predicts, concentrated in high-curvature activation directions) contradicts the applicability of this regime to real PaliGemma-1 fine-tunes, not the conditional theorem itself. Import as the formal statement of what lazy training predicts, i.e., the null our result refutes.

> (i) full fine-tuning (without LoRA) admits a low-rank solution of rank r≲√N

**S0.C1 (central):** LoRA with rank r >~ sqrt(N) eliminates spurious local minima in the NTK regime, so gradient descent provably finds the low-rank solutions (formal condition per Theorem 4.1: r(r+1)/2 > KN eliminates spurious local minima, for a generically perturbed loss). Importable as a theory-derived rank threshold/baseline for rank-ladder experiments (e.g., trained-adapter rank ladder E-Q1): NTK theory sets the sufficient rank at ~sqrt(N) independent of any curvature structure, whereas our results say curvature structure is where updates actually live.

> (ii) using LoRA with rank r≳√N eliminates spurious local minima, allowing gradient descent to find the low-rank solutions

**S0.C2 (central):** The entire analysis rests on the empirical premise that fine-tuning stays within the NTK regime, formalized via first-order Taylor expansion around pretrained weights, with empirical support (citing Malladi et al. 2023) scoped to PROMPT-BASED fine-tuning of language models. Our banked result #5 (24 real fine-tunes on PaliGemma-1: NTK/lazy refuted, 4-250x enrichment vs random) directly contradicts this premise in our regime; the scope limitation (prompt-based LMs vs real VLM fine-tunes) is the reconciliation. Tag: our results CONTRADICT the extension of Observation 2.1 beyond its prompt-based-LM support.

> When prompt-based fine-tuning is used, fine-tuning a pre-trained language model stays within the NTK regime

**S0.C3 (supporting):** The no-spurious-local-minima guarantee (Theorem 4.1) is proven for a perturbed loss with a generic PSD perturbation P and explicitly does NOT apply to the practical unperturbed LoRA setup; the authors only claim the result holds 'generically'. This bounds how strongly the paper can be cited as 'lazy theory predicts practical LoRA training succeeds' — relevant when we use it as the lazy-training anchor that our fine-tuning-geometry results refute.

> In the practical LoRA fine-tuning setup where no perturbation is used and P=0, Theorem 4.1 does not apply.

### S1 — A Kernel-Based View of Language Model Fine-Tuning (Malladi et al., ICML 2023)
*quality:* primary · *date:* 2022-10-11 (arXiv v1); v4 2023-06-06; accepted ICML 2023 · *status:* quote-extracted, votes-partial

**S1.C0 (central):** Kernel/lazy (NTK) dynamics during LM fine-tuning is claimed only CONDITIONALLY: prompt-based formulation as masked-word prediction (plus a 'natural task' infinite-width condition, Theorem 5.5) often induces kernel behavior — validated on RoBERTa-base (125M), few-shot k in {16,64,512}. Relative to our results: our 24 real PaliGemma fine-tunes (no masked-word prompting, VLM, non-few-shot) fall outside this validated regime, so our lazy-refutation (writes 200x less concentrated than lazy predicts) is consistent-with rather than contradicted-by this paper; but this paper bounds any blanket 'fine-tuning is never lazy' novelty claim — we must scope our refutation to real/full fine-tunes and cite this as the regime where lazy CAN hold.

> Extensive experiments on 14 NLP tasks validate our theory and show that formulating the downstream task as a masked word prediction problem through prompting often induces kernel-based dynamics during fine-tuning.

**S1.C1 (central):** Quantified headline: even in the most favorable setting (prompted few-shot), the empirical NTK solves 12 of 14 tasks comparably to fine-tuning but only 8 of 14 tasks actually induce kernel behavior during fine-tuning — i.e., kernel-regression accuracy parity does NOT imply kernel dynamics. Falsifiable per-task via their eNTK-vs-FT comparison. Import: this parity-without-lazy-dynamics dissociation parallels our reconstruction-R²-fails-to-predict-behavioral-damage finding (a matching statistic that does not certify the mechanism), and their eNTK comparison is a baseline instrument we could run on our fine-tunes.

> We find that the eNTK can consistently solve 12 out of 14 tasks comparably to prompt-based fine-tuning, out of which 8 induce kernel behavior during fine-tuning.

**S1.C2 (central):** Kernel behavior FAILS on specific tasks and without prompts: TREC, MNLI, SNLI, QNLI, MPQA consistently do not induce kernel behavior, and without prompts kernel performance lags fine-tuning by up to ~16% absolute (Figure 1). This is the paper's own evidence that lazy dynamics is fragile and condition-dependent — directly consistent-with our finding that real (non-prompted, full) fine-tunes are non-lazy, and it supplies the failure-mode taxonomy (weak prompt signal, task hardness) to check against our 24 fine-tunes.

> TREC, MNLI, SNLI, QNLI, and MPQA consistently do not induce kernel behavior

**S1.C3 (supporting):** The paper explains subspace/parameter-efficient fine-tuning (LoRA) success via a Johnson-Lindenstrauss argument: with high probability the LoRA kernel approximately equals the full SGD kernel because random projections preserve inner products (Theorem 7.2). This account is direction-AGNOSTIC (any random subspace of sufficient rank works). Our result that real fine-tune updates concentrate in HIGH-curvature (stiff) activation directions, 4-250x enriched vs random, cuts against direction-agnostic JL as the operative mechanism in our regime — tag: our result contradicts the JL/random-subspace mechanism as an account of where real FT writes land (though not their kernel-equality theorem itself, which lives in the lazy regime we refute).

> Let \u{1d4a6}^(SGD) be the kernel analog to SGD FT and \u{1d4a6}_LoRA^(SGD) be the kernel analog to SGD-LoRA FT...Then, with high probability, \u{1d4a6}_LoRA^(SGD)(i,j)≈\u{1d4a6}^(SGD)(i,j).

**S1.C4 (supporting):** Operational lazy-regime test we can import as a null/diagnostic on our 24 fine-tunes: kernel behavior is defined by two measurable properties — Linearization ('the change of the network can be well-approximated by its first order Taylor expansion') and Fixed Features ('the gradient at step t is approximately the same as before training'), operationalized by comparing empirical kernels before vs after fine-tuning (their threshold: average element-wise kernel distance < 2.0). Running the Fixed-Features test on our fine-tunes would convert our 'NTK refuted' claim from a concentration-statistic argument into a direct test in the original paper's own terms.

> The gradient at step t is approximately the same as before training

### S2 — How Worst-Case Are Adversarial Attacks? (Rossolini et al., arXiv 2026-01)
*quality:* primary · *date:* 2026-01-20 (v1); revised 2026-01-25 (v2) · *status:* quote-extracted, votes-partial

**S2.C0 (central):** At adversarial-magnitude norms, random (isotropic) input perturbations almost never reproduce adversarial failures: matching adversarially-induced misclassification via random sampling requires on the order of T=700,000 trials, i.e. per-draw failure probability ~1e-6. This is the input-space analog of our activation-space result (4) (adversarial witnesses 700-9000x typical damage at matched norm) — tag: consistent-with ours, independently confirming concentration-of-measure atypicality of worst-case directions; it does not predict our activation-space version (paper is input-space only), so our residual-stream/matched-norm/VLM claim survives, but the generic 'worst-case >> typical at matched norm' observation is no longer unclaimed territory as of Jan 2026.

> T=700,000 corresponds a probability on the order of 10−6, comparable to extremely rare catastrophic events

**S2.C1 (central):** The paper contributes an importable instrument: a one-parameter perturbation family xi ~ N(kappa*v, I) projected to the norm-r sphere, defining directional perturbation risk R(x; v, kappa, r), where kappa=0 gives uniform noise on the sphere and kappa->infinity concentrates on the adversarial direction v; expected alignment is E[cos(theta)] ~ kappa/sqrt(D+kappa^2), with regime boundary kappa ~ sqrt(D) and a conservative reference point kappa* = D^(1/4) that stays statistically close to noise while adding measurable directional bias. This is exactly the graded null family our result (4) lacks — we currently have only two endpoints (typical iid corruption vs adversarial-search witness); a kappa-ladder in activation space is directly buildable with our existing matched-norm perturbation + adversarial-search infra and would convert our 700-9000x ratio into a typicality profile.

> we propose κ∗=D1/4 as an empirical yet more conservative reference point. This choice lies well within a stochastic regime, while still introducing a measurable directional preference after projection.

**S2.C2 (central):** Worst-case-ness is search-procedure-dependent, not a model property alone: on ImageNet/ResNet-50 (l-inf, eps=8/255), PGD-20 reaches attack success rate 1.000 yet has directional perturbation risk only 0.031 at kappa* (needing kappa~165 to reach risk 0.25), while the paper's DN attack (noise-injected optimization aligned with the current adversarial direction) finds directions with risk 0.178 at the same kappa*. This bounds interpretation of our result (4): our 700-9000x witness ratio is a property of the (witness-search, model) pair; different searches find witnesses of very different typicality, so we should report witness typicality (kappa-style) rather than a single ratio, and a DN-style noise-injected search is a concrete import for finding 'statistically plausible' activation-space failure directions.

> this behavior indicates that PGD primarily exploits extremely narrow angular neighborhoods on the ℓp-sphere, highlighting the statistical rarity of such perturbations.

**S2.C3 (supporting):** The paper's adjudication rule — attack success at low kappa indicates statistically plausible vulnerabilities, success only at high kappa indicates localized corner cases, and adversarial perturbations primarily exploit brittle failure modes with limited relevance under realistic perturbation distributions — is a framing import for our perturbation-geometry results (3)+(4): it cleanly separates 'typical-risk' perturbation families (our quantization error, benign) from 'corner-case witnesses' (our adversarial searches), and supports treating quantization-vs-shuffled-vs-adversarial as points on one direction-concentration axis rather than unrelated conditions.

> high attack success at low κ indicates statistically plausible vulnerabilities, while success only at high κ reflects localized corner cases.

**S2.C4 (supporting):** Scope bound that preserves our novelty: all experiments are input-space perturbations on image classifiers — ImageNet-Val (2,000 samples) and CIFAR-10, with ResNet-50, ResNet-32, VGG-16, ViT-B, WideResNet-101; a targeted verification pass found no statement extending the analysis to activations/latent representations, no language models or VLMs, and no connection of perturbation risk to measured loss curvature. Our contributions — activation-space (residual-stream) worst-case-vs-typical gap on a frozen VLM, and curvature (GN/Fisher spectra) as the predictor that ranks damage where norm is flat — remain unanswered by this paper; it supplies the null family and the framing, not the curvature mechanism.

> Experiments on ImageNet and CIFAR-10 systematically benchmark multiple attacks, revealing when adversarial success meaningfully reflects robustness to perturbations and when it does not, thereby informing their use in safety-oriented robustness evaluation.

### S3 — Evidence for feature-specific error correction / activation plateaus (Ferreira da Silva & Heimersheim, 2026-06)
*quality:* primary · *date:* 2026-06-23 · *status:* quote-extracted, votes-partial

**S3.C0 (central):** Residual-stream activations in LLMs are robust to small perturbations, forming 'activation plateaus' consistent with error correction — i.e., behavioral damage is not a smooth function of perturbation norm near the on-distribution point.

> Perturbing residual-stream activations, we find that they are robust to small perturbations--forming activation plateaus consistent with error correction

**S3.C1 (central):** At matched perturbation norm, activations are LESS robust along candidate feature directions (pure contrastive-pair directions) than along mixtures of two such directions, i.e., damage depends on direction alignment with privileged feature directions, not just norm.

> but less robust along candidate feature directions ("pure" directions, constructed from contrastive prompt pairs) than along mixtures of two such directions, indicating that the pure directions are privileged

**S3.C2 (central):** The perturbation response scales super-quadratically (L^p exponent p>2) along contrastive, MELBO, and SAE-decoder directions, but quadratically (p≈2) along random and PCA control directions — implying a pure quadratic (Hessian/Fisher) model of activation-perturbation damage is adequate for generic/control directions but under-parameterizes damage along feature-aligned directions.

> We find $p>2$ for contrastive, MELBO, and SAE-decoder directions, and $p\approx2$ for random and PCA directions (controls).

**S3.C3 (supporting):** A quadratic-form (p=2) description of perturbation response has at most d_model nonzero eigenvalues and therefore cannot privilege more feature directions than the residual-stream dimension — a theoretical expressivity bound on any activation-Hessian/Gauss-Newton curvature description under superposition.

> For $p=2$ the response is a quadratic form with at most as many nonzero eigenvalues as the residual-stream dimension, which cannot privilege the many feature directions superposition requires. $p>2$ lifts this constraint and is consistent with feature-specific error correction.

**S3.C4 (supporting):** The feature-specific error-correction signature (p>2 for feature directions) replicates across six open LLMs including Gemma-2-9B, making transfer to Gemma-lineage frozen backbones (e.g., PaliGemma-1) plausible and directly testable.

> These results replicate across Gemma-2-9B, Qwen3-1.7B, Llama-3.1-8B, Mistral-7B-v0.3, Aya-Expanse-8B, and Yi-1.5-9B.

### S4 — Task Arithmetic in the Tangent Space (Ortiz-Jimenez et al., NeurIPS 2023)
*quality:* primary · *date:* 2023-05-22 (v1; v3 2023-11-21; NeurIPS 2023) · *status:* quote-extracted, votes-partial

**S4.C0 (central):** Non-linearly fine-tuned CLIP ViTs achieve significantly higher single-task accuracy than the post-hoc linearization of the same fine-tuned weights, and the paper interprets this 'non-linear advantage' as direct evidence that fine-tuning of these pre-trained vision-language models does NOT occur in the linear/lazy/NTK regime. This is CONSISTENT-WITH our banked result (5) refuting NTK/lazy training on 24 real PaliGemma-1 fine-tunes, but it BOUNDS our novelty: the qualitative refutation of lazy fine-tuning on real vision(-language) fine-tunes was published in 2023; what remains ours is the quantitative write-geometry (200x less concentrated than lazy predicts; 4-250x enrichment in high-curvature activation directions). IMPORT: post-hoc linearization of a fine-tuned checkpoint as a cheap null/baseline instrument for lazy-regime tests on our cached fine-tunes.

> This non-linear advantage is a clear sign that fine-tuning has not happened in a linear regime as expected by Wortsman et al. [...] task arithmetic in CLIP models does not stem from the combination of their linear components only.

**S4.C1 (central):** Despite fine-tuning being non-lazy, explicitly fine-tuning in the tangent space (a linearized model trained via Jacobian-vector products) IMPROVES task arithmetic over standard non-linear fine-tuning: task-addition absolute accuracy 76.5% vs 71.4% (ViT-B/32), 81.3% vs 75.5% (ViT-B/16), 88.5% vs 85.1% (ViT-L/14), and better task negation (minimum target accuracy 10.9% vs 24.0% on ViT-B/32). This decouples 'is fine-tuning lazy?' from 'is linearized editing useful?' — a distinction our program should preserve when stating the NTK refutation. IMPORT: linearized fine-tuning as an intervention baseline in our fine-tuning-geometry battery (does a tangent-space fine-tune concentrate its write differently in our activation-curvature coordinates?).

> Notably, we show that fine-tuning models in their tangent space by linearizing them amplifies weight disentanglement. This leads to substantial performance improvements across multiple task arithmetic benchmarks and diverse models.

**S4.C2 (supporting):** Weight disentanglement — distinct directions in weight space governing separate, spatially localized regions of function space — is identified as the crucial factor enabling task arithmetic, and it is a property acquired during pre-training (task arithmetic is not achievable on randomly initialized ViTs). This is CONSISTENT-WITH and a framing anchor for our mission question of what pre-training endows and fine-tuning preserves (adjacent to our invariant-core result that a conserved subspace exists across 24 fine-tunes and our finding that fine-tune writes concentrate in stiff/high-curvature directions arising from pre-training).

> Therefore, we conclude that task arithmetic is a property acquired during pre-training.

**S4.C3 (supporting):** The paper links task arithmetic to spatial localization of NTK eigenfunctions: Proposition 1 proves that if each task is represented by kernel eigenfunctions that vanish outside that task's input-support region, task vectors do not interfere; empirically, eigenfunction local energy is significantly higher on the task's own training data. This is a function-space localization mechanism — a structural analogue (not the same object) of our activation-space curvature-eigenvector localization (outliers at network ends, flat mid-stack). IMPORT: a framing and a candidate analysis — test whether our activation Gauss-Newton outlier eigenvectors are similarly task/domain-localized on PG1 inputs.

> if each task is represented with eigenfunctions that vanish outside the spatial region identified by the task support, the functions corresponding to different tasks do not interfere.

**S4.C4 (tangential):** Linearized (tangent-space) training and inference cost only an O(1) constant-factor overhead over the non-linear model via Jacobian-vector products in standard frameworks — making the linearized-fine-tune baseline practically importable to our infra rather than a theoretical construct.

> training and inference in linearized neural networks only require an O(1) increase in computational costs with respect to their non-linear counterparts

### S5 — Obfuscated Activations Bypass LLM Latent-Space Defenses (Bailey et al., 2024-12)
*quality:* primary · *date:* 2024-12-12 (v1); 2025-02-08 (v2) · *status:* quote-extracted, votes-partial

**S5.C0 (central):** Adversarial (embedding-suffix) optimization on Llama-3-8B-Instruct can reshape activations so that harmfulness-probe recall drops from 100% to 0% while the model still executes the harmful behavior at ~90% success — a concrete worst-case witness that activation states reachable by search differ qualitatively from typical-case statistics. Consistent-with (not predicted-by) our banked result (4) on worst-case vs typical perturbations at matched norm; it is the dual instrument: hold behavior fixed and move the monitored readout, vs our hold-norm-fixed and maximize damage. Import: the embedding-suffix attack + probe-recall protocol as an adversarial null for any activation-space susceptibility monitor we build.

> against probes trained to classify harmfulness, our attacks can often reduce recall from 100% to 0% while retaining a 90% jailbreaking rate.

**S5.C1 (central):** State-of-the-art latent-space monitors built on sparse autoencoder latents are bypassable by activation obfuscation (Section 5.2 heading: 'SAE latents and probes are not robust to embedding suffix attacks'), i.e., SAE feature spaces fail to capture the behaviorally load-bearing content of activations under adversarial pressure. Consistent-with our banked result (3) that reconstruction-R² on SAE/featurizers fails to predict behavioral damage; this BOUNDS our novelty claim in the adversarial regime — 'SAE latents miss behavior-relevant content' is already established there; our unanswered contribution is the non-adversarial regime (quantization/shuffle/typical perturbations) and the orders-of-magnitude R²-vs-damage quantification.

> We show that state-of-the-art latent-space defenses -- including sparse autoencoders, representation probing, and latent OOD detection -- are all vulnerable to obfuscated activations.

**S5.C2 (central):** Obfuscated activations can be placed close to and intermingled with the benign activation cluster, fooling Gaussian/Mahalanobis-style OOD detectors, and optimizing against the OOD detector transfers to fooling supervised probes ('training against the Gaussian OOD detector also fools input-based probes') — statistical typicality of an activation does not bound its behavioral content. Consistent-with our banked result that statistically-matched corruptions (quantization vs shuffled error) produce wildly different behavioral damage. Import: their Gaussian/VAE Mahalanobis OOD-detector battery as a cheap baseline instrument to test whether our damaging vs benign perturbations are statistically distinguishable at all.

> obfuscated activations close to the cluster of benign activations when optimizing against OOD detectors. Because these activations are intermingled with inconspicuous ones, they also bypass supervised

**S5.C3 (supporting):** Under an alternating attack/defense loop, retraining the monitor for over 70 iterations never exhausts the attack surface — the attacker keeps finding new activation configurations that execute the behavior, implying no single fixed direction or low-dimensional subspace captures the behavior adversarially ('neural activations are highly malleable'). This bounds interpretation of our curvature-outlier eigenvectors: they rank TYPICAL-case perturbation damage, and any stronger claim that the outlier subspace IS the behavior-carrying subspace must survive adversarial re-routing around it.

> we find that an attacker can always find new activations that bypass the monitor

**S5.C4 (supporting):** Activation malleability has capacity limits: on a complex generation task (writing correct SQL), forcing obfuscated activations measurably degrades task performance ('There is a trade-off between obfuscation and model performance', Section 5.3) — behavior-preserving reshaping of activations is not free when task demands are high. Resonant with (but a different object than) our finding of stiff high-curvature directions that fine-tuning writes concentrate in: both point to a nonzero behaviorally-required core in activation space whose occupancy cannot be arbitrarily re-represented.

> However, obfuscation has limits: we find that on a complex task (writing SQL code), obfuscation reduces model performance.

### S6 — LoRA vs Full Fine-tuning: An Illusion of Equivalence — intruder dimensions (arXiv 2410.21228)
*quality:* primary · *date:* 2024-10-28 (v1); latest revision v3 2025-10-22 · *status:* quote-extracted, votes-partial

**S6.C0 (central):** Full fine-tuning preserves the pre-trained spectral frame while LoRA does not: across all model sizes studied (RoBERTa-base, LLaMA-7B, LLaMA2-7B), fully fine-tuned weight matrices almost never contain intruder dimensions (new singular vectors with max cosine < epsilon to every pre-trained singular vector) among their top-10 singular vectors even at epsilon 0.6-0.9, whereas LoRA-tuned matrices at typical ranks do. Checkable on our 24 cached PG1 fine-tunes via the max-cosine-to-pretrained-SVD diagnostic; consistent-with (not predicted-by) our activation-space finding that full-FT updates concentrate in existing high-curvature directions, and it bounds any instrument that treats adapter fine-tunes as geometric proxies for full fine-tunes.

> Interestingly, we observe that fully fine-tuned models, for all model sizes, almost never contain intruder dimensions in their top 10 singular vectors, even for epsilon values of about 0.6 to 0.9.

**S6.C1 (supporting):** Forgetting is causally localized to intruder dimensions and can be traded off post-hoc: scaling the top intruder dimension in each matrix by lambda=0.3 (LLaMA2-7B fine-tuned on MetaMath, LoRA r=256) costs only 0.1% downstream test accuracy while removing 33.3% of fine-tuning-induced forgetting (33.2% for RoBERTa/QQP at lambda=0.7). Falsifiable by repeating the singular-value intervention; parallels our finding that forgetting lives in the complement of the invariant core, and is importable as a weight-space baseline for 'is forgetting linearly localized'.

> In one example for LLaMA2-7B fine-tuned on MetaMath with LoRA r=256, we observe that scaling the top intruder dimension in each matrix with λ=0.3 leads to a 0.1% drop in test accuracy and a 33.3% drop in the forgetting induced by fine-tuning.

**S6.C2 (supporting):** Adapter hyperparameters alpha and rank are load-bearing for update geometry, not just capacity: alpha=2r yields fewer intruder dimensions and better generalization than fixed alpha, and at r=2048 (LLaMA2-7B on math) LoRA loses intruder dimensions entirely and matches the full fine-tuning spectral curve. External anchor for our house rule to always pass --alpha explicitly in rank sweeps; any rank-ladder geometry claim confounds if alpha is not controlled.

> Models trained with α=2r have fewer intruder dimensions and generalize better. [...] This is underscored by the r=2048 case of LLaMA2-7B fine-tuned on math (Fig 4(b)), which does not have intruder dimensions and instead has a very similar curve to full fine-tuning.

**S6.C3 (tangential):** In sequential (continual) fine-tuning over six classification tasks, all LoRA ranks degrade on previously learned tasks much faster than full fine-tuning, with the lowest ranks (most intruder dimensions) degrading most. Bears on multi-round adapter-based relearn recipes but is off our single-fine-tune activation-curvature axis.

> However, we observe that all ranks of LoRA degrade much more rapidly than full fine-tuning.

### S7 — Linearization Explains Fine-Tuning in Large Language Models (NeurIPS 2025)
*quality:* primary · *date:* 2026-02-09 (arXiv v1; accepted at NeurIPS 2025, University of Illinois Chicago + Nokia Bell Labs; code at github.com/zahrahimi/linearization) · *status:* quote-extracted, votes-partial

**S7.C0 (central):** The paper's linearization claim is CONDITIONAL, not a claim about vanilla fine-tuning: it concedes that linearization does not always appear in ordinary fine-tuning (citing Malladi et al. ICML 2023 Fig. 1) and instead proves that adding an explicit L2 (weight-decay-toward-pretrained) inductive bias induces the lazy/NTK regime. Relative to our results: this is consistent-with, not contradicting, our refutation of NTK/lazy training on 24 unregularized real fine-tunes (write 200x less concentrated than lazy predicts); it bounds the apparent title-level contradiction and names the exact mechanism (regularization strength lambda) that would have to be present for lazy dynamics to hold.

> In [17], the authors assume that fine-tuning can be explained by linearization, and their results also confirm that linearization does not always appear in fine-tuning (see Fig. 1 of [17]). In our work, however, by introducing an explicit inductive bias for fine-tuning, which is essentially a weight decay toward the original model parameter, we induce lazy training.

**S7.C1 (central):** Quantitative theorem (Theorem 2): under squared loss with selective regularization at constant strength lambda, the parameter deviation obeys ||theta_t - theta_0|| <= 2 Lip(f) ||f_theta0(X) - Y|| (1 - e^{-lambda t})/lambda, which is bounded in t, whereas the lambda->0 (unregularized) case recovers the Chizat-Bach lazy bound that grows linearly in t. Falsifiable by measuring ||theta_t - theta_0|| versus lambda and t. Importable as a null/gauge for our fine-tuning-geometry work: it predicts a specific 1/lambda scaling of update magnitude that our unregularized fine-tunes are outside of.

> In other words, regularization and rescaling both manifest the lazy training phenomenon, but regularization maintains much closer proximity, since 1−e−λt λ is bounded, unlike t.

**S7.C2 (central):** Empirical claim: sweeping lambda from 0 to 50 on LoRA (r=8) RoBERTa-base, increasing regularization monotonically shrinks both parameter deviation (CoLA ||theta_t - theta_0||: 0.960 at lambda=0 -> 0.280 at lambda=50; SST-2: 2.519 -> 0.292) and the gap between the fine-tuned and linearized models' predictions (CoLA l2 gap 1.47 -> 1.06; KL 0.210 -> 0.106), while evaluation accuracy is largely unaffected for lambda up to 10 (CoLA ~79.7-80.2; SST-2 91.6-93.0; over-regularizing at lambda=50 costs accuracy: CoLA 74.59). Practical import for us: linearity can allegedly be bought nearly free in accuracy at small scale — a testable intervention on our PaliGemma fine-tunes (would concentrate writes the way lazy predicts, giving a controlled contrast to our banked anti-NTK geometry).

> The results indicate that increasing the regularization strength, λ, reduces both the deviation in parameters and prediction divergence, measured by KL divergence and ∥fθt (X) − f̄θ̄t (X)∥2, implying that stronger regularization keeps the fine-tuning behavior closer to its linearized approximation.

**S7.C3 (central):** Spectral-predicts-adaptation claim: the NTK eigenspectrum bounds the empirical risk (Theorem 5: (sigma||Y||/(sigma+lambda_max(K)))^2 <= R(theta) <= (sigma||Y||/(sigma+lambda_min(K)))^2), and empirically the regularized condition number kappa(K + sigma I), computed at initialization from only n=32 sampled examples (K is 32x32) and cheaper than 10 epochs of fine-tuning (CoLA: 33s vs 187s), inversely tracks post-fine-tuning evaluation accuracy across tasks and layer choices — with the stated caveat that the correlation holds mainly when comparing fixed parameter type/count (query/value vs key changes break it). Relation to our results: consistent-with our sealed result that measured curvature ranks perturbation damage where norm is flat, but in PARAMETER-space NTK rather than our ACTIVATION-space Gauss-Newton/Fisher; importable as a cheap at-initialization baseline predictor to compare against our activation-curvature instrument.

> Figure 2(c) starkly illustrates an inverse relationship between the condition number of the NTK and the model's evaluation accuracy.

**S7.C4 (supporting):** Scope bound on all of the above: theory assumes squared loss and gradient descent while experiments use cross-entropy and AdamW, and the entire empirical base is LoRA r=8 on RoBERTa-base (125M) over CoLA, SST-2, IMDb, Yelp (plus GPT-2/OPT-125M in Appendix J), with the NTK sketched from 32 samples. This evidence regime is far from our 24 full real fine-tunes of a 3B-class multimodal PaliGemma, so the paper cannot override our NTK-refutation result at our scale; it also self-reports only 'reasonable correspondence' between theory and practice.

> Some of the limitations of the theory are that it applies to squared loss and gradient descent, though the experiments show that the insights carry to other losses (such as cross-entropy) and stochastic solvers (such as AdamW). The experiments on RoBERTa with LoRA across multiple datasets (GLUE, IMDb, and Yelp tasks) demonstrate reasonable correspondence between theory and practice, despite some theoretical assumptions differing from experimental conditions.

### S8 — Adversarial Examples Are a Natural Consequence of Test Error in Noise (Ford, Gilmer, Carlini, Cubuk, 2019)
*quality:* primary · *date:* 2019-01-29 · *status:* quote-extracted, votes-partial

**S8.C0 (central):** The Gaussian isoperimetric inequality upper-bounds the median L2 distance from a Gaussian-noised point to the nearest error by eps*_q(E) <= -sigma * Phi^-1(mu), where mu is the model's error rate under iid Gaussian noise at scale sigma — so ANY nonzero typical-noise error rate mathematically implies worst-case errors at far smaller norm than typical noise. PREDICTED-BY relation to our result (4): it predicts the existence and rough scale of large worst-case/typical gaps at matched norm from concentration of measure alone. IMPORT: use -sigma*Phi^-1(mu) computed from our measured typical-damage tail as the quantitative NULL against which our 700-9000x adversarial-search witnesses are judged; if our witnesses sit near this bound, the gap is concentration-of-measure-generic, not novel. Caveat bounding the import: their theorem assumes an iid Gaussian perturbation measure and a 0/1 input-space error set; our object is continuous damage in activation space, so the mapping must be re-derived, not assumed.

> Let ϵq∗(E) be the median distance from one of these noisy images to the nearest error. (In other words, it is the ϵ for which ℙx∼q[d(x,E)≤ϵ]=1/2.) ... It is possible to deduce a bound relating these two quantities from the Gaussian isoperimetric inequality (Borell, 1975). The form we will use is: If μ≥½, then ϵ*_q(E)=0. Otherwise, ϵ*_q(E)≤−σΦ⁻¹(μ)

**S8.C1 (central):** Trained image classifiers empirically SATURATE the isoperimetric bound: across the five models tested, the measured relationship between distance-to-nearest-error and error rate in Gaussian noise is already close to the theoretical optimum, meaning adversarial vulnerability is quantitatively predicted by typical-noise error rates rather than being an independent phenomenon. CONSISTENT-WITH our result (4) at the conceptual level (worst-case >> typical is expected, not anomalous), and it BOUNDS our novelty claim: 'adversarial witnesses vastly outdamage typical perturbations at matched norm' is 2019-known for input-space classification error. What remains unanswered-by-them and ours: whether the same near-saturation holds for residual-stream ACTIVATION perturbations scored by continuous behavioral damage in a VLM, and whether measured activation curvature (our Gauss-Newton spectra) predicts where the gap concentrates.

> We find that for the five models we considered, the relationship between our estimate of ϵq∗(E) and ℙx∼q[x∈E] is already close to optimal.

**S8.C2 (supporting):** Concentration of measure makes the typical-to-worst-case amplification astronomically steep in high dimensions: at input-noise scale sigma=0.6, a model would need Gaussian-noise test error below 10^-15 for its nearest worst-case perturbation to exceed norm 5.0. This is the quantitative anchor for reading our 700-9000x worst-case/typical damage ratio as the expected ORDER under concentration of measure; a factor of ~10^3 at matched norm is small relative to what isoperimetry permits. IMPORT as a framing/baseline: report our witness ratios alongside the isoperimetric-permitted maximum so the reader can see whether our adversarial search is even close to exhausting the geometric budget.

> Even for very large noise (σ=.6), test error needs to be less than 10^−15 in order to have worst-case perturbations be larger than 5.0.

**S8.C3 (supporting):** A linear half-space error model quantitatively predicts small-norm adversarial examples from noise error rates, and measured attack distances land within ~2x of that linear prediction (measured 0.159 vs predicted 0.081 in their Figure 3 example) — i.e., a LINEAR null captures most of the worst-case geometry for input-space attacks. IMPORT: a half-space/linear-error-boundary null for our activation-space program — given the measured typical-damage CDF at a site, the linear model predicts the worst-case witness norm; deviations of our witnesses from this null localize genuinely nonlinear susceptibility structure. This complements our curvature instrument: our sealed result that Gauss-Newton curvature ranks perturbation damage where norm is flat is the kind of structure a pure half-space model does NOT encode, so agreement/disagreement with this null is informative either way.

> most test points lie close to the predicted relationship for a linear model, we see that the half-space model accurately predicts the existence of small perturbation adversarial examples ... The adversarial error has distance 0.159 while the half-space model predicts errors at distance 0.081.

**S8.C4 (supporting):** The paper claims adversarial robustness and random-corruption robustness are two manifestations of one phenomenon — nonzero test error under corruption implies nearby adversarial errors. Relative to our result (3), this unification is BOUNDED by our findings rather than contradicted: their machinery treats the perturbation measure as iid Gaussian, whereas we find at matched norm that perturbation STRUCTURE dominates outcome (token-coherent vs iid corruption differ; quantization error is far more benign than statistically-matched shuffled error). So the corruption→adversarial link is not a single scalar story in activation space: which typical measure you condition on changes mu by orders of magnitude, and hence changes the isoperimetric prediction. IMPORT as framing: when we apply their bound as a null (claim 1), we must compute it per perturbation-family, which turns their unification into a testable family-indexed prediction on our infra.

> The communities of researchers studying adversarial and corruption robustness seem to be attacking essentially the same problem in two different ways. ... the existence of adversarial examples follows naturally from the fact that our models have nonzero test error in certain corrupted image distributions

### S9 — Targeted Latent Adversarial Training (Sheshadri et al., 2024)
*quality:* primary · *date:* 2024-07-22 (v1); latest revision v3 2025-07-29 · *status:* quote-extracted, votes-partial

**S9.C0 (central):** The paper's core instrument is worst-case activation perturbation at bounded norm: L2-ball PGD attacks on the residual stream (prompt-token positions only, four evenly spaced layers, epsilon grid-searched over 0.5-10.0), and such perturbations are behaviorally potent enough to serve as a training signal against jailbreaks/backdoors/relearning. Consistent-with our banked result (4) that worst-case latent perturbations dominate at matched norm; the paper nowhere compares adversarial to random perturbations at matched norm, so it does NOT bound our 700-9000x worst-vs-typical quantification. Import: L2-PGD-on-residual-stream parameterization and epsilon scale as a literature-anchored witness for matched-norm comparisons.

> We attack the residual stream of transformer LLMs with L2-norm-bounded perturbations, calculated using projected gradient descent (PGD). ... We empirically selected the perturbation bound ϵ through a grid search over {0.5,1.0,2.5,6.0,10.0}, choosing the value that provided maximal robustness.

**S9.C1 (central):** (Adversarial) fine-tuning largely suppresses rather than removes undesirable capabilities from LLMs — fine-tuning makes superficial modifications that fail to change inner knowledge/capabilities. Consistent-with our banked result (5) fine-tuning geometry (writes concentrated in stiff directions, large curvature-generic conserved subspace left untouched — a weight-space mechanism for why suppressed capabilities persist); mission-central to what fine-tuning preserves/changes.

> Recent work on red-teaming, model editing, and interpretability suggests that this challenge stems from how (adversarial) fine-tuning largely serves to suppress rather than remove undesirable capabilities from LLMs.

**S9.C2 (supporting):** A targeted latent adversary (perturbation optimized to MINIMIZE loss on a specific competing task) augments state-of-the-art safety fine-tuning better than untargeted loss-maximizing latent attacks. Import for us: a targeted-witness variant of our untargeted adversarial-search instrument — search for the matched-norm activation perturbation that installs a specific competing behavior, not just maximal damage; directly answerable with our existing PGD infra on frozen PaliGemma-1.

> Here, we experiment with targeted LAT where the adversary seeks to minimize loss on a specific competing task. We find that it can augment a wide variety of state-of-the-art methods.

**S9.C3 (supporting):** Targeted LAT matches or beats the R2D2 adversarial-training baseline on jailbreak robustness with roughly 700x fewer forward/backward passes and about 36x fewer GPU hours — evidence that worst-case latent-space perturbations are a far cheaper handle on behavior than input-space adversarial training. CAUTION for our synthesis: this 700x is a COMPUTE ratio vs R2D2, coincidentally in the same numeric range as our 700-9000x worst-vs-typical damage ratio; the two numbers measure unrelated quantities and must not be conflated.

> RT-EAT-LAT performs very strongly compared to R2D2, doing as well or better on all but one measure with over 700x fewer forward and backward passes. ... Empirically, we found that RT-EAT-LAT utilized approximately 36x fewer GPU hours than R2D2.

**S9.C4 (supporting):** Unlearning hardened with latent adversarial perturbations is measurably more resistant to re-learning: re-learning recovered 74.7% of the removed performance for non-LAT unlearning methods vs 59.9% for LAT-augmented ones. Bears on our relearn instrument (relearn.py) and the suppress-vs-remove question: quantitative precedent that robustness-to-relearning is the operative test of whether a capability was removed rather than masked — a baseline/protocol we can import for capability-persistence tests on cached fine-tunes.

> On average, re-learning closed 74.7% of the performance gap for non-LAT methods but only 59.9% of the gap for LAT methods.

### S10 — Does SGD really happen in tiny subspaces? (Song, Ahn, Yun, ICLR 2025)
*quality:* primary · *date:* 2024-05-25 (v1); 2025-03-11 (v3, ICLR 2025 camera-ready) · *status:* quote-extracted, votes-partial

**S10.C0 (central):** Projecting each SGD update onto the dominant subspace (top-k eigenvectors of the training-loss WEIGHT Hessian, k = number of classes; Dom-SGD) halts training-loss decrease and even slowly increases loss, despite that component constituting the majority of the gradient norm (chi_k near 1, confirming Gur-Ari et al. 2018) — the gradient/top-curvature alignment is functionally 'spurious'. Tag vs our results: consistent-with our sealed norm-vs-damage dissociation in spirit, but it BOUNDS the interpretation of our result (5): concentration of updates in high-curvature directions does not by itself show those directions carry the learning. Import: the Dom/Bulk projection intervention as a null for our accumulated fine-tune deltas — apply only the stiff-direction component vs only the bulk component and test which reproduces the behavioral change.

> Consistently, we observe that Dom-SGD fails to further decrease the training loss, unlike standard SGD. Actually, we observe that Dom-SGD even slowly increases the loss in long run. This suggests that the dominant component of the stochastic gradient gt is in fact not beneficial for training, despite constituting the majority of gt.

**S10.C1 (central):** Bulk-SGD — deleting the dominant component and keeping only the minority residual in the orthogonal (bulk) subspace — decreases training loss as effectively as unmodified SGD: an existence proof that a small-norm component in low-curvature directions carries essentially all learning progress, i.e., update-norm concentration misidentifies the functional carrier of learning. Tag: consistent-with (parallel dissociation to our result that measured curvature ranks perturbation damage where perturbation-norm alone is flat). Import: a matched-null/baseline pattern for any magnitude-to-function inference in our fine-tuning-geometry analyses.

> Surprisingly, projecting out the dominant subspace proves to be just as effective as the original update, despite removing the majority of the original update component.

**S10.C2 (supporting):** The gradient/dominant-subspace alignment is regime-dependent and non-descent in origin: in the gradient-flow regime it disappears within steps of switching SGD to full-batch GD and reappears on switching back (stochastic noise + ill-conditioning), and in the Edge-of-Stability regime it arises from self-stabilization oscillations within the dominant subspace. Import as a caution/control: per-step alignment statistics between updates and top-curvature directions can be optimizer-noise artifacts, so our result (5) must adjudicate on accumulated deltas (as it does), and any per-step replication needs an SGD-vs-GD or batch-size control.

> We identify distinct mechanisms for gradient alignment across different training regimes. In the GF regime, alignment is primarily caused by stochastic noise from SGD in conjunction with the ill-conditioned loss landscape. In the EoS regime, the alignment arises from the self-stabilization mechanism, where oscillations within the dominant subspace lead to this behavior.

**S10.C3 (supporting):** Their proposed landscape picture is an ill-conditioned valley: iterates oscillate along the steep dominant subspace with near-zero net displacement (Appendix D.5: Dom-SGD weights 'do not move far'; Dom-GD shows 'near-zero movement'), while net progress descends along the flat bulk. Naively transferred, this predicts net training displacement in weight space is flat-direction-dominated — whereas our result (5) finds net fine-tune writes 4-250x enriched in HIGH-curvature ACTIVATION directions. Not a direct contradiction (weight-Hessian eigenspaces vs activation-space GN/Fisher directions are different objects, per-step dynamics vs accumulated deltas differ), but it is the closest published tension; it is answerable with our infra by running their Dom/Bulk split in both spaces on the same 24 fine-tunes.

> The landscape is locally valley-shaped, where it is steep along the dominant subspace and flat along the bulk subspace. In particular, the curvature along the dominant subspace is much larger than that along the bulk subspace.

**S10.C4 (supporting):** Scope and optimizer facts bound transfer to our setting: all experiments are small-scale from-scratch classification (MLP on MNIST-5k, CNN on CIFAR10-5k, Transformer on SST2-1k; k = number of classes 10/10/2; MSE loss in main text; switches occur mid-training at ~53%/69% train accuracy), with no fine-tuning-from-pretrained setting — so it does not directly bound our NTK/lazy refutation on 24 real fine-tunes. Directly relevant to our Adam fine-tunes: they report momentum and adaptive optimizers REDUCE update/dominant-subspace alignment and amplify the bulk component (Table 1, Transformer on SST2-1k: Adam+momentum mean Bulk-LR 2.6639 vs Dom-LR 0.0004), predicting that Adam fine-tune updates should be even less top-weight-Hessian-aligned per step.

> Moreover, we demonstrate that momentum and adaptive methods amplify the bulk subspace component of each update, partially explaining their success in neural network training

### S11 — A Unified View of Attention and Residual Sinks: Outlier-Driven Rescaling (arXiv 2601.22966)
*quality:* primary · *date:* 2026-01-30 · *status:* quote-extracted, votes-partial

**S11.C0 (central):** Attention sinks and residual sinks function jointly with their adjacent normalizations (softmax, RMSNorm) to rescale non-outlier components ('outlier-driven rescaling'), a hypothesis the authors validate across multiple architectures and training token counts (2B/120B tokens, MoE-7B-A2B/1.2T, MoE-24B-A3B/500B). This gives a functional mechanism for our dominant residual direction: it acts through the RMSNorm denominator as a gain control, i.e., gauge in direction but load-bearing in radius.

> We hypothesize that these outliers, in conjunction with the corresponding normalizations (e.g., softmax attention and RMSNorm), effectively rescale other non-outlier components. We term this phenomenon outlier-driven rescaling and validate this hypothesis across different model architectures and training token counts.

**S11.C1 (central):** Directly clipping outliers while retaining normalization degrades performance, and removing normalization eliminates the outliers but degrades training stability — so the sink direction is not behaviorally inert. This bounds a strong reading of our '~gauge' claim: naive ablation of the massive dimension changes the RMS denominator and hence the effective scale of everything else; our inference-time test should compare naive clipping vs an RMS-preserving (norm-matched) ablation on frozen PaliGemma-1.

> removing normalization eliminates the corresponding outliers but degrades training stability and performance; directly clipping outliers while retaining normalization leads to degradation, indicating that outlier-driven rescaling contributes to training stability.

**S11.C2 (central):** Outlier dimensions act as rescale factors rather than direct contributors: the learned RMSNorm weights on outlier-prone dimensions are ~0.006 versus a mean of ~1, and the final output contributions of attention/residual sinks are significantly smaller than those of non-outliers. This is consistent-with (arguably predicted-by) our gauge characterization of the dominant residual direction, and is immediately checkable with our infra by reading the Gemma RMSNorm gamma at the sink dimensions.

> the RMSNorm weights for outlier-prone dimensions are consistently much smaller than the mean (e.g., 0.006 vs. 1) ... the final contributions of attention and residual sinks are significantly smaller than those of non-outliers

**S11.C3 (supporting):** Residual sinks are input-independent — a fixed set of dimensions with persistently large activations across the vast majority of tokens that do not carry data-specific features. Consistent-with our LATABLATE finding that the L16 deletion object is a rank-1 constant (bias-like) shift, and with treating the dominant direction as a constant rather than a feature carrier.

> Notably, residual sinks are not tied to specific inputs, suggesting they are not passing data-specific features.

**S11.C4 (supporting):** Absorbing outliers into learnable parameters (PreAffine) or gating them (GatedNorm) improves training performance by ~2 points on average and yields only 1.2 points degradation under W4A4 quantization (max activation drops 2800 to 640) — causally tying sink dimensions to quantization brittleness. This frames our result that quantization error is far more benign than matched shuffled error: quantization error plausibly concentrates in high-magnitude, low-readout (gauge-like) dimensions. Training-time intervention, so not directly runnable on our frozen model.

> Outliers can be absorbed into learnable parameters or mitigated via explicit gated rescaling, leading to improved training performance (average gain of 2 points) and enhanced quantization robustness (1.2 points degradation under W4A4 quantization).

### S12 — Investigating Sensitive Directions in GPT-2 (Lee & Heimersheim, arXiv 2410.12555)
*quality:* primary · *date:* 2024-10-16 (arXiv v1; v2 2024-11-18; NeurIPS 2024 ATTRIB/SciForDL workshops — the 'TMLR 04/2025' attribution was not verifiable from the fetched arXiv page) · *status:* quote-extracted, votes-partial

**S12.C0 (central):** The previously reported 'pathological' behavior of SAE reconstruction errors (Gurnee 2024: SAE errors cause far higher KL than random perturbations of equal L2 norm) largely disappears when the baseline is upgraded from isotropic random to covariance-matched 'mixture' directions (difference of two cov-matched or two real activations); verified at GPT-2-small layer 6 resid_pre with an explicit caveat that layer dependence remains. Relative to our program: CONSISTENT-WITH our matched-null methodology and it BOUNDS the novelty of 'null choice flips structured-perturbation verdicts' — that is prior art here. IMPORT: cov-random-mixture and real-mixture as additional nulls alongside our statistically-matched shuffle; note our quantization result has the opposite sign (structured error MORE benign than matched null), which this paper does not answer.

> We demonstrate that KL divergence for Sparse Autoencoder (SAE) reconstruction errors are no longer pathologically high compared to the improved baseline. [...] When perturbing along the cov-random mixture or real mixture directions, the average KL divergence is generally closer to that of SAE(x). However, there is considerable variance depending on the layer.

**S12.C1 (central):** At matched L2 perturbation norm, direction structure dominates behavioral damage: isotropic random perturbations produce much smaller next-token KL than distribution-plausible directions (cov-random mixture, real mixture) or SAE(x) substitution, because isotropy weakens the effect on logits. Relative to our program: CONSISTENT-WITH our sealed result that perturbation-norm alone is flat while measured curvature ranks damage, and with our token-coherent vs iid corruption asymmetry — but their finding is descriptive (a null hierarchy), not predictive; our curvature instrument that ranks directions in advance remains unanswered by them. IMPORT: the null hierarchy isotropic < cov-matched < real-difference as a baseline ladder for PaliGemma activation-perturbation studies.

> Our results confirmed the original finding that substituting the base activation with the SAE reconstruction, SAE(x), changes the next token prediction probabilities significantly more than substituting an isotropically random point at the same distance ε (Figure 2). [...] Cov-random mixture directions influence the model's output more significantly than isotropic random directions [...] This aligns with the hypothesis that isotropy reduces the influence of perturbations on the model's logits.

**S12.C2 (central):** Perturbation directions that contain the negative of the original activation (−x_base, i.e., 'perturb from base toward another activation') systematically cause greater output change than directions excluding the original activation, so difference-style baselines conflate self-ablation with direction injection and overestimate damage; this is why Heimersheim & Mendel's earlier baseline was flawed. Relative to our program: an instrument-design gotcha we should IMPORT as a hard rule for every matched null we build (never include a −x component in the perturbation direction); adjacent to our RMSNorm radial-direction annihilation result since the −x_base component is partly the radial/self direction.

> On average, perturbation directions that include the negative original activation (−xbase) cause a greater change in the model output compared to those that do not include the original activation. [...] Heimersheim and Mendel [6]'s sensitive direction baselines were flawed in that the perturbation direction involved subtracting the original activation. We propose an improved baseline direction (called cov-random mixture) which does not use the original activation.

**S12.C3 (supporting):** End-to-end SAEs — trained explicitly to minimize output-KL rather than reconstruction error — do NOT yield feature directions with stronger causal effects on model outputs than traditional locally-trained SAEs (authors' hypothesis: e2e features are more isotropic). Relative to our program: CONSISTENT-WITH our family of dissociations showing reconstruction/training objectives fail to predict behavioral potency (our R²-vs-damage orders-of-magnitude result); it extends the bound from evaluation-by-reconstruction to evaluation-by-behavioral-training. IMPORT: a caution for any GRAIN/featurizer successor — optimizing a behavioral objective does not certify behaviorally-potent feature directions.

> Additionally, we find that end-to-end SAE features do not exhibit stronger effects on model outputs compared to traditional SAEs. [...] Our hypothesis for the explanation for this observation is that e2e SAE features perform worse because they are more isotropic.

**S12.C4 (supporting):** The behavioral potency of SAE feature directions depends on the sparsity hyperparameter: lower-L0 SAE feature directions exert greater influence on model output than higher-L0 ones (for local SAEs monotone; for e2e SAEs the L0 effect reverses sign between short and long perturbation lengths). Relative to our program: SUPPORTING evidence that feature-direction 'importance' is an artifact-sensitive quantity, not an intrinsic property — a confound to control (fix L0 or sweep it) if we ever compare featurizer directions on PaliGemma; also note their acknowledged limitation that mean-KL summary statistics may oversimplify curve shape.

> We also show that feature directions uncovered by SAEs have varying impacts on model outputs depending on the SAE's sparsity, with lower L0 SAE feature directions exerting a greater influence. [...] For e2e (and e2e+ds) SAEs, the behavior is more complex: the effect of L0 at small perturbation scales is the opposite of its effect at larger scales.

### S13 — A Universal Law of Robustness via Isoperimetry (Bubeck & Sellke, NeurIPS 2021)
*quality:* primary · *date:* 2021-05-26 (arXiv v1; NeurIPS 2021 Outstanding Paper; last revised 2022-12-23) · *status:* quote-extracted, votes-partial

**S13.C0 (central):** Universal law of robustness (main theorem): for any function class smoothly parametrized by p parameters (polynomial-size weights) on d-dimensional isoperimetric covariates, any model fitting n noisy training points below the noise level must have Euclidean Lipschitz constant Lip(f) >= Omega-tilde((eps/sigma) * sqrt(nd/p)); equivalently, O(1)-Lipschitz (smooth) interpolation requires p on the order of nd parameters, a factor d more than the p ~ n needed for mere interpolation. Bearing on our program: this is the theory anchor for banked result (4) — it makes the EXISTENCE of large worst-case activation/input sensitivity at sub-nd parameter scale a predicted-by consequence, so our novelty claim must be confined to the measured magnitude (700-9000x), its layer structure, and its alignment with the measured curvature spectra, not to the existence of adversarial witnesses.

> We prove that for a broad class of data distributions and model classes, overparametrization is necessary if one wants to interpolate the data smoothly. Namely we show that smooth interpolation requires d times more parameters than mere interpolation, where d is the ambient data dimension. [Formal statement: Lip(f) >= Omega-tilde(eps/sigma * sqrt(nd/p))]

**S13.C1 (central):** The load-bearing assumption is c-isoperimetry, a concentration-of-measure inequality: any bounded L-Lipschitz f: R^d -> R satisfies P[|f(x) - E f| >= t] <= 2 exp(-d t^2 / (2 c L^2)), i.e., typical deviations of a Lipschitz functional scale as L/sqrt(d) while worst-case is L — a sqrt(d) worst/typical gap. Import for us: this is the correct quantitative NULL for banked result (4) at matched perturbation norm. For PaliGemma-1 residual width d ~ 2048, sqrt(d) ~ 45, so our adversarial witnesses at 700-9000x typical EXCEED the Lipschitz-concentration null by 1-2 orders of magnitude — the excess implicates second-order/curvature terms (ratio ~ d * lambda_max / tr(H) under a quadratic model), which is consistent-with and integrates our bulk-plus-outlier activation-curvature result (1). Also a testable premise: massive-activation outlier dimensions (our result 7) are the named threat to isoperimetry of the activation measure; if PG1 activations fail approximate isoperimetry, the sqrt(d) null needs correction before use.

> for any bounded L-Lipschitz f: R^d -> R, and any t >= 0, P[|f(x) - E[f]| >= t] <= 2e^(-dt^2/(2cL^2))

**S13.C2 (supporting):** Scope/universality: the law is proved for ANY smoothly parametrized function class with polynomial-size weights and ANY covariate distribution satisfying isoperimetry — not just two-layer networks with Gaussian inputs, where it had been conjectured by Bubeck, Li and Nagaraj. Bearing on us: the theorem in principle covers a transformer readout viewed as a parametrized function of mid-stack activations, but ONLY if the activation distribution is isoperimetric — which our infra can test directly on cached PG1 activations (answerable-with-our-infra; ties to the gauge-dominant direction and outlier-dimension results).

> We prove this universal law of robustness for any smoothly parametrized function class with polynomial size weights, and any covariate distribution verifying isoperimetry. In the case of two-layers neural networks and Gaussian covariates, this law was conjectured in prior work by Bubeck, Li and Nagaraj.

**S13.C3 (supporting):** Binding condition: the roughness lower bound applies only to models that fit training data strictly BELOW the intrinsic label-noise level (the bound scales with the gap eps below noise sigma^2, via forced correlation with label noise). Models that stop at the noise floor escape the requirement. Import as a boundary condition: the law constrains interpolating/memorizing regimes, so it does NOT by itself predict worst-case activation fragility for a pretrained, non-interpolating frozen VLM — hence our result (4) is tagged consistent-with (concentration framing) rather than predicted-by (theorem), and any use of this theorem as a null for our fine-tuning-geometry result (5) must first establish the fine-tunes are in the below-noise-fitting regime.

> any function in this class that fits the data below the noise level must have (Euclidean) Lipschitz constant of order at least [Omega-tilde(eps/sigma * sqrt(nd/p))]

**S13.C4 (tangential):** Empirical calibration offered by the authors: for MNIST (n = 6x10^4, d = 784) robust below-noise-level models are attained at 2x10^5 - 3x10^6 parameters while the law predicts 10^6 - 10^7 (order-of-magnitude agreement), and they speculate robust ImageNet models require ~10^10 - 10^11 parameters — 'a couple orders of magnitude off in current scale.' Framing import for us: at current vision-stack scales the law expects non-robustness to worst-case perturbations, background-consistent with catastrophic adversarial activation witnesses in PG1's vision-language pipeline; it is a scale-based prediction our per-layer worst-case measurements could in principle refine (per-site effective n, d, p), though the paper offers no layer-resolved or activation-space version.

> robust models with accuracy below the noise level are attained with parameters somewhere in range 2x10^5 - 3x10^6, while law of robustness predicts 10^6 - 10^7 ... robust models for ImageNet do not exist yet simply because we are couple orders of magnitude off in current scale

### S14 — SAE reconstruction errors are (empirically) pathological (Gurnee, 2024)
*quality:* blog · *date:* 2024-03-29 · *status:* quote-extracted, votes-partial

**S14.C0 (central):** On GPT2-small, substituting an SAE reconstruction for the true activation degrades next-token predictions far more than substituting a random point at the SAME L2 distance: 2.2x-4.5x higher KL divergence for residual-stream SAEs and 0.9x-1.7x for attention-out SAEs. Bears directly on our result (3): matched-norm error statistics do not predict behavioral damage. Note the sign is opposite ours (structured SAE error is WORSE than matched-random, whereas our structured quantization error is MORE BENIGN than matched-shuffled) — jointly these show matched-norm random is an inadequate null in both directions. Tag: consistent-with our results; bounds the novelty of our 'reconstruction fidelity ≠ behavioral fidelity' framing (published 2024-03). Import: the ε-random substitution null, defined as 'ϵ-random substitution: xϵ is a random vector with ∥xϵ−x∥2=∥xSAE−x∥2=ϵ'.

> the KL divergence is significantly higher (2.2x - 4.5x) for the residual stream SAE reconstruction compared to the random perturbations and moderately higher (0.9x-1.7x) for attention out SAEs

**S14.C1 (central):** A norm-only control (rescaling the true activation to the SAE reconstruction's smaller norm while keeping its direction) produces almost zero KL divergence, isolating the pathology to the DIRECTION of the error rather than norm shrinkage. This is an importable control for our perturbation-geometry battery and is consistent-with our sealed result that direction-weighted curvature ranks perturbation damage where perturbation norm alone is flat.

> Most importantly, the SAE-norm substitution has an almost 0 KL divergence. This is important because it shows that the difference is not caused by the smaller norm (a known problem with SAEs) but the direction.

**S14.C2 (central):** SAE reconstruction errors systematically land in high-impact directions of activation space ('a bad part of the ϵ-ball') — i.e., the ϵ-ball is behaviorally anisotropic. Consistent-with our results (1) and (4) (activation-space anisotropy; worst-case vs typical at matched norm), but his structured-error factor (~2-4.5x) is orders of magnitude below our adversarial witnesses (700-9000x), placing typical SAE errors between random-typical and worst-case. Concrete unification test answerable with our infra: measure alignment of SAE error vectors with our Gauss-Newton/Fisher top eigenvectors — our curvature spectrum predicts which ϵ-ball directions are 'bad', which this post left as an open mechanism ('I am still not sure yet!').

> SAEs empirically make non-random pathological errors. In particular, SAE reconstructions are consistently on a bad part of the ϵ-ball

**S14.C3 (supporting):** The KL degradation is distribution-wide across tokens rather than driven by a few outlier tokens, so the pathology is not an attention-sink/BOS/outlier-token artifact. This bears on our result (7) (massive activations / dominant residual direction as ~gauge) and on our token-coherent vs iid corruption comparisons: the structured-error effect survives outside outlier positions.

> Observe the whole distribution is shifted, rather than a few outliers driving the mean increase.

**S14.C4 (supporting):** Scope bound: all experiments are on GPT2-small (Joseph Bloom's residual-stream SAEs at 32x expansion evaluated on 2M tokens, plus one other SAE family on the same model); the author flags replication on other models/SAE architectures as open. This means the VLM/multimodal case is unanswered by this source — our PaliGemma-1 evidence (including the FLENS finding that text-trained Gemma-Scope SAEs are OOD on the multimodal forward) is not covered, and our reconstruction-R²-vs-damage quantification on a frozen VLM remains ours.

> I conduct most of my experiments on Joseph Bloom's GPT2-small residual stream SAEs with 32x expansion factor on 2 million tokens

### S15 — Scaling and Evaluating Sparse Autoencoders (Gao et al., OpenAI, 2024)
*quality:* primary · *date:* 2024-06-06 · *status:* quote-extracted, votes-partial

**S15.C0 (central):** Gao et al. explicitly reject the sparsity-reconstruction frontier as the end goal of SAE evaluation and state that reconstruction error can miss behaviorally relevant features; they instead evaluate by patching reconstructed residual-stream activations into the forward pass and measuring downstream KL/cross-entropy. Relative to our results: CONSISTENT-WITH our banked result (3) as a qualitative anticipation — it bounds the conceptual novelty of bare 'reconstruction != behavior', but it contains NO quantitative magnitude (our orders-of-magnitude R^2-vs-damage dissociation) and NO statistically-matched perturbation control (our quantization-vs-shuffled result), so those claims remain ours. Import: the downstream-loss patching protocol as the canonical citation for behavioral gating of featurizers.

> "However, the end goal of autoencoders is not to improve the sparsity-reconstruction frontier (which degenerates in the limit)" (Section 4); "An autoencoder with non-zero reconstruction error may not succeed at modeling the features most relevant for behavior (Braun et al., 2024)." (Section 4.1, Downstream loss)

**S15.C1 (central):** MSE and downstream (behavioral) loss are non-interchangeable metrics: TopK autoencoders improve more on downstream loss than on MSE relative to prior methods, i.e., the two metrics assign different deltas/rankings to methods. This is ordinal-level evidence for the reconstruction-behavior dissociation our result (3) quantifies at matched R^2; CONSISTENT-WITH ours and importable as a published precedent that reconstruction-only evaluation misranks featurizers.

> "We find that k-sparse autoencoders improve more on downstream loss than on MSE over prior methods (Figure 5a)." (Section 2.3, TopK activation function)

**S15.C2 (supporting):** Even their flagship 16M-latent SAE trained on GPT-4 activations for 40B tokens, when substituted into GPT-4's forward pass, degrades language-modeling loss to the level of a model trained with only 10% of GPT-4's pretraining compute — a quantitative anchor that SOTA-scale reconstruction remains behaviorally very lossy. Import as a baseline/framing number for how much behavior high-quality reconstruction still loses (supports our bounds on SAE/featurizer evaluation-by-reconstruction, cf. FLENS OOD gotcha).

> "For example, when our 16 million latent autoencoder is substituted into GPT-4, we get a language modeling loss corresponding to 10% of the pretraining compute of GPT-4." (Section 4.1, Downstream loss); "we train a 16 million latent autoencoder on GPT-4 activations for 40 billion tokens" (Section 1)

**S15.C3 (supporting):** SAE reconstruction scaling fits require an irreducible loss term (y = alpha*x^beta + e): a component of activation structure is not captured even in the large-latent-count limit. CONSISTENT-WITH our bulk-plus-outlier activation picture (a dense bulk component not compressible into sparse features); importable as a null/functional form when fitting reconstruction scaling on PaliGemma activations.

> "Scaling laws sometimes include an irreducible loss term e, such that y=αx^β+e (Henighan et al., 2020)." and "including an irreducible loss term substantially improves the quality of our fits" (Section 3.1.3, Irreducible loss)

**S15.C4 (tangential):** The L1 sparsity penalty systematically shrinks activations toward zero while the TopK activation is not impacted by activation shrinkage — an instrument-hygiene fact justifying our GRAIN BatchTopK featurizer choice, since shrinkage would bias any reconstruction-based featurizer comparison.

> "A major drawback of the L1 penalty is that it tends to shrink all activations toward zero (Tibshirani, 1996)." (Section 5.1, titled "TopK prevents activation shrinkage"); "TopK is not impacted by activation shrinkage" (Section 5.1)

### S16 — When Attention Sink Emerges in Language Models (Gu et al., ICLR 2025 Spotlight)
*quality:* primary · *date:* 2024-10-14 (v1); 2025-03-02 (v2); ICLR 2025 Spotlight · *status:* quote-extracted, votes-partial

**S16.C0 (central):** Attention sink functions as a key bias that stores extra attention mass while being non-informative and not contributing to value computation — i.e., the sink slot is functionally inert rather than semantically load-bearing. Relative to our results: consistent-with (external, independent support for treating the dominant sink/massive-activation residual direction as ~gauge); import the 'key-bias' framing plus its falsifier (measure the sink token's value-path contribution — if large, both their claim and our gauge reading fail).

> Most importantly, we find that attention sink acts more like key biases, storing extra attention scores, which could be non-informative and not contribute to the value computation.

**S16.C1 (central):** The sink is (at least partially) caused by softmax's sum-to-one normalization: replacing softmax with non-normalizing attention (sigmoid attention without normalization) prevents attention sinks from emerging in LMs trained up to 1B parameters. This ties the sink to exactly the softmax row-shift/normalization structure we exploit as measurement invariance — it predicts the dominant direction is architecture-induced (a place to dump mandatory probability mass), not data-semantic. Consistent-with our gauge interpretation; import as the causal-origin citation and as a bound on novelty for any claim that the sink direction is 'discovered' structure.

> After relaxing such dependence by replacing softmax attention with other attention operations, such as sigmoid attention without normalization, attention sinks do not emerge in LMs up to 1B parameters.

**S16.C2 (central):** The sink token carries massive hidden-state activations (ℓ2-norm of the first token's hidden state significantly larger than other tokens, from early blocks onward) while its key/value norms are small, and the sink persists even on random-token inputs — an input-agnostic, content-free carrier. Directly bears on our item (7): supports reading the dominant residual direction as an input-agnostic near-constant carrier (~gauge), and supplies an importable null (random-token inputs) for testing input-agnosticity of any candidate 'special' direction in PaliGemma-1.

> the ℓ2-norm of 𝒉₁ˡ is significantly larger than that of other tokens 𝒉ₜ≠₁ … attention sink still exists when the inputs are random tokens instead of natural language

**S16.C3 (supporting):** Interventional witness: adding explicit learnable key biases k* makes the first-token sink disappear and relocates the attention mass onto the bias, whereas value-only biases do not — the architecture recreates the sink wherever a free key is available. Importable as an intervention/null design (a 'sink-relocation' control) for our claims about the gauge direction; it is the intervention-beats-null standard our program requires before treating the sink as a bias absorber.

> as long as there are key biases 𝒌∗l,h, attention sink disappears on the first token but on the biases

**S16.C4 (supporting):** Attention sink emerges only after effective optimization on sufficient pre-training data, with sink position set by loss function and data distribution (and emergence delayed/weakened at smaller learning rates per their LR sweeps). Bears on our fine-tuning-geometry item (5): the sink/massive-activation structure is pretraining-established, predicting it should sit in the conserved/never-touched subspace across our 24 fine-tunes — a concrete, unanswered-by-us test runnable on cached weights with existing infra.

> We highlight that attention sink emerges after effective optimization on sufficient training data. The sink position is highly correlated with the loss function and data distribution.

### S17 — Massive Activations in Large Language Models (Sun et al., 2024)
*quality:* primary · *date:* 2024-02-27 · *status:* quote-extracted, votes-partial

**S17.C0 (central):** Massive activations function as constant biases, not information carriers: replacing them with their empirical means leaves LLaMA2-7B WikiText perplexity unchanged (5.47 -> 5.47; zero-shot acc 68.95% -> 68.94%), while zeroing the same few activations is catastrophic (7B ppl -> inf; 13B ppl 4.88 -> 5729, acc 71.94% -> 37.50%; Table 3). [Predicted-by precedent for our LATABLATE non-removable rank-1 constant-shift result; imports a mean-substitution null and a mean-freeze instrument for the dominant residual direction — its fluctuation is ~gauge, its mean is structural.]

> Setting them to their mean values does not hurt the model, suggesting their role is equivalent to simple constant biases.

**S17.C1 (central):** Massive activations are extremely rare and live at fixed, input-agnostic coordinates that are near-constant across inputs and depth: in LLaMA2-7B they sit in feature dimensions 1415 and 2533 (top value ~2622 vs median activation 0.2; mean 2556.8 +/- 141.0 across inputs), first appear at layer 2 and remain nearly constant until layer 30. [Huge-mean/tiny-variance coordinates define exactly the regime where variance-based and curvature-based orderings of directions must diverge — bears on our Fisher-eigenvalue ~ variance^0.75 sublinear scaling and on the flat mid-stack curvature profile.]

> These activations are also extremely rare, often numbering fewer than 10 among tens of millions of total activations. ... In LLaMA2-7B, massive activations first appear in layer 2 and remain nearly constant values until layer 30.

**S17.C2 (central):** Massive activations cause attention probabilities to concentrate on their associated tokens (start token plus delimiter tokens, not only token 0), injecting an implicit bias term into self-attention output — an extension of the attention-sink phenomenon. [This is the mechanism that couples the dominant residual direction to softmax normalization: attention-sink mass means the direction is not pure gauge under our softmax row-shift/key-shift invariance — it sets the partition function for sink tokens.]

> Our findings extend the observations from 'attention sinks' (Xiao et al., 2023b)—we demonstrate that LLMs allocate excessive attention to more than just the first token...

**S17.C3 (supporting):** Massive activations dominate the LayerNorm/RMSNorm denominator: the norm is almost determined by the few massive coordinates, so normalization pushes all normal values toward zero while preserving the outlier structure in the normalized feature. [Directly bears on our RMSNorm scale-invariance / radial-direction-annihilation instrument: the massive direction largely sets the radius, so radial gauging and massive-coordinate fluctuation interact and must be disentangled before claiming either is inert.]

> almost determined by these few massive activations. The large denominator will push all normal values to zero while preserving the outlier nature.

**S17.C4 (supporting):** Training GPT-2 from scratch with explicit learnable attention bias vectors (k', v' concatenated to K/V) eliminates massive activations entirely at matched convergence perplexity (3.04 for default, sink-token, and explicit-bias variants), whereas the default and sink-token variants retain them. [Causal evidence that massive activations exist to implement a missing attention bias — imports the framing that the dominant direction is a functional architectural workaround, so its presence/absence is architecture-conditional, not universal.]

> Notably, in GPT-2 with explicit attention biases, massive activations disappear, as compared to the default GPT-2 and one with a sink token.

### S18 — QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (Ashkboos et al., NeurIPS 2024)
*quality:* primary · *date:* 2024-03-30 (arXiv v1); revised 2024-10-29 (v2) · *status:* quote-extracted, votes-partial

**S18.C0 (central):** Exact rotation gauge of the residual stream: in RMSNorm transformers, any orthogonal matrix Q can be absorbed into the weights so that all between-block (residual) activations are rotated with exactly zero change to model output, via RMSNorm scale invariance (RMSNorm(X) = RMSNorm(X Q^T) Q). CONSISTENT-WITH and extends our banked invariance infrastructure (RMSNorm scale invariance, softmax shifts): it adds a full O(d) gauge group on the residual stream, not just scale. IMPORT as an instrument/null: any coordinate-basis claim about outlier dimensions or a dominant residual direction in PaliGemma-1 must be restated rotation-covariantly (variance/curvature spectra survive the gauge; coordinate identities do not). BOUNDS a novelty claim: 'the dominant direction is ~gauge' is partially anticipated — QuaRot establishes the basis is gauge, though not that the direction itself is functionally inert.

> The computational invariance theorem (Ashkboos et al., 2024, Theorem 1) states that the weights and between-block activations in a transformer can be transformed using an orthogonal matrix with no change to the model output.

**S18.C1 (central):** Massive-activation outliers in the hidden state are removable by an output-preserving rotation (randomized Hadamard incoherence processing): after rotating, no channels need higher-precision retention. Falsifiable on our infra: apply a random Hadamard gauge to PaliGemma-1 residual activations and check that max-coordinate/Frobenius (mu-incoherence, defined in the paper as max(W) <= mu * ||W||_F / sqrt(mn)) collapses while outputs are bit-identical up to numerics. CONSISTENT-WITH our result (7) that the dominant residual direction is ~gauge in the coordinate sense. Caveat for our program: rotation redistributes coordinates but preserves the covariance/Fisher eigenstructure, so our bulk-plus-outlier EIGENVECTOR findings are not gauged away by this result — the two claims live at different levels and should be kept explicitly distinct.

> QuaRot rotates LLMs in a way that removes outliers from the hidden state without changing the output, making quantization easier.

**S18.C2 (supporting):** End-to-end 4-bit quantization of all weights, activations, and KV cache is near-lossless once outliers are rotated away: LLaMa2-70B loses at most 0.47 WikiText-2 perplexity and retains 99% of zero-shot performance. CONSISTENT-WITH our result (3) that quantization error is far more benign than statistically-matched shuffled error, and supplies a mechanism hypothesis to test: the benignity of quantization noise is largely mediated by how it projects onto outlier coordinates/directions — after incoherence processing even crude rounding is tolerable. IMPORT as a baseline: incoherence-processed 4-bit RTN is the right 'benign perturbation' reference arm for our token-coherent vs iid corruption ladder.

> Our 4-bit quantized LLaMa2-70B model has losses of at most 0.47 WikiText-2 perplexity and retains 99% of the zero-shot performance.

**S18.C3 (supporting):** Calibration-free round-to-nearest quantization becomes viable after rotation: QuaRot-RTN 4-bit reaches 8.37 ppl on Llama2-7B (FP16 = 5.47; Table 3) and is lossless at 6/8 bits, whereas the non-rotated smoothing baseline SmoothQuant-RTN sits at 83.12 ppl (Table 1) — an order-of-magnitude gap in degradation attributable to outlier handling rather than error norm. CONSISTENT-WITH our result that perturbation damage is direction-structured (norm-matched errors differ enormously in behavioral damage); the paper never runs a norm-matched control, so our matched-shuffle null remains unanswered-by-them and our novelty there stands.

> QuaRot can provide lossless 6 and 8 bit Llama-2 models without any calibration data using round-to-nearest quantization.

**S18.C4 (supporting):** Outlier-sensitive sites are localized to specific interfaces — the FFN down-projection input and attention keys/values — and the query/key rotation must be applied head-wise post-RoPE ('We insert a Hadamard operation into the feed-forward network, before the down-projection matrix'; keys and values are 'known to suffer from outliers'). CONSISTENT-WITH our reader-visible-KV adjudication convention and our ATLAS post-RoPE-as-counter-rotation instrument; IMPORT as a site map: their online-Hadamard insertion points enumerate exactly which interfaces break the global O(d) gauge (RoPE and per-head structure), i.e., where our RoPE frequency-graded coherence analysis has non-gauge content.

> we use online head-wise Hadamard rotation to rotate both the queries and keys

### S19 — Vision Transformers Don't Need Trained Registers (Jiang et al., NeurIPS 2025 Spotlight)
*quality:* primary · *date:* 2025-06-09 (v1); 2025-10-25 (v5); NeurIPS 2025 spotlight · *status:* quote-extracted, votes-partial

**S19.C0 (central):** A sparse, image-independent set of ~5-10 MLP 'register neurons' located in layers before outlier emergence (outliers appear after layer 6's MLP in OpenCLIP ViT-B/16) is causally responsible for the high-norm outlier tokens in multiple pretrained ViTs (CLIP, DINOv2) — i.e., the massive-activation/outlier phenomenon is generated by a low-dimensional, content-independent mechanism, not by distributed image-dependent computation. Bears on item (7): consistent-with our finding of a dominant ~gauge residual direction; imports a detection instrument (top-k neurons by mean activation at outlier positions) runnable on PaliGemma-1's SigLIP encoder with our infra.

> a sparse set of neurons is responsible for concentrating high-norm activations on outlier tokens, leading to irregular attention patterns and degrading downstream visual processing ... just five MLP neurons exhibit consistently high contributions at the top outlier patch ... Figure 2 shows that outliers appear after the MLP of layer 6 in OpenCLIP.

**S19.C1 (central):** The outlier/massive-activation direction is movable but NOT removable: zeroing the 10 register neurons in OpenCLIP ViT-B/16 drops ImageNet-1k zero-shot accuracy from 70.4% to 55.6%, whereas shifting the same high-norm activations into an additional untrained token preserves accuracy (71.3% vs 71.3%, Table 3) and improves dense tasks. This is consistent-with our LATABLATE lesson (low-rank constant shift entangled with readout is not removable) and bounds the '~gauge' framing of the dominant residual direction: it is gauge with respect to WHERE it lives (which token carries it), not WHETHER it exists — deletion is a damaging perturbation, relocation is a null.

> To test this, we zero-out the 10 register neurons in OpenCLIP ViT-B/16 and observe a drop in IN1k zero-shot performance from 70.4% to 55.6%.

**S19.C2 (central):** The paper states an exact analytical gauge condition for behavioral inertness of a high-norm token: if the register-neuron direction u1 and its amplified MLP-output row u2 both lie in ker(W_in^(2)T) ∩ ker(W_head^T), a token aligned with u1 becomes an attention sink and the attention layer contributes nothing to the output. This is a kernel-membership (readout-annihilation) criterion directly analogous to our RMSNorm radial-direction annihilation and softmax-shift invariances used as measurement infrastructure; importable as a concrete test — measure kernel alignment of PaliGemma-1's dominant residual direction against downstream readout maps to adjudicate how close to exactly-gauge it is.

> If both u₁,u₂∈ker(W_in^(2)⊤)∩ker(W_head⊤) and a token x_s is aligned with u₁, i.e., x_s^(0)=βu₁ for some β>0, then x_s becomes an attention sink and the attention layer has no contribution to the model's output.

**S19.C3 (supporting):** Register neurons implement the functional equivalent of explicit attention bias terms (Corollary 1) — the attention-sink token acts as a learned realization of a softmax bias/shift degree of freedom. This connects the massive-activation literature to our item (2) softmax row-shift/key-shift invariance infrastructure: the sink occupies exactly the gauge freedom our invariance analysis identifies, predicting that sink-carrying directions should appear in our measured null/invariant subspaces rather than in curvature-outlier eigenvectors.

> the contribution of register neurons is equivalent to the attention mechanism with explicit bias terms

**S19.C4 (supporting):** The test-time register intervention transfers to a frozen off-the-shelf VLM (LLaVA-Llama-3-8B with CLIP ViT-L/14): benchmark average is exactly preserved (46.2 -> 46.2 across 8 VLMEvalKit benchmarks) while attention-based text-to-image attribution becomes cleaner. For our frozen-PaliGemma-1 program this imports a ready-made, behavior-preserving intervention baseline: a relocation-null against which any claimed 'this outlier direction is load-bearing' result must be compared, using only forward-pass infra we already have.

> Adding a test-time register to the image encoder of a VLM preserves performance on several multimodal benchmarks ... adding a test-time register removes outliers and results in more interpretable text-to-vision attribution

### S20 — Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures (Eschenhagen et al., NeurIPS 2023, arXiv 2311.00636)
*quality:* primary · *date:* 2023-11-01 (v1; v2 2024-01-11; NeurIPS 2023) · *status:* quote-extracted, votes-partial

**S20.C0 (central):** K-FAC for linear weight-sharing layers (transformers, CNNs, GNNs) comes in exactly two flavours — K-FAC-expand and K-FAC-reduce — and each is EXACT only for deep linear networks with a Gaussian likelihood in its respective setting (reduce additionally requires scaled-sum aggregation). This is the theoretical null condition under which Kronecker factorization is not an approximation; PaliGemma-1 (nonlinear, non-Gaussian likelihood) satisfies none of these conditions, so our measured Kronecker failure (rho 0.10 vs exact) is consistent-with this framework rather than contradicting it. Import: the expand/reduce taxonomy as instrument vocabulary — any K-FAC comparison we report must state which flavour and which setting (expand = N*R loss terms, reduce = aggregation over the shared dimension) was tested, since the two differ in what independence they assume across the sequence dimension.

> We show that they are exact for deep linear networks with weight-sharing in their respective setting. [...] Proposition 1: For layer ℓ of a deep linear network defined as in Equation 8 and a Gaussian likelihood with p.d. covariance matrix Σ∈ℝ^{C×C}, K-FAC-expand is exact in the expand setting. Proposition 2: For layer ℓ of a deep linear network (Equation 8), a Gaussian likelihood with p.d. covariance matrix Σ∈ℝ^{C×C}, and a scaled sum aggregation function, K-FAC-reduce is exact in the reduce setting.

**S20.C1 (central):** The paper explicitly states that K-FAC exactness fails even for SIMPLISTIC transformer models because dot-product attention directly correlates elements across the weight-sharing (sequence) dimension — i.e., the independence assumption underlying Kronecker factorization is structurally violated by attention. Relative to our banked result (6): this PREDICTS the direction of our finding (Kronecker independence should fail on a transformer VLM) but not its magnitude; it bounds our novelty claim to the quantitative measurement (rho 0.10 vs exact on a real VLM's activation curvature), not to the existence of the failure. Import: cite this as the mechanism (attention-induced cross-token correlation) when reporting why K-FAC fails on PaliGemma-1, and as motivation for measuring rather than assuming Kronecker structure.

> However, it does not even hold for simplistic transformer models since the dot-product attention mechanism in transformers directly correlates elements across the weight-sharing dimension; we discuss this in more detail in Appendix B.

**S20.C2 (supporting):** The paper's empirical evaluation of K-FAC on transformers is optimization-speed only (steps/wall-clock to a fixed validation target: 50-75% of a first-order reference), with NO quantitative measurement of Kronecker approximation error against the exact GGN/Fisher on any nonlinear network. This leaves our approximation-fidelity measurement (rho 0.10 vs exact curvature on PaliGemma-1) unanswered by the canonical K-FAC-for-transformers reference — the fidelity question and the optimization-utility question are decoupled, and K-FAC can accelerate training while being a poor curvature estimate.

> However, both variations are able to reach a fixed validation metric target in 50-75% of the number of steps of a first-order reference run, which translates into a comparable improvement in wall-clock time.

**S20.C3 (supporting):** Empirically, the choice between K-FAC-expand and K-FAC-reduce makes little difference when training a graph neural network and a vision transformer — despite the two making different independence assumptions across the weight-sharing dimension. Caveat for import: this insensitivity is measured on TRAINING outcomes, not on curvature fidelity, so it does not license treating the two flavours as interchangeable in our fidelity comparisons; but it does mean an optimization-based defense of Kronecker structure cannot discriminate between the two assumption sets.

> Finally, we observe little difference between these two K-FAC variations when using them to train both a graph neural network and a vision transformer.

**S20.C4 (tangential):** K-FAC-reduce is generally computationally cheaper than K-FAC-expand (per-layer cost O(N·P_in(P_in+R)) vs O(NR·P_in^2), i.e., reduce avoids the factor-R blowup in the quadratic term), which the authors exploit for marginal-likelihood hyperparameter selection on a Wide ResNet. Relevant only as a cost consideration if we ever scale a Kronecker baseline across PaliGemma-1's full stack.

> Notably, K-FAC-reduce is generally faster than K-FAC-expand, which we leverage to speed up automatic hyperparameter selection via optimising the marginal likelihood for a Wide ResNet.

### S21 — Attention Sinks Induce Gradient Sinks (arXiv 2026-03)
*quality:* primary · *date:* 2026-03-18 (v1); revised 2026-05-06 (v2) · *status:* quote-extracted, votes-partial

**S21.C0 (central):** Under causal masking, attention sinks induce 'gradient sinks': the backward signal concentrates on the sink token (token 0), quantified by a gradient-sink ratio R_GS(0) ~40x in a scratch-trained 0.3B LLaMA-style baseline. Bears directly on our activation-space gradient/Fisher instrument: per-token gradient concentration at sequence position 0 is a confound/null we should stratify for in our residual-stream GN/Fisher spectra (our bulk-plus-outlier structure could partially load on token position). Tag: consistent-with our ends-heavy curvature structure; import = a token-position-stratified null, measurable with our existing matrix-free infra.

> Empirically and theoretically, we show that under causal masking, attention sinks can induce pronounced gradient concentration, which we term gradient sinks.

**S21.C1 (central):** The RMSNorm Jacobian attenuates backpropagated gradients in inverse proportion to input norm — their Theorem 2 bounds ||J_rms(x)||_op <= ||gamma||_inf / rms(x) — so massive activations function as adaptive regulators that damp localized gradient pressure. This extends our RMSNorm scale-invariance/radial-annihilation measurement infrastructure with the complementary radial-GAIN fact, and supplies a concrete candidate mechanism for our banked sublinear Fisher-eigenvalue ~ activation-variance^0.75 scaling (curvature picks up ~1/rms(x)^2 through the norm Jacobian, partially offsetting variance growth). Falsifiable on our infra by regressing per-token/per-direction curvature against rms(x). Tag: consistent-with, mechanism-candidate for our result (8); bounds any novelty claim that the sublinearity is unexplained.

> Since the RMSNorm Jacobian attenuates gradients roughly in inverse proportion to input norm, massive activations can be understood as adaptive regulators of this localized gradient pressure during training.

**S21.C2 (central):** In pre-norm transformers the massive-activation magnitude is approximately forward-gauge — sublayers see normalized inputs, so the large residual norm has only an indirect forward role — while being load-bearing in the backward pass. This is the paper's premise and directly adjudicates our item-(7) framing of the dominant residual direction as ~gauge: it says gauge-in-function but NOT gauge-in-training-dynamics (and hence not gauge for curvature measurement, since Fisher/GN involves the same Jacobians). Tag: consistent-with our gauge treatment forward; refines/bounds it backward — we should not extend the gauge claim to gradient/curvature quantities without the RMSNorm-Jacobian correction.

> in pre-norm Transformers, large residual-stream norms play only an indirect forward role because sublayers operate on normalized inputs

**S21.C3 (central):** Causal dissociation of attention sinks from massive activations: V-scale (rescaling backpropagated gradients on the value path during pretraining) suppresses massive activations and weakens the gradient sink (median R_GS(0) drops from roughly 40.3 to 5.6 in the 0.3B model) while attention sinks are preserved or slightly strengthened. Falsifiable by retraining with V-scale and measuring AS metrics vs max-activation magnitudes. Bears on our program as an interventional existence proof that the dominant massive-activation direction is a training artifact removable without forward-function damage — consistent-with our ~gauge reading; import = an interventional baseline/null for claims that the dominant direction is functionally necessary.

> Across both model scales, V-scale preserves strong AS behavior and in several layers even slightly strengthens it.

**S21.C4 (supporting):** Suppressing massive activations improves quantized and long-context inference: V-scale models show positive gains across precisions (SmoothQuant W8A8, BNB, GPTQ, AWQ W4A16) and context lengths on Needle-in-a-Haystack, largest in the YaRN-extended 8192-token setting. Tag: consistent-with our banked result that activation-quantization susceptibility is governed by outlier/coherent structure rather than raw error norm (our result 3); supporting evidence on the practical leg (activation-space susceptibility) but obtained by retraining, which is outside our frozen-model regime.

> V-scale shows positive gains in every listed precision, quantization method, and context length, with the largest gains appearing in the YaRN-extended 8192-token setting.

### S22 — Traces of Class/Cross-Class Structure Pervade Deep Learning Spectra (Papyan, JMLR 2020)
*quality:* primary · *date:* 2020-08-27 (arXiv v1); JMLR 21(252):1-64, 2020 · *status:* quote-extracted, votes-partial

**S22.C0 (central):** The bulk-plus-outlier structure of deepnet Fisher/Gauss-Newton spectra is generated by class/cross-class structure with exact predicted counts: C outliers from the between-class term (G_class), a ~C^2 set from the cross-class term (G_cross) organized as a three-level hierarchy (bulk, C(C-1) minibulk, C-1 larger outliers, 1 top outlier), and the main bulk from the within-class term (G_within). PREDICTED-BY anchor for our result (1) bulk-plus-outlier activation-space spectra — but Papyan's spectra are w.r.t. WEIGHTS and feature/gradient covariances, not residual-stream activations, which preserves our activation-space delta. IMPORT: a falsifiable null — test whether our activation-GN outlier counts track output-class/vocabulary structure (count outliers vs C); if they do, our outliers are class-means structure, not something new.

> The C outliers attributable to Gclass, C^2 outliers attributable to Gcross and bulk attributable to Gwithin ... A bulk; C(C-1) eigenvalue outliers ... C-1 eigenvalue outliers situated at still larger amplitudes; and A single isolated outlier larger still.

**S22.C1 (central):** The ratio of outliers to bulk in the Fisher information matrix spectrum is provably predictive of misclassification (theorem for multinomial logistic regression). This is the closest published precedent to our sealed result that measured activation-curvature ranks perturbation damage where perturbation-norm is flat — tag ours CONSISTENT-WITH (not predicted-by: his statistic is a weight/logit-space Fisher outlier/bulk ratio predicting misclassification in logistic regression; ours is activation-space curvature ranking perturbation damage in a frozen VLM). BOUNDS our novelty claim: 'Fisher-spectral statistics carry behavioral predictivity' is not new per se; the activation-space, perturbation-damage, matched-norm form is. IMPORT: the outlier/bulk ratio as a comparison baseline statistic for our damage-ranking result.

> we prove the ratio of outliers to bulk in the spectrum of the Fisher information matrix is predictive of misclassification, in the context of multinomial logistic regression

**S22.C2 (supporting):** In the decomposition H = G + E, the spectral outliers of the full training-loss Hessian are attributable to the Gauss-Newton term G (knockout of G eliminates them) while the bulk originates largely from E. CONSISTENT-WITH and instrument-validating for our program: our matrix-free GN/Fisher instrument (which never forms H) captures exactly the outlier structure that matters; falsifiable on our infra by computing both and knocking out G. IMPORT: legitimates reporting GN/Fisher outliers as the Hessian's outliers; also a caution that bulk-level statements from GN alone under-count the E-driven bulk.

> Knocking out G eliminates the outliers in the spectrum; the outliers in the Hessian are attributable to G ... The bulk originates largely from E

**S22.C3 (supporting):** KFAC's Kronecker-factored approximation is structurally deficient — it fails to represent the class/cross-class second-moment structure — and the paper proposes an explicit correction to KFAC. PREDICTED-BY anchor for our banked result (6) that K-FAC Kronecker independence fails badly on PaliGemma-1 (rho 0.10 vs exact): Papyan documented in 2020 that KFAC misses real curvature structure, bounding the novelty of 'K-FAC fails' per se; our delta is the magnitude quantification (rho 0.10) on a VLM residual stream rather than a classifier. IMPORT: his corrected-KFAC construction as a candidate improved baseline/null against our exact matrix-free spectra.

> we propose a correction to KFAC, a well-known second-order optimization algorithm for training deepnets

**S22.C4 (supporting):** Spectral/class structure evolves systematically with depth: networks gradually separate class-distinctive information from class variability and drive class means toward orthogonality with depth. CONSISTENT-WITH framing for our depth profile (curvature outliers at network ends, flat mid-stack): predicts depth-dependent reorganization of the outlier subspace and gives a concrete measurable (class-mean orthogonality vs layer) we can compute on cached activations. IMPORT: a depth-resolved eigenvector-alignment analysis (his G_class/G_within split per layer) as a framing and null for why our outliers concentrate at the ends.

> we demonstrate how, gradually with depth, a network is able to separate class-distinctive information from class variability, all while orthogonalizing the class-distinctive information ... the deepnet finds features whose class means are increasingly closer to orthogonal

### S23 — What Does It Mean to Be a Transformer? Insights from a Theoretical Hessian Analysis (Ormaniec et al., ICLR 2025)
*quality:* primary · *date:* 2024-10-14 (v1); 2025-03-17 (v2); published at ICLR 2025 · *status:* quote-extracted, votes-partial

**S23.C0 (central):** Softmax is the architectural cause of Q/K/V Hessian block heterogeneity: in a single-block GPT-2 at initialization, query-block Hessian entries are about two orders of magnitude smaller than value-block entries, and replacing softmax with linear self-attention makes block-entry magnitudes homogeneous (Fig 1, Fig 4, section 4.1). Bears on our program: consistent-with and mechanistically explains our K-FAC Kronecker-independence failure (rho 0.10) — their derived query/key blocks have softmax-derivative matrices Z1/Z2 sandwiched inside so they are not Kronecker-factorable, while the value outer-product block alone is an exact Kronecker product (structurally identical to an MLP block). Import: the linear-attention control as a null for attributing curvature heterogeneity to softmax, and a principled reason K-FAC should fail specifically on attention parameters.

> Figure 4 empirically demonstrates that removing softmax from self-attention makes the magnitudes of the Hessian entries more homogeneous across blocks. For the classical attention (see also fig. 1a), we see that the distribution of Hessian block entries varies between query and value blocks—the entries of the query block are two orders of magnitude smaller than the entries of the value block.

**S23.C1 (central):** Hessian data-dependence is block-heterogeneous with exact polynomial exponents: the outer-product (Gauss-Newton) Hessian's query/key diagonal blocks scale as O(X^6) in the input embeddings versus O(X^2) for the value block (eq. 5), and these growth rates were empirically verified to transfer from the single-layer MSE theory to cross-entropy loss and a full Transformer block (Fig 3: value block follows sigma^2, query block sigma^5). Bears on our banked result (8) that activation-Fisher eigenvalues scale sublinearly with activation variance (~variance^0.75): their object is weight-space curvature versus global input scale (strongly superlinear), ours is activation-space curvature across residual directions (sublinear) — a contrast baseline that must not be conflated with ours, and their sigma-sweep is an importable instrument for separating the two.

> The most data-dependent blocks are the key and query ones. For the outer-product Hessian Ho, each key and query weight contributes a cubic dependence on X while value weight matrix WV brings a linear dependence on X.

**S23.C2 (central):** The self-attention Hessian's data terms are exactly functions of attention-distribution central moments (the paper claims priority on this), and sparse/one-hot attention rows collapse the query-key Hessian contribution because the second and third central moments of a one-hot attention distribution are zero. Bears on our massive-activations/attention-sink axis (7): predicts that sink-dominated heads (near-one-hot rows onto the sink token) contribute approximately zero query-key curvature — a concrete, falsifiable prediction testable with our matrix-free GN infra on frozen PaliGemma, linking attention-sink prevalence to the flat mid-stack curvature profile. Import: an attention-entropy-vs-curvature null.

> If instead, the attention matrix is sparse and some tokens attend to only one token (attention row is a one-hot vector), the contribution of the query-key part of the Hessian diminishes because the second and third central moment matrices of such one-hot self-attention distributions equal zero.

**S23.C3 (supporting):** The functional (non-Gauss-Newton) Hessian's value diagonal block is exactly zero (Theorem 3.2), so for value-type parameters the full Hessian equals the outer-product/Gauss-Newton part exactly; furthermore, ignoring the residual term, the outer-product Hessian dominates the full Hessian for large X. Bears on the validity scope of our GN/Fisher-as-curvature instrument: GN=Hessian is exact for linear-readout (value-like) parameters but not guaranteed for query/key, where functional terms scale as O(X^5). Import: a caveat delimiting where our GN spectra can be read as full-Hessian spectra.

> The block-heterogeneous dependence is also visible in the functional Hessian Hf, which includes an additional dependence on X through the residual δXY. If we ignore δXY, then the outer-product Hessian dominates the Hessian for large X.

**S23.C4 (supporting):** Pre-LN placement reduces inter-block Hessian data-growth heterogeneity: with Pre-LN, the measured Frobenius-norm growth exponents of query vs value blocks versus input scale sigma become much closer than without layer norm (Fig 3b vs 3a, section 4.3). Bears on our RMSNorm scale-invariance/gauge infrastructure (2): consistent-with normalization annihilating radial sensitivity; in pre-RMSNorm Gemma/PaliGemma, curvature scaling with activation magnitude should be partially equalized across blocks, relevant context when interpreting our flat mid-stack curvature and the dominant ~gauge residual direction.

> We verify that Pre-LN indeed addresses the block-heterogeneity w.r.t. data growth rates—the difference between the trend exponent in the two compared blocks is much smaller than in fig. 3.

### S24 — Closed-Form Hessian Spectra for Self-Attention (OpenReview XfO8npR1fb, ICLR 2026 submission)
*quality:* primary · *date:* 2025-09-20 (ICLR 2026 submission; last modified 2026-02-11; decision 2026-01-26) · *status:* quote-extracted, votes-partial

**S24.C0 (central):** The paper derives closed-form parameter-space Hessian eigenvalues for a single-head self-attention layer (arbitrary sequence length, embedding dim=1) and claims the Hessian condition number is sensitive to query/key matrix norms and to the presence of attention sinks, with the sink-to-outlier-eigenvalue link empirically verified in a full GPT-2 Transformer (their Figure 6, per author rebuttal: 'in Section 3.3 (lines 335-346), we discuss a link between attention sinks and loss Hessian eigenvalues... we empirically verify this connection in a full Transformer in Figure 6'). Relative to our results: consistent-with our item 7 (attention-sink/dominant residual direction); their object is the WEIGHT Hessian, not our activation Fisher, so no direct overlap with our sealed activation-curvature results and no bound on that novelty claim. Import: a theory-grounded hypothesis-to-kill — test whether sink/dominant-direction presence amplifies outliers in OUR activation-Fisher spectra on PaliGemma (answerable with existing matrix-free infra).

> Our results reveal a previously undiscovered `paired' structure of outlier eigenvalues, a cell-wise decomposition of the Hessian spectrum with ReLU, and the sensitivity of the Hessian condition number to the query and key matrix norms, as well as the presence of attention sinks.

**S24.C1 (central):** GGN (Gauss-Newton) approximates the full Hessian's largest eigenvalue WORSE in Transformers than in MLPs, validated only on GPT2-124M pretraining (their Figure 5); stated mechanism: softmax's strong nonlinearity inflates the functional Hessian (full Hessian minus GGN remainder) — 'This leads to a larger contribution from the functional Hessian and a weaker contribution from the GGN.' Relative to our results: consistent-with our finding that standard curvature approximations degrade on this architecture (K-FAC Kronecker independence rho 0.10 vs exact), though in parameter space; it does NOT contradict our sealed result (GN curvature ranks perturbation damage) since that is a different inference than GN approximating H. Import: a caution/null for any claim that our GN/Fisher activation spectra proxy the full activation Hessian — the softmax functional-Hessian term is the named gap. Caveat: a reviewer notes this claim 'is based only on GPT2 experiments with limited analysis of the underlying mechanisms.'

> we hypothesize that the GGN provides a poorer approximation of the Hessian's largest eigenvalue in Transformers compared to MLPs, based on the structure of the self-attention Hessian eigenvalue expressions. We present the experiment validating this hypothesis in Figure 5.

**S24.C2 (supporting):** Outlier Hessian eigenvalues come in PAIRS whose sum equals approximately (1/D)tr(H) — exact in their two-layer regime, approximately persistent beyond assumptions with deviations of order 1e-3 to 1e-5 (their Figure 3), and claimed to persist in GPT-2; exactness depends most critically on the data-decorrelation assumption (their Appendix D.3.2). Relative to our results: neither predicted-by nor contradicting — our bulk-plus-outlier structure is in ACTIVATION Fisher spectra; theirs is weight-space. Import: a cheap structural null/check — test whether our activation-Fisher outliers at network ends exhibit trace-linked pairing. Contested at review: 'roughly ~10 eigenvalue outliers is observed in teh complete Hessian spectrum across a variety of models, neigher the top-2 paired eigenvalues does not add up to the Hessian trace' (reviewer, sic).

> The paper demonstrates that eigenvalue pairs sum to approximately (1/D)tr(H) ... The experiments validating the paired eigenvalue structure beyond theoretical assumptions (Figure 3) show that the pairing becomes approximate rather than exact. The paper reports differences on the order of 10^(-3) to 10^(-5)

**S24.C3 (supporting):** The largest Hessian eigenvalue correlates strongly with the spectral norm of weight matrices — 'squared spectral norm of the weights in linear networks' per the authors' added justification — across depths/widths/parametrizations and in GPT2-124M pretraining on OpenWebText. Relative to our results: consistent-with, as a parameter-space analogue of our activation-space curvature-scale coupling (Fisher eigenvalue ~ activation-variance^0.75, sublinear); their implied exponent (lambda_max ~ ||W||^2) differs in object and space. Import: a baseline comparison — with existing infra, check whether a weight-norm counterpart of our variance^0.75 scaling holds on PaliGemma layers, and whether activation-variance vs weight-spectral-norm dissociate as curvature predictors.

> We complement these findings with experiments beyond the assumed model setting, showing strong correlation between the largest eigenvalue and the spectral norm of weight matrices, and empirical evidence that the paired eigenvalue structure persists more generally.

**S24.C4 (supporting):** Scope/status bound the import value: exact results cover only two-layer scalar-input MLPs and a single self-attention layer that a reviewer summarizes as 'single-head self-attention layer with arbitrary sequence length and embedding dim=1'; transformer-scale evidence is correlational on GPT2-124M; and the paper was REJECTED from ICLR 2026 (Decision: Reject, 26 Jan 2026; ratings 6/4/4/4 with reviewer confidences 2/2/3/3, math 'not carefully checked' per confidence text). None of its claims carry peer-review validation — treat every import above as hypothesis-to-kill, not established result; it does not bound our activation-space novelty claims.

> Decision: Reject

---

## B. Found, not yet claim-extracted (Arm L completes)

- Are Sparse Autoencoders Useful? A Case Study in Sparse Probing (Kantamneni et al., ICML 2025) — *status:* pending-extraction
- Interpretability Illusions with Sparse Autoencoders (concept-robustness evaluation) — *status:* pending-extraction
- HessFormer: Hessians at Foundation Scale (Granziol, arXiv 2025-05) — *status:* pending-extraction
- The Adversarial Attack and Detection under the Fisher Information Metric (Zhao et al., AAAI 2019) — *status:* pending-extraction

---

## C. Full search catalog (all 29 hits, as returned)

- [high] LoRA vs Full Fine-tuning: An Illusion of Equivalence (intruder dimensions) — https://arxiv.org/abs/2410.21228
- [high] A Kernel-Based View of Language Model Fine-Tuning (Malladi et al., ICML 2023) — https://arxiv.org/abs/2210.05643
- [high] Linearization Explains Fine-Tuning in Large Language Models (NeurIPS 2025) — https://arxiv.org/abs/2602.08239
- [high] Does SGD really happen in tiny subspaces? (Song, Ahn, Yun; ICLR 2025) — https://arxiv.org/abs/2405.16002
- [high] Task Arithmetic in the Tangent Space: Improved Editing of Pre-Trained Models (NeurIPS 2023) — https://arxiv.org/abs/2305.12827
- [medium] LoRA Training in the NTK Regime has No Spurious Local Minima — https://arxiv.org/abs/2402.11867
- [high] Obfuscated Activations Bypass LLM Latent-Space Defenses (Bailey, Serrano, Sheshadri, Seleznyov, Taylor, Jenner, Hilton, Casper, Guestrin, Emmons; 2024/25) — https://arxiv.org/abs/2412.09565
- [high] How Worst-Case Are Adversarial Attacks? Linking Adversarial and Perturbation Robustness (Rossolini, Jan 2026) — https://arxiv.org/abs/2601.14519
- [high] Evidence for feature-specific error correction in LLMs (Ferreira da Silva, Heimersheim; Jun 2026) — https://arxiv.org/abs/2606.24964
- [high] Adversarial Examples Are a Natural Consequence of Test Error in Noise (Ford, Gilmer, Carlini, Cubuk; ICML 2019) — https://arxiv.org/abs/1901.10513
- [medium] A Universal Law of Robustness via Isoperimetry (Bubeck, Sellke; NeurIPS 2021) — https://arxiv.org/abs/2105.12806
- [medium] Targeted Latent Adversarial Training Improves Robustness to Persistent Harmful Behaviors in LLMs (Sheshadri, Ewart, Guo, Lynch, Wu, Hebbar, Sleight, Cooper Stickland, Perez, Hadfield-Menell, Casper; 2024) — https://arxiv.org/abs/2407.15549
- [high] Investigating Sensitive Directions in GPT-2: An Improved Baseline and Comparative Analysis of SAEs (Lee & Heimersheim, TMLR 04/2025) — https://arxiv.org/abs/2410.12555
- [high] SAE reconstruction errors are (empirically) pathological (Gurnee, 2024, LessWrong/Alignment Forum) — https://www.lesswrong.com/posts/rZPiuFxESMxCDHe4B/sae-reconstruction-errors-are-empirically-pathological
- [high] Scaling and Evaluating Sparse Autoencoders (Gao, Dupré la Tour et al., OpenAI, 2024) — https://arxiv.org/abs/2406.04093
- [medium] Are Sparse Autoencoders Useful? A Case Study in Sparse Probing (Kantamneni et al., ICML 2025) — https://arxiv.org/abs/2502.16681
- [medium] Interpretability Illusions with Sparse Autoencoders: Evaluating Robustness of Concept Representations (2025) — https://arxiv.org/abs/2505.16004
- [high] A Unified View of Attention and Residual Sinks: Outlier-Driven Rescaling is Essential for Transformer Training (Qiu et al., Jan 2026) — https://arxiv.org/abs/2601.22966
- [high] Massive Activations in Large Language Models (Sun, Chen, Kolter, Liu, 2024) — https://arxiv.org/abs/2402.17762
- [high] When Attention Sink Emerges in Language Models: An Empirical View (Gu et al., ICLR 2025 Spotlight) — https://arxiv.org/abs/2410.10781
- [high] QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (Ashkboos et al., NeurIPS 2024) — https://arxiv.org/abs/2404.00456
- [high] Vision Transformers Don't Need Trained Registers (Jiang, Dravid, Efros, Darrell, NeurIPS 2025 Spotlight) — https://arxiv.org/abs/2506.08010
- [high] Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers (Chen, Lin, Yao, 2026) — https://arxiv.org/abs/2603.17771
- [high] Closed-Form Hessian Spectra for Self-Attention (OpenReview XfO8npR1fb, under review; full title truncated in search index, PDF gated by verification) — https://openreview.net/pdf?id=XfO8npR1fb
- [high] Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures (Eschenhagen, Immer, Turner, Schneider, Hennig — NeurIPS 2023) — https://arxiv.org/abs/2311.00636
- [high] Traces of Class/Cross-Class Structure Pervade Deep Learning Spectra (Papyan — JMLR 2020) — https://arxiv.org/abs/2008.11865
- [high] What Does It Mean to Be a Transformer? Insights from a Theoretical Hessian Analysis (Ormaniec, Dangel, Singh — ICLR 2025) — https://arxiv.org/abs/2410.10986
- [medium] HessFormer: Hessians at Foundation Scale (Granziol — arXiv May 2025) — https://arxiv.org/abs/2505.11564
- [medium] The Adversarial Attack and Detection under the Fisher Information Metric (Zhao et al. — AAAI 2019) — https://arxiv.org/abs/1810.03806

## D. Adversarial vote evidence bank (48 votes, all non-refuting)

Vote evidence strings are preserved verbatim in the digest under `verify[]`;
each contains the checked quote and its located section. Arm L joins votes to
claims and records the per-claim tally here. Zero votes returned `refuted: true`.

---

## E. Pending-4 extractions (Arm L — S25–S28; cite-verify gate PASSED)

### S25 — Are Sparse Autoencoders Useful? A Case Study in Sparse Probing (Kantamneni et al., ICML 2025)
*quality:* primary · *date:* 2025-02-23 (arXiv v1, only version) · *status:* quote-extracted, votes-pending
*identity (as fetched):* "Are Sparse Autoencoders Useful? A Case Study in Sparse Probing" — Subhash Kantamneni\*, Joshua Engels\*, Senthooran Rajamanoharan, Max Tegmark, Neel Nanda (\*equal contribution; MIT) — arXiv 2502.16681, submitted 2025-02-23. Venue ICML 2025 per the search catalog; the fetched arXiv page carries no journal-ref/comments field, and the ar5iv render shows the paper in ICML style — Arm L vote pass should confirm the ICML 2025 acceptance independently before `verified-complete`.

**S25.C0 (central):** Headline negative result: across 113 binary probing datasets on Gemma-2-9B (Gemma Scope JumpReLU SAEs; replicated on Llama-3.1-8B/Llama Scope) and four hard regimes (data scarcity, class imbalance, label noise, covariate shift), probes built on SAE latents fail to add value over a practitioner's toolkit of activation-probe baselines under their "quiver of arrows" selection rule (choose method by validation AUC, report test AUC) — SAE probes underperform logistic regression on the mean in every regime and adding them to the quiver slightly DECREASES standard-condition performance. Relative to our program: consistent-with our FLENS verdict (the SAE feature lens localizes the L16 deletion no better than the linear lens) — this is the probing-task analog: the SAE latent basis confers no downstream advantage over the raw activation basis once baselines are matched. It does not touch our activation-curvature or matched-norm perturbation claims (no perturbation geometry anywhere in the paper). IMPORT: the quiver-of-arrows protocol as the house-standard fairness rule for any featurizer-vs-baseline comparison (choose by validation, never by test).

> although SAEs occasionally perform better than baselines on individual datasets, we are unable to design ensemble methods combining SAEs with baselines that consistently outperform ensemble methods solely using baselines

**S25.C1 (supporting):** The paper's motivating premise is that the field's dominant SAE evaluations are proxy metrics (reconstruction loss and kin) that are optimizable but not aligned with the actual goal, which is why they demand a downstream-task test. Relative to our program: consistent-with our banked result (3) (reconstruction/matched-norm statistics fail to predict behavioral damage) at the qualitative level, and it BOUNDS the conceptual novelty of bare "reconstruction-proxy ≠ utility" (also anticipated by S15.C0/S14) — our quantitative matched-norm form (orders-of-magnitude R²-vs-damage dissociation; quantization benign vs shuffled malignant) remains untouched, since this paper never measures behavioral damage of reconstruction substitution at all.

> Prior work has largely avoided this limitation by evaluating SAEs with proxy metrics like reconstruction loss [...] These metrics are tractable to optimize for, but do not necessarily align with mechanistic interpretability’s (MI) goal of better understanding neural networks

**S25.C2 (central):** Mechanism of prior positive results — baseline-strength illusion: giving the SAE probe multi-token max-pooling while the baseline stays last-token inflates the SAE win rate from 2.2% to 19.6%; giving the baseline an equally expressive attention-pooled probe collapses the SAE win rate by more than half, to 8.7% (their Figure 11, replicating and explaining Bricken et al. 2024's positive report). Relative to our program: this is the discrete/task-level analog of our null-choice lessons — S12.C0's cov-matched-null flip, and our own em-random-SUBSPACE null saturation (REGRAIN) — the comparison verdict is a property of the (method, baseline) PAIR. Tag: tool/caution — matched-capability baselines are as load-bearing as matched-norm nulls; import the attention-pooled probe (their eq. 2) as the strong baseline for any multi-token probing we run.

> While prior work reported advantages for SAE probes, our robust quiver of arrows methodology, use of stronger baselines, and evaluation on a large set of datasets demonstrate these advantages to be illusory. Even in our own analysis, initial conclusions favoring SAE interpretability were later overturned when proper baselines were considered.

**S25.C3 (central):** Individual Gemma Scope latents are distribution-bound: the top latent for the 66_living-room task carries ID test AUC 0.99 but OOD (French translation) AUC 0.64, and the latent fires on "living room" in English but not on the French translation at all — SAE-probe covariate-shift failure is traced to the latent itself, not to probe overfitting (pruning spurious latents recovers only 0.024–0.052 AUC, far less than the ID→OOD drop). Relative to our program: consistent-with and independently corroborating our FLENS Gemma-Scope-OOD gotcha (text-trained Gemma Scope SAEs are OOD on the PG2 multimodal forward) — here the same SAE family breaks under a within-text distribution shift (language), strengthening the general lesson that Gemma Scope latents do not transport across input distributions; gate any SAE-based instrument on behavior in the target distribution, never on ID metrics.

> On the task 66_living-room, latent 122774 has an ID test AUC of 0.99 while only having an OOD test AUC of 0.64. Since the OOD transformation involves translating the prompts to French, we hypothesize that this latent is active on the phrase “living room” in English but not other languages.

**S25.C4 (supporting):** Two years of SAE architecture progress (ReLU 2023 → Gated → TopK → JumpReLU → BatchTopK → p-annealing → Matryoshka 2024, eight architectures on Gemma-2-2B layer 12, 16k width) produce no statistically significant improvement in probing utility — frontier gains on the reconstruction-sparsity axis do not transfer to the downstream-task axis. Relative to our program: caution for featurizer selection in any GRAIN/BSF successor — architecture rank on reconstruction metrics carries no warrant of behavioral/task rank (same dissociation family as banked result (3) and REGRAIN's "R² can't rank featurizers"); our house BatchTopK choice must continue to be justified by behavioral gates, not architecture recency.

> While we see a slight positive trend for probing performance with more recently released SAE architectures, the effect is not statistically significant.

### S26 — Interpretability Illusions with Sparse Autoencoders: Evaluating Robustness of Concept Representations (Li et al., 2025)
*quality:* primary · *date:* 2025-05-21 (arXiv v1); v2 2026-01-22 retitled "Evaluating Adversarial Robustness of Concept Representations in Sparse Autoencoders" · *status:* quote-extracted, votes-pending
*identity (as fetched):* v1 title "Interpretability Illusions with Sparse Autoencoders: Evaluating Robustness of Concept Representations" (ar5iv full text, quotes below are from v1); current arXiv title (v2, 2026-01-22) "Evaluating Adversarial Robustness of Concept Representations in Sparse Autoencoders" — Aaron J. Li, Suraj Srinivas, Usha Bhalla, Himabindu Lakkaraju (Harvard / Bosch Research) — arXiv 2505.16004. No venue on the arXiv page. Any citation must give the version whose title is used; Arm L vote pass should check quote survival into v2.

**S26.C0 (central):** GCG-style discrete input-space search (suffix append or single-token replacement, i.e., tiny Levenshtein-ball perturbations) reliably manipulates SAE concept representations — both wholesale (top-k active-latent overlap) and per-latent (activate/deactivate) — while the base LLM's outputs are not notably affected. Relative to our program: consistent-with the SPIRIT of banked result (4) — deliberate search finds worst-case directions that typical perturbations essentially never realize — but the object differs twice over: the damage target is the SAE readout (not model behavior), and the perturbation lives in discrete token space (not activation space at matched L2 norm), so it neither predicts nor bounds our activation-space 700–9000× result. Primary import: a caution that any SAE-based monitoring/lens instrument has an adversarially reachable failure mode invisible to behavioral checks on the base model.

> Empirically, we find that tiny adversarial input perturbations can effectively manipulate concept-based interpretations in most scenarios without notably affecting the outputs of the base LLMs themselves.

**S26.C1 (supporting):** Quantified attack surface across eight scenarios (semantic goal × activation goal × perturbation mode) on layer-20 Llama-3-8B TopK and layer-30 Gemma-2-9B JumpReLU SAEs (both width 131k): population-level untargeted suffix attacks change top-k neuron overlap by −89.1±2.3 points (Llama) / −85.5±1.9 (Gemma); targeted attacks raise overlap with an unrelated target's latents by +74.5±3.5 / +68.8±3.8; targeted individual-latent attacks reach 55.9–91.4% success (Table 2). Directional asymmetry: suppressing active features is easier than constructing specific new ones. Relative to our program: descriptive quantitative anchor for how manipulable pretrained SAE latent codes are on Gemma-2-9B — the same model family and SAE family (Gemma Scope-style JumpReLU 131k) our FLENS work used; no counterpart measurement exists in our battery (we never adversarially attacked the featurizer), so tag: consistent-with, no bound on our claims.

> Empirically, we find that untargeted attacks are more successful than targeted ones at the population level, primarily because suppressing dominant features is generally easier than constructing specific new ones.

**S26.C2 (central):** The manipulability condition: attacks fail only on dead or always-on latents (untargeted individual-level activation of dead latents ~0% success), so precisely the latents that carry interpretable meaning are the manipulable ones — feature meaningfulness and feature robustness anti-correlate at the extremes. Relative to our program: an interesting structural echo of S3.C1/S12 (feature-aligned directions are the behaviorally sensitive ones — here the analog holds one level up, at the SAE readout); caution for any instrument that selects "meaningful" latents (FLENS-style feature patching, autointerp-ranked latents): selection-for-meaning is selection-for-attackability, so robustness must be gated separately.

> our results show that as long as an SAE latent represents a meaningful concept (i.e. neither permanently active or inactive), there’s a high chance it could be adversarially manipulated

**S26.C3 (central):** The load-bearing control — decoupling SAE damage from LLM damage: using the model's own self-summarization judged by an LLM (GPT-4.1-mini, majority of 5 generations, 100 successful attacks per manipulation level), 93–100% of successful SAE attacks leave the base model's expressed semantic content unchanged (Table 3). Relative to our program: consistent-with our banked result (3) dissociation family — an interpreter-layer statistic (the SAE concept code) is driven to arbitrary values while behavior stays fixed, the mirror image of reconstruction-statistics-fixed/behavior-broken; jointly they show interpreter-layer statistics and behavior are two-way dissociable. IMPORT: the self-summarization + LLM-judge invariance check as a cheap behavioral-side control for any input-perturbation study on our frozen backbones (with our standing caveat: blind-validate the judge before banking a judge-dependent number).

> we show that our adversarial attacks are mostly targeting the SAEs, without notably affecting the base LLM

**S26.C4 (supporting):** Scope and verdict: the authors conclude SAE concept representations are fragile and may be ill-suited for model monitoring/oversight; effectiveness is explicitly compute-bounded (single A100, 50-iteration GCG — stronger attacks likely with more compute), attacks remain effective across layers and transfer across models with degradation of at most 25.3 (targeted) / 43.8 (untargeted) overlap points, and only standard SAEs are tested (transcoders/crosscoders conjectured similar, untested). Relative to our program: bounds the practical reach of SAE-lens instruments (adds an adversarial-robustness reason on top of our FLENS OOD reason for not building monitoring claims on SAE latents); the compute-bounded one-sidedness means their success rates are LOWER bounds on fragility — the paper cannot report a robustness ceiling.

> Overall, our results suggest that SAE concept representations are fragile and may be ill-suited for applications in model monitoring and oversight.

### S27 — HessFormer: Hessians at Foundation Scale (Granziol, arXiv 2025-05)
*quality:* primary · *date:* 2025-05-16 (arXiv v1, only version; 9 pages; no venue) · *status:* quote-extracted, votes-pending
*identity (as fetched):* "HessFormer: Hessians at Foundation Scale" — Diego Granziol (Maths Department, University of Oxford) — arXiv 2505.11564, submitted 2025-05-16. Single-author preprint, no journal-ref/venue on the arXiv page — treat all empirical claims as non-peer-reviewed (cf. S24 precedent).

**S27.C0 (central):** Tool: HessFormer implements distributed stochastic Lanczos quadrature (Pearlmutter double-backward HVPs over HuggingFace `device="auto"` layer sharding, no FSDP graph-severing) on a single multi-GPU node, and produces weight-space Hessian spectra of DeepSeek-70B — by the author's account the first public Hessian spectrum beyond 7B parameters ("no publicly available work has reported the full Hessian spectrum of a model larger than 7B parameters"). Validation: multi-GPU vs single-GPU spectra agree to ~1e-6 on a 1.5B model. Relative to our program: a directly importable scaling path for weight-space curvature on Gemma-4-31B-class backbones; object distinction is load-bearing — his object is the parameter-space training-loss Hessian, ours (banked results (1), (6), (8)) is activation-space GGN/Fisher on a frozen model, so nothing here bounds our activation-space novelty; it complements SPECTER's operator bank on the weight side.

> We release a software package HessFormer, which integrates nicely with the well known Transformers package and allows for distributed hessian vector computation across a single node with multiple GPUs. Underpinning our implementation is a distributed stochastic lanczos quadrature algorithm, which we release for public consumption.

**S27.C1 (central):** The paper's stated gap is exactly our banked result (6)'s program: curvature-approximation structures (diagonal, block-diagonal, Kronecker/K-FAC/EK-FAC, trace regularisers, projection-based influence) are being applied to foundation models without direct validation, and only measured spectra at scale can reveal where the assumptions break. Relative to ours: consistent-with and independently motivating our measure-don't-assume stance — but note he calls for validation without performing it (HessFormer measures spectra, not approximation fidelity), so our quantitative Kronecker-failure measurement (rho 0.10 vs exact on PaliGemma-1) remains unanswered by this source, exactly as with S20.C2.

> Curvature-aware methods that work well at modest scale, Hessian trace regularisers (Sankar et al., 2020), diagonal optimisers such as Sophia (Liu et al., 2023), Kronecker factor approximations (K-FAC, EK-FAC), and projection-based influence estimation (LoGra) are therefore being applied to foundation models without direct validation.

**S27.C2 (central):** Empirical headline: the 70B DeepSeek-Llama distillation shows large NEGATIVE Hessian outlier eigenvalues (Ritz values to ~−8.2e4), robust to subsampling within budget — descent directions that would heavily decrease loss, atypical for a trained model; relatedly, for Pythia-12B negative eigenvalues vanish with fuller sampling of the TRAINING distribution (Pile) but persist on an off-training dataset (Wikipedia): "We see going from Figure 6(a) to 6(b), that with less aggressive subsampling, the negative eigenvalues dissapear." (sic). Relative to our program: (a) a caution with teeth for our instrument family — GGN/Fisher operators are PSD by construction and structurally blind to negative curvature, so at foundation scale the full Hessian contains large structure our operators cannot represent (parameter-space counterpart of the S24.C1/S23.C3 GGN-vs-Hessian gap); (b) the on/off-distribution asymmetry of negative curvature is a falsifiable transfer hypothesis for our on-distribution vs OOD curvature comparisons. Quote note: ar5iv renders `$70$bn` as "7070bn" (LaTeXML numeral duplication); rendered reading used below; "atpyical" is the author's typo, preserved.

> We see very interesting large negative outliers for the 70bn model. This is strange because it indicates that there is a direction in the loss surface which if we were to descend we would heavily decrease the loss, an atpyical situation for a trained model.

**S27.C3 (central):** Extreme spectral concentration at 70B: the moment-matched spectral density puts weight ≈1.0 on a single near-zero Ritz value while ALL outlier stems (both signs, |λ| up to ~8e4) carry total weight ~1e-10 — read by the author as one ten-billionth of parameter directions determining the loss most strongly, with the honest caveat that SLQ moment-matching plus float32 precision cannot distinguish exactly-flat from nearly-flat ("quite flat and flat are very different"). Relative to our program: consistent-with banked result (1)'s bulk-plus-outlier picture, transported to the weight-space Hessian at 70B — evidence the sharp bulk/outlier dichotomy persists at two orders of magnitude above our measurement scale and in the other curvature object; import his weight-vs-Ritz-value table format as the reporting convention, and his flat-vs-nearly-flat caveat as a mandatory caption note whenever we report near-zero spectral mass.

> So one ten billionth of the model parameter directions determine the loss most strongly.

**S27.C4 (supporting):** Instrument hygiene: without re-orthogonalisation, finite-precision Lanczos produces ghost (spuriously repeated) eigenvalues — visible by 25 iterations in their ablation against a fully re-orthogonalised baseline — so they cap iterations at <20 (10 for the largest runs); storing the Q matrix for re-orthogonalisation is the memory-vs-fidelity trade. Tag: tool/caution for every SLQ-based spectrum in our stack (SPECTER operator measurements, any weight-Hessian follow-on): budget Lanczos depth against ghost onset, and treat isolated tiny-weight outlier stems (their 1e-27-weight example) as suspected ghosts, not structure. Quote note: ar5iv duplicates the in-math numerals ("2020"/"1010" for 20/10); rendered reading used.

> we believe that it is prudent to keep the number of iterations less than 20 and for extremely large experiments we often use the value 10 to not waste computation in the non orthogonal finite precision paradigm

### S28 — The Adversarial Attack and Detection under the Fisher Information Metric (Zhao et al., AAAI 2019)
*quality:* primary · *date:* 2018-10-09 (arXiv v1); v2 2019-02-09; arXiv comments: "Accepted as an AAAI-2019 oral paper" · *status:* quote-extracted, votes-pending
*identity (as fetched):* "The Adversarial Attack and Detection under the Fisher Information Metric" — Chenxiao Zhao, P. Thomas Fletcher, Mixue Yu, Yaxin Peng, Guixu Zhang, Chaomin Shen (East China Normal University; University of Virginia; Shanghai University; Westlake Institute) — arXiv 1810.03806; venue AAAI 2019 (oral), confirmed from the fetched arXiv comments field.

**S28.C0 (central):** One-Step Spectral Attack (OSSA): treating the model's output likelihood as a distribution parameterized by the INPUT, the norm-constrained perturbation maximizing KL damage is the top eigenvector of the input-space Fisher information matrix, and the eigenvalues quantify per-direction vulnerability; one-step OSSA reaches 90% fooling at L2 norms 2.1/1.4/0.7 on MNIST/CIFAR-10/ILSVRC-2012 (LeNet-5/VGG-variant/ResNet-152), beating FGM at matched norm (Table 2). Relative to our program: the closest published ANCESTOR of our sealed curvature-ranks-damage instrument — "top Fisher eigenvector = worst-case direction at matched norm" is 2019 prior art, so it BOUNDS the conceptual novelty of curvature-identified worst-case directions per se; the paper is input-space, small-image-classifier, L2-on-pixels only — our activation-space (residual-stream) form on a frozen VLM, the 700–9000× worst-vs-typical magnitude (banked 4), and the layer-resolved structure remain unclaimed by it. IMPORT: cite as the origin of Fisher-spectral attack/vulnerability reasoning whenever we present the activation-space version.

> we first propose an adversarial attack algorithm termed one-step spectral attack (OSSA). The method is described by a constrained quadratic form of the Fisher information matrix, where the optimal adversarial perturbation is given by the first eigenvector, and the vulnerability is reflected by the eigenvalues. The larger an eigenvalue is, the more vulnerable the model is to be attacked by the corresponding eigenvector.

**S28.C1 (central):** Verified prediction, not just construction: over 800 random samples (MNIST, CIFAR-10), the binary-searched LEAST perturbation norm that flips the model decreases log-linearly with the top FIM eigenvalue — measured curvature ranks realized damage-at-norm across inputs. Relative to our program: consistent-with and partially anticipating our sealed result that measured activation-curvature ranks perturbation damage where norm is flat — alongside S22.C1 this is the second published precedent that Fisher-spectral statistics carry behavioral predictivity, so our claim must stay scoped to the activation-space, matched-norm, frozen-VLM form and its magnitude. IMPORT: the least-perturbation-vs-eigenvalue scatter (binary search on the norm) as a direct calibration/validation protocol for our curvature→damage predictions.

> The result shows an obvious correlation between the eigenvalues and the model vulnerability: the least perturbations linearly decrease with the exponential increasing of eigenvalues.

**S28.C2 (central):** The theoretical identity our instrument family rests on, stated plainly: the FIM is the Hessian of the infinitesimal KL divergence, so model vulnerability is the principal curvature of KL damage under input perturbation (second-order Taylor of log-likelihood, their eq. 3); the paper also invokes reparameterization invariance of the FIM ("the FIM is invariant to reparameterization as long as the likelihood does not change") as the reason Fisher geometry isolates likelihood-relevant structure from coordinate choices. Relative to our program: predicted-by anchor for our use of Fisher/GGN spectra as the curvature of behavioral (KL) damage in activation coordinates, and the invariance property is the textbook form of our gauge reasoning (banked 2, 7: directions that do not move the likelihood are metric-null). Caveat to carry: the identity is exact only at second order — S3.C2's p>2 scaling along feature directions marks where the quadratic model under-parameterizes damage.

> the Fisher information is exactly the Hessian matrix of the infinitesimal KL divergence. This implies that the vulnerability of deep learning models can be described by the principal curvature of KL divergence.

**S28.C3 (supporting):** Matrix-free numerics, 2019 edition: they avoid forming G_x by computing G_x·η = E_y[(g_yᵀη)g_y] inside power iteration or Lanczos, plus alias-method Monte Carlo over the class distribution (~1/5 of classes), taking the top-eigenvector computation from intractable to 3.15±0.62 s per ImageNet sample (Table 1). Tag: tool — a direct ancestor of our matrix-free GGN/Fisher operator implementations (SPECTER jvp/streaming-Fisher/vjp); worth citing as precedent that exact spectral access without materializing the operator was already standard practice at AAAI 2019, i.e., our contribution is what we measure with it, not the trick itself.

> Both our attack and detection algorithms are numerically optimized to work efficiently on large datasets.

**S28.C4 (supporting):** Practical leg + scope bound: the top-20 FIM eigenvalues, fed to a random forest, detect adversarial examples with AUC up to 99.45 (CIFAR-10 Opt attack), beating kernel-density + Bayesian-uncertainty baselines on both datasets, and generalize across attack types (>90 AUC training on one attack, testing on others) — i.e., local Fisher-spectral statistics carry deployable, transferable signal about worst-case inputs. Relative to our program: consistent-with the practical-leg thesis that measured curvature statistics are decision-relevant, in input space; everything in the paper is image-classifier input-space (MNIST/CIFAR-10/ILSVRC, no language/VLM, no activation-space, no matched-statistics nulls beyond L2), which preserves the whole of our activation-space program; also note (Carlini-Wagner lineage, acknowledged in their own related work) that detectors of this family were later routinely bypassed by adaptive attacks — do not import the AUC numbers as a robustness claim.

> In our experiments, only the top 20 eigenvalues are extracted as the features for classification. Observe that the detector achieves desirable performance in recognizing the adversarial examples. The eigenvalues as features outperform KD and BU on both datasets.

---

## F. Verification completion (Arm L) — status, votes, corrections

**Method.** Each of the 25 build-time sources (S0–S24) was fetched at full text (arXiv HTML /
ar5iv / PDF; LessWrong for S14; OpenReview forum for S24), its identity confirmed against the
header, every block quote checked verbatim under unicode/whitespace normalization, and each
claim adversarially voted (a refutation is a win). The 4 pending papers were claim-extracted as
S25–S28 with the same verbatim-quote gate. The 48 banked digest votes were joined to their
(source, claim) targets (3-per-claim over 17 claims of S11/S16/S17/S20/S22/S23/S24). A second
independent transfer-scope round re-voted the 9 arm-anchor claims.

**Headline: 25/25 identities confirmed; ~120 claim-level votes + 48 joined + 9 transfer-scope;
0 refutations.** Every load-bearing citation the CARRY arms rest on is verified at the claim
level, not merely by arXiv ID.

### Per-entry status

| entry | identity | quotes verbatim | votes (refuted) | status |
|---|---|---|---|---|
| S0–S7, S10–S16, S19, S20, S22 | confirmed | all | ≥1 (0) | **verified-complete** |
| S8 | confirmed | 3/5 (2 unmarked elisions, content faithful) | 5 (0) | verified-complete + note |
| S9 | confirmed | 3/5 (2 rewordings; numbers exact) | 5 (0) | verified-complete + title fix |
| S17 | confirmed | 5/7 (2 unmarked trims) | 9 (0) | **verified-complete** (W2 anchor) |
| S18 | confirmed | 4/6 (2 unmarked trims) | 9 (0) | **verified-complete** (W2/A4 anchor) |
| S21 | confirmed | 5/5 | ≥1 (0) | verified-complete + subtitle fix |
| S23 | confirmed | 5/5 | 9 (0) | verified-complete (see independence flag) |
| S24 | submission confirmed; **header title wrong** | 5/5 (forum) | 6 (0) | verified-complete + title fix; PDF gated |
| S25–S28 | confirmed | all (21/21) | pending 2nd/3rd | quote-extracted, votes-pending |

### Anchor confirmations that matter downstream

- **S17 (Arm W2 anchor) — the mean-substitution null replicates digit-for-digit.** Sun et al.
  overwrite the massive activations with their empirical means at the emergence layer; WikiText
  ppl 5.47→5.47 and zero-shot 68.95%→68.94% (7B), while zeroing → inf ppl / 36.75%. The source
  ALSO already contains a median-magnitude-matched zeroing control (no drop) — a second free
  control for R-W2. CARRY's R-W2 `H_constant-bias` rule reproduces exactly this pattern.
- **S18 (Arm W2 / amendment A4 anchor) — the invariance precondition is verbatim.** QuaRot §3.4:
  *"so long as no re-scaling happens in the RMSNorm block (and in practice, we absorb any
  re-scaling into adjacent weight matrices first)."* This VALIDATES amendment A4: the Hadamard
  gauge is function-preserving on Gemma's (1+γ) RMSNorm ONLY after folding (1+γ) into adjacent
  weights — which is exactly what `carry_core.fold_gemma_norm` + the W2 rotation stage do, and
  what the D-suite `gemma_gamma_hadamard_invariance` check proves (including the designed-to-fail
  unfolded-rotation leg).
- **S10 (CARRY primary-hypothesis anchor).** Dom-SGD (projection onto the top-k weight-Hessian
  eigenvectors, k=#classes) halts and slowly increases training loss despite χ_k≈1 — verified
  verbatim; the paper's regime is per-step SGD on small from-scratch models (VGG11/ResNet8,
  CIFAR10-5k), so its transfer to CARRY's ACCUMULATED fine-tune deltas is the open question
  CARRY tests (disclosed in §1, §8). Not refuted; correctly scoped.
- **S13 (Arm N anchor).** Theorem 1 (`train MSE ≤ σ²−ε ⇒ Lip(f) ≥ Ω̃((ε/σ)√(nd/p))`) and the
  c-isoperimetry premise verified; the below-noise-interpolation binding condition (S13.C3) means
  the √d line is a `consistent-with` null for our witnesses, not a `predicted-by` theorem for a
  frozen non-interpolating VLM — R-N(b) tests the premise itself (isoperimetry diagnostics).

### Corrections (dated 2026-07-12; claim text frozen, these are append-only notes)

1. **S24 header title is wrong.** Actual: *"Cracking the Hessian: Closed-Form Hessian Spectra
   for Fundamental Neural Networks"* (OpenReview XfO8npR1fb). Cite S24 by this title. PDF stays
   gated (bot challenge); S24's paper-internal facts are verified only as far as the forum
   reviews/rebuttals + abstract state — treat as hypothesis-to-kill (already the registry's tag).
2. **S23 ⟂ S24 are NOT independent sources** (authors overlap 2-of-3: Ormaniec/Singh). Any
   result doc leaning on both must say so; do not count them as two independent confirmations of
   the Hessian-structure reading Arm N(c)/(d) use.
3. **S9 header title is the METHOD name** ("Targeted Latent Adversarial Training"); the arXiv
   title is *"Latent Adversarial Training Improves Robustness to Persistent Harmful Behaviors in
   LLMs"* (Sheshadri et al.). Cite by the arXiv title.
4. **S2 is single-author** (Rossolini); drop "et al." in the header.
5. **Subtitle omissions** (cosmetic; cite full titles): S11 *"…Outlier-Driven Rescaling is
   Essential for Transformer Training"*; S16 *"…: An Empirical View"*; S21 *"…: Massive
   Activations as Gradient Regulators in Transformers"*.
6. **Unmarked quote elisions/rewordings — re-excerpt before quoting as verbatim:** S8.C0
   (theorem-preamble elision), S8.C3 ("shown in Figure 1" elision + "has distance" paraphrase),
   S9.C3 ("Empirically, we found" reorder), S9.C4 (tail-clause elision), S12.C2 (unbracketed
   "Heimersheim and Mendel" interpolation before "[6]'s"), S13.C4 ("smooth"→"robust" substitution
   + unmarked joins — the sharpest, fix first), S17.C0 (drops "Further,"), S17.C3b (truncates "of
   massive activations"), S18.C3/C4a (leading-word trims). Every one is content-faithful; the fix
   is quotation hygiene, not a claim change.
7. **S15 section labels:** S15.C1 is §4.1 (not §2.3); the "16M latents / 40B tokens" line is the
   Abstract (not §1).
8. **S18 precondition annotation:** S18.C0's description should carry the γ-folding precondition
   (item above) explicitly — it is load-bearing for A4 and now recorded here.

### Vote ledger

The 48 digest votes joined (all `refuted:false`, high confidence): S11 C0×3 C1×3 C2×3; S16 C0×2
C1×1; S17 C0×3 C1×3 C2×3; S20 C0×3 C1×3; S22 C0×3 C1×3; S23 C0×3 C1×3 C2×3; S24 C0×3 C1×3.
Wave-1 added one adversarial claim-vote to every S0–S24 claim (0 refutations). The nine anchor
claims (S6.C0, S8.C0, S10.C0/C3, S13.C0/C1, S14.C0, S18.C0, S21.C0) — which carried zero digest
votes — received a wave-1 vote plus an independent transfer-scope round, ≥2 each. Raw votes:
`arm_l/identity_S*.json`, `arm_l/votes_join.json`, `arm_l/anchor_votes_transfer.json`,
`arm_l/pending_extractions.json`.

