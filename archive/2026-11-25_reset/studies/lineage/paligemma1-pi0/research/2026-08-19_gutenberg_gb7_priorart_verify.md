# GB7 prior-art verification — reviewer-named works, independently checked at source

Date: 2026-08-19. Task: a blind reviewer named four prior works to challenge a novelty claim.
Each item below was checked two ways to guard against the specific failure mode this task
exists to catch (a hallucinated ID that reads as real): (a) `WebFetch` against the arXiv
abstract page, and (b) an independent raw pull of `export.arxiv.org/api/query` (Atom XML,
no summarizing model in the loop) and, for items 1 and 2, the full-text HTML
(`arxiv.org/html/<id>`) grepped directly for the load-bearing sentences. Every quote below is
verbatim from one of these raw pulls, not from the WebFetch summary alone.

---

## 1. arXiv:2604.20682 — Salfati, "Variance Is Not Importance..."

**Verdict: VERIFIED-EXISTS**, and the claimed content is accurate.

**Exact citation:** Samuel Salfati, "Variance Is Not Importance: Structural Analysis of
Transformer Compressibility Across Model Scales." arXiv:2604.20682v1 [cs.LG], submitted
2026-04-22. Sole author. 18 pages, 10 figures per the arXiv comment field. Confirmed via raw
`export.arxiv.org/api/query?id_list=2604.20682` (1 result, matches).

**Verbatim quote (abstract):**
> "(1) Variance is not importance: high-variance activation directions are approximately 96
> percent uncorrelated with predictive directions (measured via CCA), and projecting onto
> these subspaces preserves over 90 percent of variance while degrading perplexity."

**Answering the question, from full text (`arxiv.org/html/2604.20682`):**
- Separability of variance and importance: yes, established via two independent measures —
  perturbation-based sensitivity ("Add Gaussian noise along each PCA direction with standard
  deviation σ=0.01·‖x‖₂ ... measure the change in the model's next-token log-probability") and
  CCA against a downstream block's output, then showing PCA-selected (high-variance) and
  CCA-selected (high-predictive) directions overlap only 4%: "the top-128 PCA directions and
  top-128 CCA directions ... have only 4% overlap. CCA directions achieve 23% higher
  prediction R² than PCA directions at every dimensionality tested."
- Matched-null control: **not found**. There is no random-subspace or matched-removed-energy
  baseline anywhere in the full text (grepped explicitly for "random subspace," "random
  direction," "matched null" — zero hits outside an unrelated QuIP#/SpinQuant citation about
  random Hadamard rotations). The variance-vs-importance claim rests on CCA-vs-PCA direction
  overlap and on noise-perturbation sensitivity, not on an ablation-with-matched-control design.
- "Sensitivity per unit of carried energy": partially, structurally. The paper defines
  `importance(d) = variance(d) × sensitivity(d)`, i.e. sensitivity is implicitly
  importance-per-unit-of-variance — conceptually adjacent to "sensitivity per unit of carried
  energy," but it is a compression-diagnostic scalar per PCA direction on GPT-2/Mistral-7B
  perplexity, not a subspace-deletion experiment with an energy-matched random control.

**What this does to our novelty claim:** Concedes the general point ("variance ≠ importance")
is independently established elsewhere, in a different domain (static compression of GPT-2 /
Mistral-7B via PCA/CCA, not fine-tuning-induced weight-space geometry, and not q/k
attention-input subspaces specifically). It does **not** overlap with a matched-removed-energy
ablation control — that specific methodological device is not in this paper.

---

## 2. arXiv:2605.16600 — Ruscio, Khedouri & Thompson, "Where Pretraining writes and Alignment reads..."

**Verdict: VERIFIED-EXISTS.** This is the important one, and the full text complicates the
one-line abstract summary in a way that matters a great deal for the regime-boundary sentence.

**Exact citation:** Valeria Ruscio, Eli-Shaoul Khedouri, Keiran Thompson, "Where Pretraining
writes and Alignment reads: the asymmetry of Transformer weight space." arXiv:2605.16600v1
[cs.LG, cs.AI, cs.CL], submitted 2026-05-15. Confirmed via raw
`export.arxiv.org/api/query?id_list=2605.16600` (1 result, matches) and cross-checked against
the full LaTeXML HTML build at `arxiv.org/html/2605.16600` (1.2 MB, real paper, not a stub).

**Abstract-level quote (matches the reviewer's characterization):**
> "Alignment deltas concentrate in the read pathway (W_Q, W_K), along principal directions of
> attention-input activations, while remaining near-isotropic in the write pathway (W_O, W_2)
> relative to the prediction subspace."

**But the full text's own finer diagnostic reframes "concentrate" — verbatim from the body:**
> "A finer per-direction diagnostic shows that this elevation is not covariance-proportional:
> alignment deltas are anti-aligned with the top activation PCs relative to their eigenvalue
> mass, with above-null RSF surviving because activation covariance is highly spiked."

> "The read-pathway elevation should be interpreted relative to the isotropic null, not as
> covariance-proportional alignment to the top activation PCs. ... At ℓ* = ⌊2L/3⌋, ĉ_topk
> ranges from 0.053 to 0.156, indicating anti-alignment with the highest-variance activation
> directions. Nevertheless, RSF remains above k/d because activation covariance is highly
> spiked: the top-k directions account for ρ_R = 0.43–0.61 of activation trace."

**Reconciliation (this is the load-bearing part):** Ruscio et al.'s headline claim
("concentrate ... along principal directions") is measured **against an isotropic
(dimension-count) null** — i.e. compared to spreading the update mass uniformly over all `d`
directions. Because the top-k activation directions already hold 43–61% of total activation
energy in their models, even an update that is *proportionally under-weighted* toward those
directions will still land "above" a uniform k/d null in absolute terms. Their own
energy-normalized diagnostic `ĉ_i = (‖ΔW qᵢ‖²/‖ΔW‖²_F) / (λᵢ/tr Σ_h)` — which is exactly a
per-direction "update mass per unit of carried energy" statistic — comes out to 0.053–0.156,
i.e. **well below 1, meaning the update is anti-aligned (under-weighted) relative to energy**,
the same *direction* of finding as an "avoids the high-energy subspace" claim, once you
normalize by energy rather than by dimension count.

**Setting details (from full text, not abstract):**
- Models: seven text-only decoder LLMs up to 8B — Llama-3.2-3B, Llama-3-8B, Llama-3.1-8B/Tülu,
  OLMo-2-7B, Qwen2.5-3B, Qwen2.5-7B, Mistral-7B (plus cross-architecture checks on Dream-7B,
  Mamba-370M). No vision-language models, no VQA.
- Alignment methods: **both** SFT and preference-style objectives (DPO, ORPO), plus contrastive
  fine-tunes (MiniLM, MPNet, GTE-Qwen2, E5-Mistral) as a further control class. Quote: "The main
  static-RSF analysis covers seven base architectures and their SFT, DPO, or ORPO variants."
- Critically, **SFT is not exempt** in their isotropic-null framing: "both objectives produce
  above-null read-pathway concentration, with larger magnitude under SFT (paired Wilcoxon
  p<10⁻³)." So on the coarse (isotropic-null) reading, their own text-only SFT shows *more*
  read-pathway "concentration" than DPO/ORPO/contrastive alignment — this is not purely an
  "alignment vs. supervised fine-tuning" regime split.
- Matrices: read pathway W_Q, W_K (attention-input side); write pathway W_O, W_2 (MLP/output
  side, near-isotropic w.r.t. the prediction subspace).

**What this does to our novelty claim:** This paper is real, on-topic, and the reviewer's
characterization of its abstract is accurate — it is a genuine adjacent result and must be
cited. But it is not a clean contradiction of "24 supervised VQA fine-tunes avoid the
high-activation-energy subspace of q/k." The two claims use different null constructions
(isotropic dimension-count null vs. an energy-matched/proportional null), and Ruscio et al.'s
own energy-normalized statistic (ĉ_topk ≈ 0.05–0.16) points the same direction as ours once
you control for energy rather than dimension count. The honest framing is: their coarse,
isotropic-null result differs from ours in direction; their own fine-grained,
energy-normalized result does not. This is a genuine, defensible distinction to draw in
related work — not a "true novelty survives" hand-wave, but a real methodological fork (null
construction) that changes the sign of the reported effect. It also runs on text-only decoder
LLMs (≤8B) under SFT/DPO/ORPO/contrastive objectives — a different modality, task family, and
(for the DPO/ORPO conditions) different training objective than 24 supervised VQA fine-tunes.

---

## 3. Mu, Bhat & Viswanath, "All-but-the-Top" (arXiv:1702.01417)

**Verdict: VERIFIED-EXISTS, ID confirmed correct.**

**Exact citation:** Jiaqi Mu, Suma Bhat, Pramod Viswanath, "All-but-the-Top: Simple and
Effective Postprocessing for Word Representations." arXiv:1702.01417v2 [cs.CL, stat.ML].
Submitted 2017-02-05, revised 2018-03-19 (v2). Note: the reviewer's citation lists only
"Mu & Viswanath" — the actual author list also includes **Suma Bhat** as second author; this
should be corrected if cited. Confirmed via raw `export.arxiv.org/api/query?id_list=1702.01417`.

**Verbatim quote (abstract):**
> "we demonstrate a very simple, and yet counter-intuitive, postprocessing technique --
> eliminate the common mean vector and a few top dominating directions from the word vectors --
> that renders off-the-shelf representations even stronger."

**Answering the question:** Confirmed — removing the top principal component directions (plus
the mean) from word vectors improves downstream performance across lexical- and sentence-level
tasks ("in each case, the processed representations are consistently better than the original
ones"). Confirmed this is about **static word embeddings** (word2vec, GloVe), not transformer
activations: "Real-valued word representations have transformed NLP applications; popular
examples are word2vec and GloVe... validated on a variety of lexical-level intrinsic tasks...
and sentence-level tasks... with a variety of representation methods."

**What this does to our novelty claim:** Concede fully as prior art for "removing top-variance
directions can help, not just hurt" in principle — but it is a static-embedding postprocessing
result (dimension-count removal, no energy-matched random control, no fine-tuning, no
attention weights), not a subspace-ablation-with-matched-null study on transformer weights.

---

## 4. Timkey & van Schijndel, "All Bark and No Bite" (arXiv:2109.04404)

**Verdict: VERIFIED-EXISTS, ID confirmed correct.**

**Exact citation:** William Timkey, Marten van Schijndel, "All Bark and No Bite: Rogue
Dimensions in Transformer Language Models Obscure Representational Quality." arXiv:2109.04404v1
[cs.CL, cs.LG]. Submitted 2021-09-09. arXiv comment field: "Accepted at EMNLP 2021." Confirmed
via raw `export.arxiv.org/api/query?id_list=2109.04404`.

**Verbatim quote (abstract):**
> "We find that a small number of rogue dimensions, often just 1-3, dominate these measures.
> Moreover, we find a striking mismatch between the dimensions that dominate similarity
> measures and those which are important to the behavior of the model."

**Answering the question:** Confirmed — a handful of high-variance ("rogue") dimensions
dominate representational-similarity geometry (cosine similarity, Euclidean distance) in BERT
and GPT-2, while contributing little to (indeed obscuring) representational quality as judged
by behavior-relevant measures; standardization/postprocessing corrects for this.

**What this does to our novelty claim:** Concede as prior art for "a few high-variance
dimensions dominate geometry but are not what matters for model behavior" — same qualitative
message as Salfati (2026) and Mu et al. (2018), but again about representation geometry /
similarity metrics on frozen activations, not about a subspace-ablation experiment with a
matched-removed-energy random-subspace control, and not about fine-tuning weight deltas.

---

## Extra search: is there prior art on a matched-REMOVED-ACTIVATION-ENERGY deletion control specifically?

Four distinct search phrasings were run (WebSearch):
1. "subspace ablation deletion control matched removed activation energy random subspace comparison transformer"
2. "random subspace control matched variance explained ablation transformer interpretability"
3. "energy-matched null direction ablation activation subspace causal intervention"
4. "principal component removal versus random direction removal same variance explained downstream performance"

**No hit found that matches the specific control** (delete a target subspace; delete a random
subspace matched on how much *activation energy/variance* it removes; compare downstream cost).
Every "matched control" found in the literature turned out to be matched on a different
quantity — dimension count, unit/latent count, or steering-vector norm — never on removed
activation energy of a deletion. Closest hits:

- **"Primitive Subspaces Mediate Few-Shot Transfer in VLAs"** (arXiv:2605.30695) — random
  control is "a random subspace of **equal dimensionality**," not equal removed energy.
  Different control.
- **"A Low-Rank Subspace Analysis of LLM Interventions"** (arXiv:2606.14388) — random-subspace
  null baseline "matched in **ambient dimension** (rank-2)." Different control (dimension-
  matched, not energy-matched).
- A donor–receiver activation-difference method (surfaced in search snippets, not independently
  fetched/verified) defines ablation subspaces as "the leading left singular vectors ... taking
  the smallest k reaching 90% of the squared-singular-value energy" — this uses an energy
  *threshold* to pick which subspace to delete, but does not compare against a random subspace
  matched on that same removed energy. Different question (subspace selection, not a matched
  null for the deletion cost).
- Activation-steering literature (e.g. random-latent controls "matched for activation frequency
  and mean activation magnitude") and norm-matched steering-vector controls are common, as
  expected — these are exactly the norm-matched steering controls the user already flagged as
  conceded prior art, not the energy-matched deletion control in question.
- "Optimal Ablation for Interpretability" (Li & Janson, arXiv:2409.09951, NeurIPS 2024) is about
  choosing the ablation *value* (mean/resample/optimal) for a component, not about a
  random-subspace-matched-on-removed-energy null. Different mechanism entirely.

No paper found ablates a subspace and compares its cost against a random subspace matched
specifically on removed activation energy. This appears to remain open, based on this search.

---

## Recommended related-work sentence

> Prior work establishes that high-variance activation directions need not carry functional
> importance in transformers and static embeddings (Mu et al., 2018; Timkey & van Schijndel,
> 2021; Salfati, 2026), and that fine-tuning/alignment weight deltas in text-only decoder LLMs
> land disproportionately in the read pathway (W_Q, W_K) relative to an isotropic null (Ruscio
> et al., 2026); however, Ruscio et al.'s own energy-normalized per-direction diagnostic shows
> this update mass is in fact *under-weighted* relative to the activation energy those
> directions carry, and no prior work — to the extent our search surfaced — compares a deleted
> subspace against a random subspace matched specifically on removed activation energy (as
> opposed to dimension count or steering-vector norm); our contrast is the first to hold energy
> fixed and vary subspace identity as the ablation control.
