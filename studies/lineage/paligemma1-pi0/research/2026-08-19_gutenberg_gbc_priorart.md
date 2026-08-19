# GUTENBERG GB-C — Prior-art + bibliography resolution

Agent: GB-C. Date: 2026-08-19. Scope: the `[?]` tags in the draft's §G, the §E naming note, and
the GB-C charter items (program spec line 136). House rule applied throughout: verification is at
the CLAIM level — each block states the sentence the citation must support, not just that the ID
resolves. All quotes fetched from arxiv.org this session (abs pages; item 7 from the v1 HTML;
item 4's verbatim title from the arXiv export API).

---

## 1. Balles & Hennig (draft §G item 6, tagged [?])

**VERDICT: VERIFIED.**
Claim checked: exact ID/title/authors for the Adam-dissection pointer under "Optimizer geometry".
Citation: Lukas Balles, Philipp Hennig, *Dissecting Adam: The Sign, Magnitude and Variance of
Stochastic Gradients*, arXiv:1705.07774, 2017 (ICML 2018).
Quote (abstract, first sentence): "The ADAM optimizer is exceedingly popular in the deep learning
community."
Action: flip §G item 6 from [?] to [V]. Title, authors, and ID are exact as drafted.

## 2. "HOPE (Mobahi & Bartlett)" (charter item; from an unverified agent report)

**VERDICT: VERIFIED — the paper exists.**
Claim checked: that a paper called "HOPE" by Mobahi & Bartlett exists at all.
Citation: Hossein Mobahi, Peter L. Bartlett, *Hilbert Operator for Progressive Encoding (HOPE):
A Mathematical Framework for Deconstructing Learned Representations in Deep Networks*,
arXiv:2607.21366, submitted 2026-07-23.
Quote (abstract): "Deep neural networks encode complex representations, but deconstructing this
internal knowledge remains a challenge. Given the link between learning and compression, network
compression offers a promising lens to analyze this knowledge."
Content note for claim-level use: it is a data-free, hyperparameter-free compression framework
(each neuron modeled as a rank-1 Hilbert–Schmidt operator; pruning/merging unified as optimal
low-rank projection; can prune, merge, and delete whole layers without training data). Relevant
to this paper as *deletion/pruning* prior art, NOT as optimizer-geometry prior art. If the draft
cites it, tag consistent-with (a principled deletion instrument), never predicted-by — nothing in
it prices deletion against an energy-matched null.

## 3. Attention-sink structural-origin + survey IDs (draft §G item 4, tagged [?])

**VERDICT: VERIFIED — 4 concrete IDs.**
Claim checked: IDs for the 2025–2026 works attributing sinks/massive activations to structural
origins; the three circulating phrases ("variance discrepancy", "super neurons", "dimension
disparity") all come from ONE paper (3a), not three.

- **3a (the phrase source):** Siquan Li, Kaiqi Jiang, Jiacheng Sun, Tianyang Hu, *The Structural
  Origin of Attention Sink: Variance Discrepancy, Super Neurons, and Dimension Disparity*,
  arXiv:2605.06611, 2026-05-07. Quote: "we trace its root to the value aggregation process
  inherent in self-attention, which induces a systematic variance discrepancy," which is
  "drastically amplified by the activation of super neurons within Feed-Forward Network (FFN)
  layers," and "channel-sparse down-projections trigger a dimension disparity."
- **3b (the survey):** Zunhai Su et al. (27 authors; Su, Zhang, Wu, … Wong), *Attention Sink in
  Transformers: A Survey on Utilization, Interpretation, and Mitigation*, arXiv:2604.10098,
  2026-04-11 (v2 2026-06-05). Quote: "Attention Sink (AS), in which a disproportionate amount of
  attention is focused on a small subset of specific yet uninformative tokens."
- **3c (anatomy):** Shangwen Sun, Alfredo Canziani, Yann LeCun, Jiachen Zhu, *The Spike, the
  Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks*, arXiv:2603.05498,
  2026-03-05. Quote: "the co-occurrence is largely an architectural artifact of modern Transformer
  design"; massive activations act globally as "implicit parameters", sinks act locally.
- **3d ("super weights" — a different object from 3a's super neurons):** Mengxia Yu et al., *The
  Super Weight in Large Language Models*, arXiv:2411.07191, 2024. Pruning a single parameter
  "increas[es] perplexity by 3 orders of magnitude". Cite only if the draft means single-parameter
  outliers; 3a's "super neurons" are FFN neurons — do not conflate.

Tag: all consistent-with (structural accounts of where high-energy objects come from); none
prices deletion against an energy-matched null, so none is predicted-by for the inversion.

## 4. Puccetti et al. (draft §G item 23, tagged [?])

**VERDICT: VERIFIED — ID correct, draft title truncated; two variant titles exist.**
Claim checked: exact citation for the outlier-dimension importance literature being re-priced.
arXiv title, verbatim from the export API (sic — "Outliers"): *Outliers Dimensions that Disrupt
Transformers Are Driven by Frequency*, arXiv:2205.11380. Venue title (recommended for the bib):
Giovanni Puccetti, Anna Rogers, Aleksandr Drozd, Felice Dell'Orletta, *Outlier Dimensions that
Disrupt Transformers are Driven by Frequency*, Findings of EMNLP 2022, pp. 1286–1304.
Quote: "disabling only 48 out of 110M parameters in BERT-base drops its performance by nearly
30% on MNLI."
Claim-level fit: supports the draft's use as re-priced literature — its importance evidence is a
disable-and-measure result with no energy-matched control, exactly the claim type §6 re-prices.

## 5. Ashkboos et al., QuaRot (draft §G item 24, tagged [?])

**VERDICT: VERIFIED.**
Citation: Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron,
Martin Jaggi, Dan Alistarh, Torsten Hoefler, James Hensman, *QuaRot: Outlier-Free 4-Bit Inference
in Rotated LLMs*, arXiv:2404.00456, 2024 (NeurIPS 2024). Title and ID exact as drafted.
Quote: "QuaRot rotates LLMs in a way that removes outliers from the hidden state without changing
the output, making quantization easier."
Claim-level fit: supports the outlier-coordinates/quantization framing as drafted.

## 6. Shuttleworth et al. (draft §G item 18, tagged [?])

**VERDICT: VERIFIED.**
Citation: Reece Shuttleworth, Jacob Andreas, Antonio Torralba, Pratyusha Sharma, *LoRA vs Full
Fine-tuning: An Illusion of Equivalence*, arXiv:2410.21228, 2024. Title and ID exact as drafted.
Quote: "weight matrices trained with LoRA have new, high-ranking singular vectors, which [they
call] intruder dimensions, while those trained with full fine-tuning do not."
Claim-level fit: supports the fine-tuning/preservation cluster as drafted.

## 7. Naming-collision check — Chen, Lin, Yao, arXiv:2603.17771 (§E naming note; §G item 3)

**VERDICT: VERIFIED at all three claim points.**
Citation: Yihong Chen, Zhouchen Lin, Quanming Yao, *Attention Sinks Induce Gradient Sinks:
Massive Activations as Gradient Regulators in Transformers*, arXiv:2603.17771, 2026.
(a) *Gradient sink is a token-position, backward-pass object* — confirmed. Abstract: "attention
sinks can induce pronounced gradient concentration, which we term gradient sinks." The paper
introduces it descriptively (no boxed definition): under causal masks, sink tokens accumulate
aggregated gradients because later tokens' gradients route through them; token-wise gradient
norms show a "pronounced spike at token 0" (their Fig. 2). It is NOT a weight-input subspace —
the §E distinction is correct as written.
(b) *The RMSNorm-Jacobian bound is their Theorem 2* — confirmed. Theorem 2 ("Activation-dependent
compression under RMSNorm"), quoted from the v1 HTML: "the Jacobian satisfies
||J_rms(x)||_op ≤ ||γ||_∞ / rms(x)." Matches the draft's ‖J‖ ≤ ‖γ‖∞/rms(x) citation form
(note for precision: it is an operator-norm bound).
(c) Tag: the draft's "consistent-with, not predicted-by" is correct — their theorem gives an
architectural mechanism for gradient attenuation at high-norm inputs; it does not predict a
consensus-avoided weight-input subspace, nor deletion cheapness under an energy-matched null.
Their Theorem 1 (for context): sink-column statistics bound value-path gradient concentration —
also token-position-side. No change needed to §E; §G item 3's [V] stands.

## 8. Delta check — arXiv:2608.05136 (draft §G item 8)

**VERDICT: NO-SCOOP.**
Citation: Devender Singh, *The Loss Does Not See the Basis, but Adam Does*, arXiv:2608.05136,
2026. (Single author per the abs page, fetched twice consistently.)
What it shows: gradient descent on factored models W = UVᵀ is implicitly biased toward low rank;
Adam is not; the difference is traced to gauge (non-)equivariance under (U,V) ↦ (UQ, VQ⁻ᵀ); a
structure theorem characterizes memoryless equivariant rules as Gram-determined left
preconditioners; experiments are matrix-sensing recovery, a coordinate-wise→shared-scalar
interpolation restoring the bias, a transformer per-head-invariant separation (W_Qᵀ W_K 56%
apart), and hyperspectral held-out error.
Load-bearing quote (abstract, closing line): "Basis choice is therefore not a tuning detail but a
decision about which interpolant the optimizer selects."
Why NO-SCOOP: the full abstract contains no deletion/ablation experiment of any kind — no
activation subspaces, no perplexity costs, no nulls of any construction. Nothing claims or
implies a consensus-avoided subspace is cheaper to delete than an energy-matched null. It is a
Paper II neighbor (Adam basis dependence / provenance of avoidance), tag consistent-with there;
it does not touch this paper's inversion.

## 9. Delta check — OrthoAdam, arXiv:2410.17174 (draft §G item 7)

**VERDICT: NO-SCOOP.**
Citation: Prannay Kaul, Chengcheng Ma, Ismail Elezi, Jiankang Deng, *From Attention to
Activation: Unravelling the Enigmas of Large Language Models*, arXiv:2410.17174, 2024.
What it shows: first-token attention dominance ("98% of attention heads") attributed to softmax
(fix: softmax-1); outlier activations attributed to adaptive optimizers (fix: OrthoAdam, which
"utilises orthogonal matrices to transform gradients"); headline numbers: first-token attention
65%→3.3%, hidden-state kurtosis 1657→3.1.
Why NO-SCOOP: its interventions are training-time (change the optimizer/softmax and retrain);
there is no deletion-cost measurement on a trained model, no energy-matched or any matched
random-subspace null, no cost-per-carried-energy statistic. It attributes outlier *provenance*
to Adam — consistent-with the companion paper's provenance claim, silent on deletion economics.

## 10. Fresh scoop sweep — the central claim (energy-matched inversion / reader gain)

**VERDICT: NO-SCOOP** (4 distinct query phrasings: energy-/norm-matched ablation-deletion;
massive-activation ablation vs matched random control; "reader gain"/sensitivity-per-unit-energy;
outlier-importance-overestimated vs random baseline). No 2025–2026 paper found claiming that
high-energy/massive-activation/outlier directions are cheap to ablate once the null is matched on
removed energy, and no per-unit-carried-energy sensitivity statistic found anywhere.

Three closest works and why each does not anticipate the inversion:
- **arXiv:2608.01624** — Taeyeong Kim, Ahhyun Kim, TaeHyeon Kim, Unggi Lee, *Not the Dimension,
  the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models*, 2026. Closest
  in spirit (decomposes perturbation effects into subspace vs norm; "A random frame whose
  Grassmann overlap with the SVD frame is at chance level performs identically once a single
  scale factor is matched"). Does not anticipate: its object is *optimization perturbations*
  (updates applied during gradient-free search), not deletion of activation subspaces; and its
  finding is that subspace identity does NOT matter at matched norm — the inversion's content is
  that a specific subspace's deletion cost is 5× BELOW its energy-matched twin, i.e. subspace
  identity matters conditional on matched energy. Cite as the nearest norm-vs-basis neighbor.
- **arXiv:2606.20743** — *Massive Activations Are Architecturally Robust: A Controlled
  Scratch/Commitment Residual Stream Test*, 2026. Shows massive activations re-emerge inside a
  protected answer channel at matched loss (160M/290M scale), arguing they are functional. Does
  not anticipate: no deletion experiment, no energy-matched null; its object is channel outliers,
  not a fine-tune-consensus weight-input subspace; and its direction (functional, hard to remove)
  is the opposite framing from cheap-to-delete-per-unit-energy.
- **arXiv:2603.05498** — Sun, Canziani, LeCun, Zhu, *The Spike, the Sparse and the Sink*, 2026.
  The closest anatomy/function-separation paper (massive activations as global "implicit
  parameters" vs sinks as local modulators). Does not anticipate: nothing in the abstract prices
  removal against a matched-energy control, and no cost-per-carried-energy quantity appears.
  (Full-text ablation sections unchecked beyond abstract; flag for the pre-submission read, but
  the framing contains no matched-energy economics.)

Adjacent, for §6's re-priced-literature list (importance claimed without an energy-matched null):
arXiv:2310.17715 *Outlier Dimensions Encode Task-Specific Knowledge* (ablating ODs hurts
downstream; single-OD task completion), plus items 4, 22 already in §G.

---

## Draft actions summary

- §G item 6 → [V] (unchanged text). §G items 23, 24, 18 → [V]; item 23's title corrected per
  block 4 (use the Findings of EMNLP 2022 title; note the arXiv "Outliers" spelling if citing the
  arXiv version).
- §G item 4 → replace with blocks 3a–3c (3d optional), all [V].
- §E naming note: stands verbatim; "Thm 2" attribution confirmed; optionally add "operator norm".
- HOPE: exists (arXiv:2607.21366); if cited, cite as deletion/pruning-instrument prior art,
  consistent-with only.
- Scoop status of the headline inversion: clear as of 2026-08-19 (blocks 8, 9, 10).
