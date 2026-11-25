# High Energy, Low Gain: The Subspace Every Fine-Tune Avoids Is the Cheapest One to Delete

**DRAFT v0 — internal, pre-gate. NOT for distribution.**
Register: pre-G1 (AMUNDSEN different-model critic pass not yet run). Every number below was
re-read this session from the machine-readable artifact named beside it, except rows marked †
(registry-quoted, re-derive at write time). Blocking gates before any public version: §F.

---

## PAGE 1 — THE PAPER

### Abstract

We study 24 fine-tunes of one base model (PaliGemma / gemma-2b family). All 24 avoid the same
small input subspace: gradient flows into it, but weight updates do not come out. Every standard
importance instrument ranks this subspace highly — it carries high activation energy and sits
mid-spectrum, not in the weight null space. Against the standard random-subspace (Haar) null,
deleting it looks strongly load-bearing: +49 perplexity versus +2.1 for a matched-random subspace.
Against a null matched on **removed activation energy**, the comparison inverts: the subspace is
~5× **cheaper** to delete than its matched twin, and the inversion survives a spectrum-matched
control. Yet the model reads it: perturbation dose and damage are monotone at matched realized
motion. The reconciling quantity is **reader gain** — downstream sensitivity per unit of carried
energy — which is 0.13× the random-subspace level exactly there. Energy and function are
separable. We give the statistic that separates them, and a two-step protocol that re-prices
"×-above-random" importance claims.

### 1. The object

Take 24 fine-tunes of one base model, all starting from the same weights. Compute the subspace
that all of them leave alone (the bottom band of the consensus Gram over their weight updates).
This subspace exists beyond a matched-rotation null (75/75 matrices, z ≈ −412). It is not the
weight null space: its overlap with the bottom-32 right-singular subspace is only 2.4× chance,
and the true null space behaves completely differently (reader gain ≈ 0, deletion cost ≈ 0).
It is not the top of the spectrum either (overlap with top-32 singular directions: below chance).
It is a mid-spectrum, high-activation-energy band, shared across every fine-tune. k = 32 is a
knob, not a cliff.

### 2. The old reading, at full strength

Against the field's standard null — a random subspace of the same dimension — deleting this
subspace from the q/k inputs is expensive: +49 perplexity at k = 128 (base 22.4) versus +2.1 for
matched-random, at 17 of 18 layers, BH p = 0. By the standard test, it is strongly load-bearing.
We report this result exactly as we first found it, because we are about to invert it.

### 3. The inversion

The subspace carries ~9% of the layer's activation energy — far more than a random subspace.
Match the null on that: delete a random subspace scaled to remove the **same energy**. The
matched twin costs 4.96× [4.11, 5.94] MORE than the avoided subspace (n = 98 paired windows).
A spectrum-matched control (same energy, same spectral placement, sign-randomized content)
costs 5.03× [4.21, 5.98] more while removing 6.5% *less* energy; the avoided subspace is cheaper
in 94 of 98 windows. The positive control (deleting the top-energy coordinates themselves)
reproduces its banked cost to 0.04%. So the standard null had it backwards: among subspaces of
its energy class, this one is the *cheapest* to delete.

### 4. But it is read

A dead subspace would explain cheapness. This one is not dead. Perturbing it with a dose ladder
at matched realized motion (±3% per rung) produces monotone damage: Spearman ρ = 0.937
(p = 0.005) on magnitude — while sitting *below* the matched twin's damage band at all six
non-zero rungs. The model reads the subspace; it just reacts weakly.

### 5. Reader gain: the statistic that separates energy from function

Define reader gain as downstream sensitivity per unit of carried energy (squared gain of the
weight matrix restricted to the subspace, relative to a Haar subspace). At q_proj the avoided
subspace's median gain is 0.13× Haar; at k_proj and v_proj, ~0.50×. Its complement (the most-
written directions) is *amplified*: 2.6× Haar. The weight null space anchors the scale at ~0.
High energy × low reader gain is the anatomy of the inversion: importance instruments rank by
what the subspace *carries*; deletion cost is set by what downstream weights *read*.

### 6. What follows

Any "×-above-random" claim about a high-energy object is unpriced until the null is matched on
the quantity the object has, then on its spectral placement. This re-prices published
massive-activation and outlier-coordinate importance results, and makes one falsifiable
prediction about capability-preserving fine-tuning: methods that protect activation-covariance
principal directions (e.g. FORA) are partly protecting directions that fine-tuning would not
have moved and that downstream layers barely read. Provenance of the avoidance (the optimizer's
per-coordinate second moment) is treated in a companion paper.

---

## PAGE 2+ — APPENDIX

### A. Results table (verified at artifact this session unless †)

| # | Quantity | Value | Artifact |
|---|---|---|---|
| A1 | Existence vs matched-rotation null | 75/75 matrices, z ≈ −412 † | `2026-06-13_invariant_core_journal.md` |
| A2 | Mid-σ band vs random | 114× † (geometry-only) | `2026-06-13_invariant_core_triv_metrics.json` |
| A3 | Haar-null deletion cost (FUNC) | +49 ppl @ k=128 (base 22.4) vs +2.1 matched-random, +1.1 bottom-σ → 23.8×/44.4×; 17/18 layers; BH p=0 † | `2026-06-18_invariant_core_func_result.md` (critic: SOUND-with-caveats) |
| A4 | Energy-matched inversion (AM-1) | core ΔNLL 0.152 [0.132, 0.174] vs energy-matched 0.757 [0.631, 0.888]; E/C = 4.96× [4.11, 5.94]; n=98 | `amundsen_am1_verdict.json` |
| A5 | Positive control | topenergy32 Δppl 103.58 vs banked 103.62 (reproduces) | `amundsen_am1_verdict.json .validity` |
| A6 | Spectrum-matched control (AM-1b) | S/C = 5.03× [4.21, 5.98] at 6.5% less removed energy; core cheaper 94/98 windows | `amundsen_am1b_verdict.json` |
| A7 | Core's energy share | median 0.090 of layer activation energy | `amundsen_am1b_verdict.json .arms.core32` |
| A8 | Read, dose-monotone (AM-3) | ρ_magnitude = 0.937, p = 0.0048; below twin band 6/6 non-zero rungs; positive control ρ_mag = 0.955 | `amundsen_am3_verdict.json` |
| A9 | Reader gain, q_proj medians | core 0.151 / Haar 1.160 / anti 3.054 / bottom-σ 3.6e-05 / top-σ 15.6 → core/Haar = 0.131, anti/Haar = 2.63 | `amundsen_reader_gain.json` |
| A10 | Reader gain, k/v_proj | core/Haar = 0.504 (k), 0.512 (v) | `amundsen_reader_gain.json` |
| A11 | Not the weight null space | overlap(core, bottom-32 right-singular) median 0.0376 = 2.4× chance (32/2048); overlap(core, top-32) = 0.00023 ≪ chance | `amundsen_reader_gain.json` |
| A12 | Top-energy coordinate overlap | core32 vs 32 highest-energy coordinates; chance 0.00625 | `amundsen_core_topenergy_overlap.json` |

### B. Verdict register (honest-status table — ships with the paper)

| Result | Frozen verdict | Register |
|---|---|---|
| AM-1 inversion | VOID-INSTRUMENT on its planted clause (the planted-clause detector failed); the inversion finding itself is carried by AM-1b | main §3 states this |
| AM-1b spectrum control | FINDING-SURVIVES; **exploratory, single-run** — replication with CIs at both sites is a pre-submission gate | §F.4 |
| AM-3 dose response | AMBIGUOUS under the frozen signed rule, which **failed its own positive control** (signed ρ = −0.5, p = 0.27 on topenergy32); the magnitude reading (ρ = 0.937) passes its positive control (0.955). Both readings ship. | main §4 uses magnitude, labeled |
| FUNC Haar-null cost | critic-passed (SOUND-with-caveats: q-vs-k split unrun; scope = general ppl) | main §2 |

### C. What it is not (each with its control)

- **Not gradient starvation** — gradient share flows in at high rate while motion does not come out.
  ⚠ Scope note: the canonical 16.25×-in / 0.201×-out delivery pair was measured on a **fresh
  5-fine-tune consensus core**, not this paper's 24-fine-tune core (index warning, verified).
  Either recompute delivery on the 24-FT core or scope the sentence to "same-class consensus cores."
- **Not the weight null space** — A11; bottom-σ has gain ≈ 0 and cost ≈ 0; the core has neither.
- **Not top-energy coordinates** — deleting those costs +103 ppl (A5); the core costs 0.15 nats.
- **Not curvature / stiffness** — a structured top-k control is ~16% more gradient-rich and
  18–59% stiffer yet moves ~31× more †(ERLANGEN registry row).
- **Not the BOS/attention sink specifically** — the object is a weight-input subspace defined over
  a fine-tune family, not a token position; see naming note in §E.
- **Not a compact removable handle** — no claim of practical protection or removal is made here.

### D. The two-factor surface (registered as HYPOTHESIS-TO-KILL, not a result)

Candidate law: deletion cost ≈ f(removed energy × reader gain), fit on banked arms, tested
held-out on a bank the fit never saw. Status: NOT yet computed from artifacts (the idea was
derived from result-doc prose, which house rules forbid carrying forward). If it fits with
held-out prediction beating energy-alone: §5 gains a law and the paper's claim type upgrades.
If not: §5 stays qualitative and the paper stands. Compute from `amundsen_reader_gain.json` +
arm verdicts before any draft sentence claims it.

### E. Scope, limitations, naming

- Economics measured in perplexity/NLL only; forcing motion through the subspace buys no
  benchmark capability (AM-7 TRANSIENT-ONLY; mmlu_blankimg is floor-limited at 1.08σ above
  chance and therefore uninformative — headroom declared per benchmark †).
- Mechanism legs are single-lineage (gemma-2b family). The headline inversion has a chartered
  second-family replication: the 14B energy-matched cell (queue addendum item 90, banked inputs,
  ~$0.15). Until it runs, the inversion is one-family.
- "Gradient sink": Chen, Lin & Yao (arXiv:2603.17771) use this term for token-position gradient
  concentration in the backward pass — a different object. This paper's object is a weight-input
  subspace; we avoid the term in the headline and state the distinction here. Their RMSNorm-
  Jacobian result (‖J‖ ≤ ‖γ‖∞/rms(x)) is a candidate architectural account of low reader gain —
  cited as consistent-with, not predicted-by.
- k = 32 sensitivity: the consensus band has no eigengap cliff (λ32/λ31 ≈ 1.00–1.01 †); k is a
  resolution knob, and the width-8 kernel question is deferred to the lineage program.

### F. Blocking gates before any public version

1. AMUNDSEN different-model critic pass (MENDEL G1) — blocks §3–5. $0, dispatchable.
2. AM-1b replication with CIs at both sites (~$0.20) — upgrades exploratory → confirmed.
3. Item 90's 14B energy-matched cell (~$0.15) — the second family.
4. Two-factor surface recomputed from artifacts (Appendix D) — decides §5's claim type.
5. Re-derive all † rows from their artifacts; resolve the delivery-pair scope (Appendix C).
6. Prior-art sweep incl. the naming note, arXiv:2608.05136 delta, arXiv:2410.17174 +
   the outlier-set-vs-core mobility defense verified at the DARWIN artifact.
7. MERCATOR different-model critic — only if any §6/companion-pointer sentence leans on it.

### G. References (comprehensive; tags: [V] verified at source this session, [C] classic/known, [?] verify ID before submission)

**The sink / massive-activation cluster**
1. [C] Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, arXiv:2309.17453.
2. [C] Sun et al., *Massive Activations in Large Language Models*, arXiv:2402.17762.
3. [V] Chen, Lin, Yao, *Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient Regulators in Transformers*, arXiv:2603.17771.
4. [?] The attention-sink survey + structural-origin papers named in the 2026-08 sweep (variance discrepancy / super neurons / dimension disparity) — resolve IDs in the prior-art sweep.

**Optimizer geometry / basis dependence (Paper II's neighbors, cited here as pointers)**
5. [C] Kingma & Ba, *Adam*, arXiv:1412.6980.
6. [?] Balles & Hennig, *Dissecting Adam: The Sign, Magnitude and Variance of Stochastic Gradients*, arXiv:1705.07774.
7. [V] *From Attention to Activation: Unravelling the Enigmas of Large Language Models* (OrthoAdam), arXiv:2410.17174.
8. [V] *The Loss Does Not See the Basis, but Adam Does*, arXiv:2608.05136.
9. [V] Ruan, Zhang, Wang, Zhang, *Muon Learns More Robust and Transferable Features than Adam*, arXiv:2606.09658.
10. [V] *Can Muon Fine-tune Adam-Pretrained Models?*, arXiv:2605.10468.
11. [V] Thomas, *No Subspace to Track: Non-Identifiability and Optimizer State in Low-Rank Training*, arXiv:2607.05872.

**Null discipline / evaluation**
12. [C] Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks*, EMNLP 2019.
13. [V] Basu et al., *Interpretability without actionability*, arXiv:2603.18353.
14. [V] Zhong, Muhamed, Diab, Smith, Raghunathan, *Pando: Do Interpretability Methods Work When Models Won't Explain Themselves?*, arXiv:2604.11061.

**Fine-tuning, preservation, forgetting**
15. [V] Zhou & Xie, *Fora: From Weight-Space to Function-Space Protection in Capability-Preserving Fine-Tuning*, arXiv:2606.31092.
16. [V] Xie, *The Intruder Threshold: A Spectral Law for LoRA Fine-Tuning*, arXiv:2607.23711.
17. [C] Hu et al., *LoRA*, arXiv:2106.09685.
18. [?] Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence*, arXiv:2410.21228.
19. [V] Feng, Ghosal, Springer, Zhong, Raghunathan, *Early Data Exposure Improves Robustness to Subsequent Fine-Tuning*, arXiv:2605.12705.
20. [V] Chaudhury, *Forgetting is Not Erasure: Recovering Latent Knowledge via Transport Keys*, arXiv:2606.02860.
21. [V] Gan & Isola, *Neural Thickets: Diverse Task Experts Are Dense Around Pretrained Weights*, arXiv:2603.12228.

**Outlier coordinates / quantization (the re-priced literature)**
22. [C] Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, arXiv:2208.07339.
23. [?] Puccetti et al., *Outlier Dimensions that Disrupt Transformers*, arXiv:2205.11380.
24. [?] Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*, arXiv:2404.00456.

**VLA context (scope of the fine-tune family)**
25. [V] Grant, Zhao, Wang, *Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models*, arXiv:2603.19233.

*House artifacts backing every number: `amundsen_*.json` (this directory), `amundsen_arms.tsv`,
`2026-08-19_amundsen_result.md`, `studies/lineage/RESEARCH_INDEX.md` rows for invariant_core /
FUNC / ERLANGEN / TENANT / REFEREE, freeze tag `amundsen-freeze-v1.0`.*
