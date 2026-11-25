# Idea board — study the OPTIMIZATION, not the subspace

**Opened 2026-08-19.** Working document. Nothing here is a claim. Every number is a pointer to
recompute; every hypothesis carries the observation that would kill it. Append with dates, never
backfill. Governed by `CLAUDE.md` (epistemics, cloud-only execution, baseline discipline).

---

## 0. The move

Five programs asked *"which subspace does fine-tuning avoid?"* and got an object: the gradient sink.
Then three interventions showed the object is not a property of the network —

| intervention | effect | artifact |
|---|---|---|
| swap Adam → converged SGD+momentum | displacement ratio 0.19/0.20 → **16.28/22.32** | `2026-08-06_tenant_result.md:58-62` |
| rotate the residual stream (function-preserving) | core motion share ×**13.2**; 47× delivery spread collapses to ~1 | `2026-08-15_mercator_journal_cont.md:477-535` |
| per-coordinate denominator → one scalar per matrix | core delivery ×**27.7**, battery 0.83–2.18 | `…journal_cont.md:436-438, 2513-2530` |

**So the object of study was never the subspace. It was the map `gradient ↦ update`.** This board
asks what follows if we take that map as the primary object.

The reframe in one line: *we spent a year measuring the model with rotation-covariant instruments,
studying a phenomenon whose governing symmetry group is not the rotation group.*

---

## 1. Math

### M1 — Adam is steepest descent in a diagonal metric

`argmin_Δ { g·Δ + (1/2η)‖Δ‖²_M }` with `M = diag(√v̂)` gives `Δ = −η M⁻¹ g = −η g/√v̂`.

> **Adam's implicit metric is `M = diag(√v̂)`. Every SVD, span, subspace-angle, Gram-overlap and
> effective-rank statistic in this repo was computed in the Euclidean metric — the wrong one.**

Direct consequence: an instrument upgrade. Recompute the corpus's geometry in the `v̂`-metric,
`⟨x,y⟩_v = Σ x_i y_i / √v̂_i`. Same code, one diagonal reweighting.

### M2 — the symmetry groups, and what they make invisible

Reparametrize `θ' = Tθ`; gradients transform as `g' = T⁻ᵀg`. An optimizer is *equivariant* under `T`
if `Δ' = TΔ` (both runs trace the same functions).

- **SGD:** `Δ' = −ηT⁻ᵀg`, equal to `TΔ` iff `TᵀT = I`. ⟹ **equivariance group = O(n)**.
- **Adam (ε→0):** elementwise square/divide commutes with permutations and with sign flips.
  ⟹ **equivariance group = B_n, the signed permutations (hyperoctahedral group)**.
  (Separately, Adam is *invariant* — not equivariant — under positive diagonal reparametrization.
  That is the familiar scale-invariance and it is a different property; do not conflate them.)
- `B_n ⊂ O(n)`. **The two optimizers agree only on statements invariant to signed coordinate
  permutation.**

> **The diagnosis.** O(n)-invariant statistics (spectra, subspace angles, spans, energy, effective
> rank, Gram overlaps) are *by construction* blind to axis-alignment — and axis-alignment is exactly
> what decides Adam's behaviour. So they are blind to the entire difference between the two
> optimizers.

This retrodicts the program's own unexplained meta-result (`CURIOSITY.md` §2.2): *"order-2
statistical instruments — spans, covariances, spectra, similarity indices — kept dying, while
interactional instruments survived."* They died because they were the wrong covariance class.

**Prescription — the B_n-natural instrument class** (all cheap, none yet run here): per-direction
inverse participation ratio / coordinate mass, `v̂`-metric overlaps, coordinate-support Jaccard,
delivery ratio itself.

### M3 — why the sink is *activation energy*, in three lines

For `y = Wx`, single-sample `G = δxᵀ`, so `G_ij² = δ_i² x_j²` and

```
v̂_ij = E[δ_i² x_j²]  ≈  E[δ_i²]·E[x_j²]  =  a_i · b_j        (rank-1, under δ²⊥x²)
```

so `√v̂ ≈ √a √bᵀ` and the Adam update factorizes two-sidedly:

```
Δ ≈ −η · diag(1/√a) · G · diag(1/√b)          b_j = E[x_j²] = per-coordinate activation energy
```

> **The input-side factor is `1/√(activation energy)`. High-energy input coordinates are suppressed,
> as a power law with exponent −1/2. That is the gradient sink, derived rather than measured.**

This retrodicts AMUNDSEN's measured mechanism — *"high activation energy × low reader gain"*
(`2026-08-19_amundsen_result.md:196-207`) — on the activation-energy half, and it explains
"inherited from pretraining" trivially (activation statistics are the pretrained model's).

**Three falsifiers, all cheap, all offline:**
1. `v̂` is not approximately rank-1 per matrix (measure top-1 singular-value share). Adafactor's
   premise says it should be — but measure it *here*.
2. The right factor of `v̂` does not track measured `E[x_j²]` (correlate them).
3. **The exponent is not −1/2.** Regress `log(delivery per coordinate)` on `log(E[x_j²])`; the
   theory predicts slope **−0.5**. This is the sharpest single test on the board.

**If M3 holds it is worth more than the theory:** the sink becomes computable from **one forward
pass**, replacing a consensus-Gram over 24 fine-tunes. Check against banked HUMBOLDT rows and the
SHACKLETON 14B/32B/72B activation stats before spending a GPU-minute.

### M4 — Adam as damage-minimizing motion allocation

REFEREE measured damage ∝ (realized motion)^**1.418** (`2026-08-06_referee` result; κ > 1,
superlinear). For total damage `Σ_j c_j|Δ_j|^κ` at fixed `‖Δ‖₂` and comparable `c_j`, the minimizer
**spreads `|Δ_j|` equally**. Adam ≈ sign descent ⟹ equal per-coordinate magnitudes.

> **Hypothesis H-alloc: Adam forgets less than a gauge-equivariant optimizer at matched task
> progress, because damage is superlinear in per-direction motion and Adam equalizes motion.**

This reframes Adam not as "adaptive learning rates" but as *damage-minimizing allocation*, and it
sits directly on a published contradiction (§2). Killer: forgetting flat or non-monotone in the
frame-dependence dial at matched task loss.

### M5 — why gradient projection fails under Adam (a small theorem)

Continual-learning methods project `g ← (I − P_S)g`. The Adam update is `Δ = −η(I−P_S)g/√v̂`, and

```
(I−P_S)g/√v̂  ∈  range(I−P_S)   ⟺   diag(1/√v̂) commutes with P_S
                               ⟺   S is spanned by coordinate axes (or v̂ constant on S ∪ Sᶜ)
```

> **Gradient projection is faithful under Adam only if the protected subspace is axis-aligned.**
> Otherwise the preconditioner drags the update back into `S`.

This is the formal version of the repo's own lesson — *"a projected gradient is not a projected
update"* (`memory/project_programs.md`) — and it **prescribes the fix**: rotate so `S` is
axis-aligned. Note the two payoffs coincide: an axis-aligned high-energy `S` is *also* the subspace
Adam sinks by M3. **Align-to-protect gets protection twice, by two independent mechanisms.**

---

## 2. Novelty audit (searched 2026-08-19 — read before claiming anything)

**Taken. Do not claim these.**
- Adam is not rotation-equivariant; coordinate-wise preconditioners break gauge symmetry —
  [Understanding Adam Requires Better Rotation Dependent Assumptions (NeurIPS 2025)](https://papers.nips.cc/paper_files/paper/2025/file/a6ffe4ec7aaa6e7e7d5bd28e14827d3a-Paper-Conference.pdf).
- The equivariance classification (GD / scalar-Adam / Muon / Shampoo equivariant; Adam / RMSProp /
  Lion / signSGD coordinate-wise) **and a one-parameter Adam-p dial from p=1 to a scalar
  denominator** — [The Loss Does Not See the Basis, but Adam Does (arXiv 2608.05136)](https://arxiv.org/html/2608.05136).
  My M2 and the "p-dial" idea are **independently re-derived, not new.**
- `p` as an Adam↔SGD interpolation knob — [Padam](https://openreview.net/forum?id=BJll6o09tm)
  (p∈[0,½], proposed for the generalization gap).
- Second-moment optimizers *cause* outlier/massive activations; reducing adaptivity reduces them —
  [From Attention to Activation (arXiv 2410.17174)](https://arxiv.org/pdf/2410.17174). **This is the
  reverse arrow of M3 and it is published.** M3's contribution can only be the *fine-tuning
  consequence* and the −1/2 exponent, not the association.
- Unlearning is suppression, not deletion; recoverable by relearning —
  [Unlearning Isn't Deletion](https://arxiv.org/html/2505.16831v1),
  [Suppression or Deletion](https://arxiv.org/html/2602.18505),
  [Erase or Hide?](https://arxiv.org/html/2509.22263). **REPRICE's headline is not novel externally
  in 2026.** What is unclaimed is the *mechanism* and a function-preserving test of it.
- Function-preserving paired residual-stream rotations are production technology —
  [QuaRot / SpinQuant](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf).
  We do not need to invent the mechanism; it ships.

**Open, and directly ours.**
1. **Nobody connects gauge/basis-dependence to catastrophic forgetting or to fine-tuning
   preservation.** 2608.05136 explicitly does not cover fine-tuning, forgetting, transformer
   subspaces, massive activations, or residual-stream intervention.
2. **Nobody has asked what QuaRot-style rotation does to *trainability*.** Rotated checkpoints exist
   and are free; the plasticity/forgetting question is unasked.
3. **The literature contradicts itself on Adam and forgetting** —
   [Does Adam Exacerbate Catastrophic Forgetting? (2102.07686)](https://arxiv.org/pdf/2102.07686)
   says Adam is *worse*; [Optimizer-Model Consistency (2605.06654)](https://arxiv.org/html/2605.06654v1)
   finds AdamW forgets *less* than Muon in LLM SFT. **Muon is gauge-equivariant.** So the published
   LLM-scale data point already lines up with H-alloc/M4 — from a paper that offers a different
   mechanism (induced-norm activation regularization) and never mentions frames.
   **Frame-dependence is a candidate variable that resolves a live published contradiction.** That is
   the most valuable unclaimed position on this board.
4. 2605.06654 explicitly does **not** reuse optimizer state across pretraining→SFT. The `v̂`-prior
   idea (T5) is untouched.

---

## 3. Ideas

### Perspective shifts

**P1 — the update is the object, not the gradient.** Every gradient-based interpretability method
(saliency, Fisher, influence functions, EWC, curvature-aware allocation) measures a quantity Adam
then distorts by `1/√v̂` before it becomes change. This may be why RATION/FULCRUM found curvature
useless for allocation: the operative geometry is `diag(√v̂)`, not the Hessian.

**P2 — "what fine-tuning preserves" = the near-kernel of the delivery map.** Not a property of the
model. Predictable in advance, from `v̂`, which every training run already computes for free.

**P3 — the frame is an untuned hyperparameter.** The residual basis is an accident of the
pretraining run. It is function-irrelevant and optimizer-decisive. Nobody tunes it.

**P4 — Erlangen, applied to the optimizer.** ERLANGEN tried to type *model components* by their
invariances and failed (ARI ≈ 0). The move works one level up: **type the optimizers by their
equivariance groups, and read off which of our measurements could ever have seen the phenomenon.**
The program's own failed idea, relocated to where it bites.

### Instruments

**I1 — the reachability map.** From `v̂` alone, predict per-direction delivery: *what this fine-tune
will be able to change, before it runs.* RELAW closed cheap **static weight** reads (R_prin ≡ ‖ΔW‖,
corr −0.987). `v̂` is not a weight read — it is the optimizer's own state. The closure does not
cover it. **Bar: must beat ‖ΔW‖ out-of-sample, LOO, or it dies the same death.**

**I2 — `v̂`-metric geometry.** Rerun the corpus's overlap/span statistics under `⟨·,·⟩_v`. Cheap,
offline, and it directly tests whether the metric was the reason those instruments kept dying.

**I3 — free sink detector** (rides on M3): `b_j = E[x_j²]` from one forward pass vs the 24-fine-tune
consensus Gram. If they agree, the flagship instrument gets ~1000× cheaper.

### Tricks (the deployable end)

**T1 — Gauge-protected fine-tuning.** Take the subspace `S` you want to survive; apply a
QuaRot-style paired rotation making `S` axis-aligned; fine-tune with Adam normally. Two independent
mechanisms protect it (M3 sinks it, M5 makes any explicit projection faithful). Function-preserving,
zero extra parameters, composes with LoRA.
*Asymmetry that makes this the right direction:* **protection is stable, release is transient** —
AM-5b shows a rotated model re-forms its sink by ~3600 steps, and AM-7 shows release buys no
benchmark capability. Build the protect direction.
*Killer:* forgetting on `S` unchanged vs native frame at matched task loss.

**T2 — Gauge-released unlearning.** The inverse, and the one experiment on this board that could
clear the full bar. See §4/E1.

**T3 — ε as the release valve, reinterpreted.** `Δ = g/(√v̂+ε)`: coordinates with `√v̂ ≪ ε` lose
Adam's boost, so raising ε *relatively* releases the high-traffic (sunk) directions. MERCATOR's
ladder: only the rung with `ε/√v̂ = 1.94` moved anything, and it released the core **2.5×**
(`…journal_cont.md:420-450`). Nobody sets ε from the measured `√v̂` distribution; everyone ships
1e-8. **Reframe: ε is the dial for how much of your fine-tune's motion enters the pretrained
model's high-traffic directions.** Free, already in every config.
*Killer:* forgetting/task curves flat across a bracketing ε ladder.

**T4 — the p-dial as a preserve↔plasticity trade.** Padam's `p` exists; using it as a
*frame-dependence* knob for fine-tuning preservation does not. Predict: forgetting monotone
increasing as p→0 (equivariant), plasticity monotone decreasing as p→1.

**T5 — `v̂` priors / shipping optimizer state.** Suppression is established early and static, yet
every fine-tuner resets `v̂` to zero — so the protection is absent exactly during the first steps.
Predict: a disproportionate share of forgetting happens before `v̂` warms up. Fix: initialize `v̂`
from a short pretraining-distribution pass (or, if M3 holds, *construct* it as `a_i b_j` from
activation statistics — free).
*Killer:* damage in the first ~100 steps is a negligible share of total; or warm-start makes no
difference at matched task loss.

---

## 4. Experiment queue (ranked by value ÷ cost)

**E0 — the −1/2 exponent (offline, ~0 GPU).** Test M3's three falsifiers on banked artifacts:
`v̂` rank-1 share; right-factor vs `E[x_j²]`; log-log slope of delivery vs activation energy against
the predicted −0.5. Everything downstream leans on this. Run it first; if the exponent is wrong,
half this board is wrong and that is the cheapest possible way to learn it.

**E1 — gauge-released deletion (the bar-clearing candidate).**
*Question:* is "disconnection, not deletion" an artifact of Adam's frame?
*Mechanism:* if storage lives in high-`v̂` coordinates and the readout in low-`v̂` ones, a
gradient-based deletion procedure moves the readout and cannot reach the storage. That is REPRICE's
MCQ-collapse-with-cloze-retained (MCQ 23.33 at chance / cloze 33.40 of a 38.15 ceiling,
`2026-06-15_reprice_journal.md:218-229`) with a mechanism attached.
*Design:* rerun REPRICE's own deletion recipe under (a) native frame, (b) Hadamard-rotated frame,
(c) scalar denominator — **matched on realized motion, not on lr** (AMUNDSEN's lesson) — and read
the same cloze/MCQ pair on the sealed half.
*Prediction:* the cloze:MCQ damage ratio rises materially in (b)/(c).
*Killer (pre-named):* the ratio is invariant to the optimizer geometry ⟹ storage and readout are
not separated by `v̂`, and the mechanism story dies.
*Why it is the best cell:* the harness, the instrument, the sealed splits and the baselines all
exist. Predictive ∧ novel (§2 item 1) ∧ practical (a better unlearning procedure) — the only cell on
the board with a credible route to all three.

**E2 — the forgetting-vs-frame-dependence curve.** One fine-tune, swept over the p-dial (and/or a
native-vs-Hadamard pair), plotting forgetting against task progress at *matched task loss*. Directly
attacks the published contradiction in §2 item 3. Single figure, small model, cheap.
*Killer:* flat or non-monotone in p.

**E3 — the ε ladder** (T3). Same shape as E2, on a hyperparameter everyone already has. Bracket ε
against the measured `√v̂` distribution — MERCATOR showed three of four rungs sat orders of magnitude
below `√v̂` where ε provably cannot act, so **bracket first or the ladder is noise.**

**E4 — the QuaRot crossover.** Take a shipped rotated checkpoint, fine-tune it, measure
forgetting/plasticity vs its unrotated twin. §2 item 2 says nobody has asked. Cheapest possible
external-validity test of the whole frame story, on someone else's artifacts.

**E5 — `v̂` warm start** (T5). Fresh vs warm `v̂`, damage measured per-step over the first 200 steps.

**E6 — I1 reachability map vs ‖ΔW‖.** Offline on banked runs. Must beat ‖ΔW‖ out-of-sample.

---

## 5. Dead on arrival — do not re-propose

- **"Release the sink → more capability."** AMUNDSEN AM-7: TRANSIENT-ONLY; `mmlu_cloze` (the powered
  benchmark, 4.54σ headroom) puts the rotated arm slightly *worse*. Already refuted once.
- **"The core is precious because it is load-bearing."** At matched removed energy the core is the
  *cheapest* subspace measured (AM-1 5.0×, AM-1b spectrum-matched 5.03×). Protection is valuable for
  **whatever you choose to put in the sink**, not because the native occupant is precious.
- **Any new cheap predictor that does not beat ‖ΔW‖ out-of-sample.** RELAW closed that door.
- **Curvature-informed allocation** (RATION, FULCRUM) and **low-rank subspace surgery for reuse**
  (W13/W14/W15/GraftLM/GATE3/LATABLATE). Closed many ways.

## 6. Standing constraints on everything above

- Cloud-only execution; AWS profile `fuelos` with explicit region; GPU science per `CLAUDE.md`.
- Every "×-above-random" needs a matched null — energy first, then spectral placement. Haar alone is
  invalid for a high-energy object.
- Every frozen decision rule must pass its own positive control before it ships.
- Horizon-match any cumulative statistic; match **realized motion**, never lr or gradient dose.
- Declare benchmark headroom (σ above chance) *before* running an arm that could return a null.

## 7. Open chains, not yet pulled

- **The self-reinforcing loop.** High `E[x_j²]` → high `v̂_j` → suppressed motion → the coordinate's
  statistics persist → high `E[x_j²]`. Write it as a dynamical system; the stability condition would
  predict *when* in pretraining a sink crystallizes, and AM-5b's ~3600-step re-formation is a
  measurement of that timescale. Note the literature's arrow runs the other way (§2), so the honest
  object is the loop, not either arrow.
- **Architecture × optimizer.** If sinks are made of massive activations, anything that removes them
  (QK-norm, softmax-with-null-slot, attention-sink slots) should weaken the sink — i.e. change what
  fine-tuning preserves. Untested anywhere.
- **Predicted sink strength by optimizer:** Adam ≈ Adafactor > large-ε Adam > Padam(p<½) > SGD ≈
  Muon/Shampoo. One figure. [Can Muon Fine-tune Adam-Pretrained Models? (2605.10468)](https://arxiv.org/pdf/2605.10468)
  is adjacent prior art — cite-verify before designing.
- **LoRA in this frame.** Adam is applied elementwise to `A` and `B`, not to `BA`, so the adapter's
  reachable span is frame-shaped in a way nobody has written down. Connects to the repo's own
  unexplained anomaly that rank-32 adapters confined *in* the core beat ⊥-core endpoints.

---

# 8. The first paper (added 2026-08-19)

Scored four candidate papers on the `paper-evaluation` rubric, using **only banked results** —
what we could defend today, not what we hope to run. Agreement-bias rule applied: the candidate
that flatters the program got the harder read.

## 8.1 Candidates and scores

| candidate | claim type | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | tier |
|---|---|---|---|---|---|---|---|---|---|---|
| **A — the sink is an optimizer artifact** | mechanism + phenomenon | 3 | 2 | **3** | **3** | **3** | 2 | **1** | 3 | SOLID, ENDURING-capable |
| B — energy-matched nulls invert "load-bearing" | corrective | 2 | 3 | 3 | 3 | 2 | 2 | 2 | 2 | SOLID (genre ceiling) |
| C — rotation-covariant instruments are blind | theory/methods | 2 | 3 | 2 | 1 | 1 | 1 | 2 | 1 | MEDIOCRE |
| D — what fine-tuning preserves is optimizer-set | law | 3 | – | – | – | – | – | – | 3 | **not writable** (E2 unrun) |

**Decision: write A. Fold B into it as the controls section. C is a paragraph. D is the sequel.**

Reasons, in the rubric's terms:
- **A's D3/D4/D5 are genuinely 3s** and that is rare. M-Q carries a *provable* double invariance
  (function preserved by construction and gated; gradient share invariant by algebra and verified
  0.0768 → 0.0794 across five gauges), plus a seven-bank structured battery. We report AM-7 (the
  intervention buys nothing), AM-1 (our own prior claim inverts), the failed ε monotonicity gate,
  and ERLANGEN's two retracted claims. Adverse results kept is the strongest D4 signal there is.
- **A's D7 is the whole problem.** Every mechanism leg — ERLANGEN, TENANT, M-Q, M-A3 — is
  gemma-2b-family. AM-1 is Qwen-14B but that is the *ablation* leg, not the keystone. One family
  on the keystone caps A at SOLID, because ENDURING requires no dimension below 2.
- **B first would be strategically wrong**: it spends the corrective (retracting our own FUNC
  reading) without delivering the mechanism that replaces it, and the rubric caps the corrective
  genre at SOLID anyway.
- **C collides with published work** (§2) and would score D8 = 1: more decimal places on a
  consensus that arXiv 2608.05136 already set.

## 8.2 The two additions that decide the tier

1. **Keystone gauge experiment on a second family.** Qwen-14B images already exist from
   SHACKLETON/AMUNDSEN. D7: 1 → 3. *This is the difference between SOLID and ENDURING.*
2. **One forgetting/preservation figure at matched task loss** (E2). Answers A1 — "what would
   someone build on this?" — with a consequence rather than a curiosity. Converts *cited* into
   *used*.

Free upside, run regardless: **E0's −1/2 exponent.** If the slope lands, §7 stops being a
mechanism sketch and becomes a *law that predicts the effect size*, and laws are the load-bearing
kind (Chinchilla anchor). If it fails, we delete one section and the paper is unharmed.

## 8.3 Structure

Working titles: *The Conserved Subspace Is the Optimizer's* · *Conserved Under Fine-Tuning,
Created by Adam* · *A Gradient Sink in Pretrained Transformers*.

| § | content | evidence (all banked unless marked) |
|---|---|---|
| 1 | Intro. Position explicitly against the gauge-equivariance literature: they classify optimizers and study interpolant selection; we exhibit the object in a pretrained transformer and follow it into fine-tuning. | §2 audit |
| 2 | **The measure.** Define delivery `D(U) = motion share out ÷ gradient share in`. Everything is read in it; it is the thing a reader reuses. | — |
| 3 | **The phenomenon.** A q/k input subspace 24 same-init fine-tunes avoid; 16.25× gradient in, 0.201× motion out (~80×). Not the null space — `bottomsigma32` has reader gain exactly 0 and ablation cost ≈ 0. | invariant_core; ERLANGEN |
| 4 | **Boring explanations, swept first.** Not curvature, not gradient availability: the top-k eigenspace is 16% more gradient-rich and 18–59% stiffer yet moves ~31× more. | ERLANGEN structured control |
| 5 | **Keystone — it is the basis.** Two invariances (function, gradient share) leave the frame as the only free variable; the sink moves 13.2×, the 47× delivery spread collapses to ~1, and the ordering is monotone in residual axis-alignment (0.0137 < 0.0337 < 0.123 < 0.1805). Every *other* bank's motion falls ⟹ redistribution, not rescaling. | MERCATOR M-Q |
| 6 | **It is the per-coordinate denominator.** Scalar denominator → 27.7× against a 0.83–2.18 battery; ε bracket (only `ε/√v̂ = 1.94` acts, 2.5×); converged SGD moves it to its own gradient ratio. Three edits to one term, agreeing. | M-A3, TENANT |
| 7 | **Provenance + theory.** Inherited from pretraining; concentration scale-stable 14B→32B→72B γ-corrected; `v̂ ≈ a bᵀ` ⟹ input factor `1/√E[x²]`, exponent −1/2. | CORE-PROVENANCE, SHACKLETON, **E0 (unrun)** |
| 8 | **What it is not** (folds candidate B). Haar says load-bearing (6×); energy-matched inverts (5.0×); spectrum-matched agrees (5.03×); the model *does* read it (ρ = 0.937, monotone). Mechanism: high energy × low reader gain (0.131× q, 0.50× k/v, 0.87× off-path). **We retract our own prior reading.** | AMUNDSEN AM-1/1b/3 + reader gain |
| 9 | **Consequences.** (a) gradient projection under Adam is faithful only for axis-aligned subspaces — 3-line proof + demo; (b) rotation-covariant instruments are structurally blind; (c) the measured trade: rotation buys training-task loss (2.4641 vs 2.5085), pays ppl (25.424 vs 23.039), converts to **no** benchmark capability, and the release decays by ~3600 steps ⟹ **protection is stable, release is transient**; (d) forgetting vs frame-dependence. | M5, M2, AM-2, AM-7, AM-5b, **E2 (unrun)** |
| 10 | Limits + the defect ledger as an appendix. | — |

## 8.4 Blockers, in order

1. **MERCATOR result doc + different-model critic pass.** The keystone is Tier C in our own
   ledger — no result doc, critic half outstanding. Nothing ships before this.
2. **AMUNDSEN different-model critic pass.** §8 rests entirely on it.
3. Second-family gauge cell (§8.2 item 1).
4. E0 exponent (free).
5. E2 forgetting figure (§8.2 item 2).
6. M5 projection demo.

## 8.5 The most likely way this dies — and the pre-emption

**Reduction to the published outlier-features story.** A reviewer says: the sink is just the
massive-activation coordinates, and "second-moment optimizers cause outlier features" is already
published (arXiv 2410.17174). If the sink ≡ outlier set, our paper is a corollary.

We already hold the defense and it must be *in* the paper: DARWIN's surprise-mining pass found the
sink↔outlier association is **specific in k/v (10–45× above every structured twin) but a low-σ
byproduct in q**, and — the decisive part — **the outlier set is MOBILE across fine-tunes while the
sink is FIXED** (k_proj overlap ordering: base 0.385 > vqav2 0.313 > π0 0.287 > pt224 0.281 >
refcoco 0.260). Two objects that drift apart are not one object. Verify both at the artifact before
the paper leans on them.

Second threat: **arXiv 2608.05136 already runs a gauge-rotated twin protocol.** Read it in full and
write the delta explicitly before committing to the framing.
