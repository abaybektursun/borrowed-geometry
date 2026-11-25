# What fine-tuning taught us about ML's conceptual vocabulary

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**A working note on how the PaliGemma 2 lineage study nuances the terms the field uses
interchangeably. It separates a five-layer *measurement stack* — *distribution, geometry,
features, computation, capability* — split by a single representation/function fault line, from the
*cross-cutting terms* that operate over it — *substrate, install, preservation*. Treating any of
these as aligned is a systematic error. Each term is pinned two ways — a **first-principles
definition** (the math it reduces to, §0.5) and the **nuance** our experiments force on it (§2) —
anchored to a SOTA definition where one exists, and flagged as *ours* where it is novel
(*encoded-vs-used as a graded seam*, *fault-line width*).**

- **Status:** synthesis / position note. Every conceptual claim is tied to a specific
  experiment (provenance table, §7); the *experiments* are confirmatory-or-discovery as labeled
  elsewhere, the *conceptual generalizations* here are **well-grounded hypotheses about the
  vocabulary**, demonstrated on one carefully-chosen public system — not proofs that the terms
  are universally broken. The honest claim: the terms **dissociate in at least one important real
  case**, so the field's casual conflation is unsafe.
- **System:** SigLIP + Gemma 2 → PaliGemma 2. Public at every stage, directly diffable — which is
  why it can expose these dissociations at all.

---

## 0. The one observation everything follows from

We kept measuring "preservation" at one level and "destruction" at another, **in the same model,
at the same time**:

> The fine-tuned language model **kept its features** (no new ones installed — W4/W9) and **kept
> its text-token geometry** (subspace overlap 10–18× the random floor — W8) — two
> representational-preservation signals on the *very same decoder* — **yet it had lost the ability
> to answer free-standing text questions** (MMLU at chance: **25% vs base 53%** — W11-A; isolated
> to the decoder *weights* by a swap-back diagnostic, so it is not a forward-condition artifact).

Each of those is a "the model preserved X" signal. Together they say something the field's
vocabulary is not built to express: **the model preserved its representations and lost its
capability — at the same time.** (A separate experiment sharpens the same gap from the other
direction: a no-retrain rank-8 weight graft recovers **58%** of the output-distribution (KL) gap — up
to ~88% at higher rank — while installing **0%** of the task — GraftLM, §2 (Ability/Capability). Distribution-loss and capability-loss are *opposite
directions* of one dissociation, and must not be collapsed: MMLU-at-chance is *forgetting an
existing* ability; 0% RefCOCO is *failing to install a new* one.) Once you take this seriously,
several words ML uses as near-synonyms have to be pulled apart.

## 0.5 First principles — what each term reduces to

Before the nuance (§2), the bare mechanism. Each term collapses to a small piece of math on the
activation `h` or the weight `W`. The stack (§1) *is* the top of this list: *distribution, geometry,
features* are things you read **off `h`** (representation); *computation, capability* are things `W`
**does with `h`** (function).

| Term | First-principles definition | Plain gloss |
|---|---|---|
| **activation / hidden state** | `h = φ(Wx + b)` — the vector a layer outputs (idealization — see conventions below) | the actual numbers flowing |
| **distribution** | `p = softmax(W_U · h_final)` over the vocabulary (`W_U` = unembedding, `h_final` = last-layer `h`) | the output probabilities |
| **geometry** | arrangement of activations — Gram `hᵢ·hⱼ`, cosines, distances | *where* the points sit |
| **features** | **directions** `dᵢ` with `h ≈ Σᵢ aᵢ dᵢ` (SAE dictionary); coefficient `aᵢ = ReLU(⟨h, eᵢ⟩ + bᵢ) ≥ 0` (encoder `eᵢ`, decoder `dᵢ`) | the meaningful axes `h` is built from — **not `h` itself** |
| **representation** | the carrier `h` + whatever a *simple readout* (defined below) extracts from it, no extra compute | what the model holds |
| **encoded** | property `P` is encoded iff a *simple readout* recovers it: `∃ w, b: ⟨w, h⟩ + b ≈ P` | "it's in there, readable off `h`" |
| **computation** | the learned map between features: `h_out = W h_in`; its rewrite `M = UᵀΔWV` | *how* features combine — the edges |
| **capability** | `score(task)` of the argmax/policy behaviour — obtained by *running the task* | what it can actually DO |
| **used** | property `P` is used iff ablating it changes behaviour by `≥ ε` (causal: amnesic / interchange) | "it drives the output" |
| **substrate** | the pretrained weights you start from, `W_before` | the foundation weights |
| **install** | `W_after = W_before + ΔW`, with ΔW such that `score(task) ≥ θ` | making it do a new thing |
| **gain vs routing** | in `M = UᵀΔWV` (full basis): gain `‖diag M‖²` (rescale `vᵢ→uᵢ`), routing `‖offdiag M‖²` (couple `vⱼ→uᵢ`); the two sum to `‖ΔW‖²` (§3.6) | turn knobs vs rewire |
| **content-addressable retrieval** *(was "retrieval-geometry")* | `out = Σⱼ softmax(q·kⱼ)·vⱼ` — similarity lookup over stored directions | recall by resemblance |
| **fault-line width** | `width(C) := 1 − mean_{P: decodability(P) ≥ τ} causal-use(P)` ∈ [0,1] — how far *encoded* overshoots *used* | gap between *readable* and *actually-used* |
| **distribution: content vs shape** | content = *where* the mass points (argmax identity, KL to a reference); shape = *how concentrated* (entropy / answer-logit spread / Brier vs the uniform reference) | which option vs how sure |
| **calibration** | `P(correct \| confidence = c) ≈ c`; at one operating point: Brier ≈ the uniform value while score ≈ chance | confidence tracks correctness |
| **manifest vs latent capability** | manifest = `C_T(M, 0)`; latent = `C_T(M, type, b)` = best `score(T)` reachable from `M` within edit budget `b`, type ∈ {prompt, params/rank, data, steps} | what it does vs what it can cheaply become |

The single most common error is reading a left-of-seam fact (a feature fires, CKA is high, KL closed)
as a right-of-seam fact (the model can do the task). §2 takes each term and shows where that fails.

*Conventions.* (i) **"Simple readout"** — the probe class that defines *representation*, *encoded*, and
*decodability* — is a single affine map `w·h + b`, optionally with a top-k / L1 sparsity budget; no
nonlinearity, no iteration. Everything "readable off `h`" is read by this class. (ii) **"Re-weighting"**
is used throughout as the umbrella for the computation change (re-use without adding directions). Its
*form* is now **measured** (W12, §2-Computation / §3.6): **MIXED, gain-enrichment-dominated** (gain 18×
over the matched-random null but only ~0.5% of energy), with the *function* carried elsewhere — routing
(carries forgetting) and an out-of-span term the install *requires* (in-span insufficient; whether
out-of-span is functionally privileged is **untested**): **enrichment ≠ energy ≠ function**. (iii) `h = φ(Wx + b)` is a **single-matrix idealization**; in
a transformer the real carrier is the residual stream `h_ℓ = h_{ℓ−1} + Attn + MLP` — the simplification
changes none of the definitions here.

## 1. The dissociation stack

Five layers the field usually treats as one thing ("what the model knows/does"). The cut is
principled, not arbitrary: **each layer is what a different standard instrument targets** (right
column) — which is exactly what lets the instruments *disagree*. Read top = most surface /
directly measurable, bottom = deepest / behavioral:

```
  REPRESENTATION  ┌ distribution  — the output probabilities            (KL / log-prob)
   (summaries,    │ geometry      — where activations sit               (CKA / mutual-kNN / subspace)
    preservable)  └ features      — the re-usable directions            (SAE / crosscoder dictionary)
  ── fault line ───────────────────────────────────────────────────────────────────────────────
  FUNCTION        ┌ computation   — how features are weighted / routed  (circuits / patching)
   (the mechanism)└ capability    — what the model can actually DO       (behavioral task eval)
```

The field measures an upper layer and infers a lower one — *"the geometry converged, so it
understands"; "the feature is present, so it can use it"; "the KL closed, so it learned the
task."* **Our program shows every one of those inferences failing.** (The representation-inspection
check is the field's *established* practice for fine-tuning, which is why the failure matters:
probing + representational-similarity analysis find fine-tuning "conservative," preserving
pretraining features — Merchant et al. 2020, arXiv:2004.14448; what transfers is similar features and
behaviour — Neyshabur et al. 2020, arXiv:2008.11687; fine-tuning "largely preserv[es] the original
spatial structure" — Zhou & Srikumar 2021, arXiv:2106.14282; the standard similarity instruments are
CKA, Kornblith et al. 2019, arXiv:1905.00414, and model stitching, Bansal, Nakkiran & Barak 2021,
arXiv:2106.07682. **Our wide-fault case is the counterexample**: these "preserved" verdicts coincide
with a behaviourally absent capability.) But the layers do **not** all
move independently — the honest cut is a single **representation / function fault line**: the upper
three (*distribution, geometry, features*) are **representational summaries** and were preserved
*together*; the lower two (*computation → capability*) are the **function** and were rewritten
*together*. Capability is the **behavioral readout of the computation**, not a fifth thing that
floats free of it — the two co-move. **For the *wide-fault* capabilities measured here (LM text-QA,
compositional state — W4/W9, W8 vs W11-A) the dissociation runs across the fault line, not within
it** — representation preserved and computation rewritten as separate blocks. "Preserved together /
rewritten together" is a property of that **wide-fault LM subsystem, not of the layers in general**:
for *narrow-fault* capabilities the seam nearly closes (next paragraph).

**The fault line, operationally, is the *encoded* vs *used* boundary.** The upper block is what is
*encoded* in the activations — recoverable by a simple readout (probing is **correlational**, not
proof of use — Belinkov 2022, arXiv:2102.12452). The lower block is what is *used* — what changes
behaviour when you ablate it (causal: amnesic probing, Elazar et al. 2021, arXiv:2006.00995;
interchange interventions / causal abstraction, Geiger et al. 2023, arXiv:2303.02536). **Encoded ⇏
used** — and even *encoded ⇏ linearly-accessible* (Garg, Kleinberg & Peng 2026, arXiv:2602.11246 —
recent single source, verify before external citation). So **cross the seam with a causal test, never
with decodability** — which is exactly what W5 (patching) and the W11-A swap-back do. The seam also
has **variable width**: for some capabilities representation nearly *is* function (narrow-fault,
§2-Retrieval-geometry), for others they diverge (wide-fault); *fault-line width* is our own quantity,
not a literature term.

(*substrate*, *install*, and *preservation* are **not layers** — they are cross-cutting
operations *over* the stack, treated as such in §2.)

---

## 2. Concept by concept

### Representation (the umbrella — the preserved side)
- **First principles.** The carrier `h = φ(Wx+b)` plus whatever a *simple* (linear/sparse) readout
  pulls from it without further computation — its distribution, geometry, and feature-coordinates.
  SOTA pins it to the **Linear Representation Hypothesis**: high-level concepts are encoded as
  **directions** in activation space (Park, Choe & Veitch 2023, arXiv:2311.03658), with
  **superposition** packing more features than dimensions onto overlapping directions (Elhage et al.
  2022, arXiv:2209.10652).
- **The field's usage.** Used for both the *vehicle* (the activation / its directions) and the
  *content* (what it is "about"), and as a near-synonym for "what the model knows."
- **What we found.** The three upper-stack layers are all **vehicle-level** read-offs of `h`, and
  were **preserved together** while the function under them was rewritten (W4/W9 + W8 vs W11-A).
- **The nuance.** Here "representation" = **vehicle-level linear-direction geometry**, not
  content/aboutness. It is the *preservable-summary* side of the fault line — **necessary substrate,
  never sufficient evidence of capability.**

### Encoded vs used (the fault line, operationalized)
- **First principles.** `P` is **encoded** in `h` iff a simple probe recovers it (`∃ w: ⟨w,h⟩ ≈ P`);
  `P` is **used** iff removing it changes behaviour (causal: amnesic ablation / interchange). Two
  different predicates on the same `h`.
- **The field's usage.** "The model encodes / represents X" is read as "the model uses X" — a probe
  hit taken as evidence of function.
- **What we found.** Encoded ⇏ used, twice over: text features/geometry **encoded** but text-QA **not
  used** (W8 + W11-A); a rank-8 graft makes the distribution **encode** the answer (58% KL) while the
  policy **never uses** it (0% RefCOCO — GraftLM).
- **The nuance.** Three nested strengths, weak→strong: *decodable ≠ used* (Belinkov 2022,
  arXiv:2102.12452) ⊂ *encoded ≠ linearly-accessible* (Garg, Kleinberg & Peng 2026, arXiv:2602.11246 —
  verify) ⊂ *use = causal* (Elazar 2021, arXiv:2006.00995; Geiger 2023, arXiv:2303.02536). Anthropic
  (2024, *Mapping the Mind*): "understanding the representations the model uses doesn't tell us how it
  uses them." **Measure use causally, never by decodability.**

### Features
- **First principles.** A layer emits an *activation* `h = φ(Wx+b)` — a vector, i.e. the *geometry*
  layer (where the point sits). A **feature is not `h`**; it is a **direction** `d` in `h`-space, and
  `h` decomposes as a sparse sum `h ≈ Σᵢ aᵢ dᵢ` (what an SAE recovers), feature *i* firing by its
  coordinate `aᵢ = ReLU(⟨h, eᵢ⟩ + bᵢ) ≥ 0` (encoder direction `eᵢ`; reconstruction uses decoder `dᵢ`).
  Casual ML calls `h` itself "the features" (CNN feature-maps); our
  SAE/LRH sense means the **directions `h` is built from** — and that activation-vs-direction split is
  the seam this whole doc rests on.
- **The field's usage.** A "feature" (an SAE/crosscoder latent — an interpretable direction) is
  treated as the *unit of what a model knows*: "the model has a feature for X" stands in for "the
  model represents / can do X."
- **What we found.** The multimodal rewrite installed **no new features** (emergent fraction = 0
  within instrument resolution, two independent instruments, width-robust — W4/W9) and **preserved the text-token feature
  geometry** (W8) — and yet **overwrote the text-QA capability** (W11-A). The *same dictionary of
  directions* supports a *different capability profile*.
- **The trap to disarm first: "no new features" is not "no new learning."** This is the single most
  natural misreading, and it is wrong. The LM learned a *great deal* — its weights changed
  **full-rank, every layer** (W1) and its behavior changed enormously (gained grounded reading, lost
  text-QA). It simply did **not** learn by *adding directions*; it learned by **re-weighting the
  directions it already had.** Recipe analogy: the **ingredients** (features) are unchanged, the
  **recipe** (the weighting/computation) is rewritten, and so the **dish** (capability) is new. The
  SAE inspects only the *ingredient list*, sees the same directions, and reports "no new features" —
  which is true of the ingredients and says **nothing** about the recipe. Worse, the recipe change
  is *full-rank* and the feature-lens is *low-rank by construction*, so it **cannot** see the
  re-weighting even in principle. "No new features" is partly the **lens going blind**, not the model
  standing still.
- **The nuance.** A feature is a re-usable **direction**; it is *not* the computation that uses
  the direction for a task. A feature being present (firing, decodable) does **not** entail that
  the capability depending on it is intact. Features are **necessary substrate, not sufficient
  evidence of capability.** And "feature" is **instrument-relative** — "no new features" means
  "none the sparse dictionary can represent" (FVU left 2–22% unmodeled); the canonical-units
  problem is real, the feature is partly an artifact of the chosen basis, not a model-intrinsic
  atom.

### Ability / Capability
- **First principles.** `score(task)` of the model's argmax/policy behaviour — obtained by *running
  the task*, not by inspecting `h`.
- **The field's usage.** Used interchangeably with "performance," "the model knows X." Treated as
  a stable, monotone property — fine-tuning *adds* capability.
- **What we found.** (i) **Distribution ≠ capability:** a rank-8 edit closes 58% of the KL gap but
  installs **0%** of the task (GraftLM) — a model can have the distributional ingredients and
  still never emit the right token (the `<loc>`-emission cliff). (ii) **Capability is
  re-allocated, not stockpiled:** the LM traded free-standing text-QA *for* grounded reading
  (W11-A) — fine-tuning **moved** capability, it didn't simply add it.
- **The nuance.** Capability is an **argmax/policy-level, behavioral** property — distinct from the
  distribution that surrounds it and from the representations that feed it. It is a **budget that
  gets re-allocated**, not a monotone accumulator. It must be measured by *doing the task*, not by
  how right the representation or the output distribution looks. All three dissociate.

### "Capability" carries three indices — name them, especially in π *(added 2026-06-13)*
"Capability" is never one thing; a bare use is ambiguous. It carries **three independent
subscripts**, two of which the program already disciplines and one — the **interface** — that has
been implicit and is the dangerous one in the robot-policy (π) work.

- **Task `T`** — *which* ability (text-QA vs grounding vs robot control). Tracked: `C_T` is
  task-indexed by construction.
- **Budget `(type, b)`** — manifest `C_T(M, 0)` vs latent `C_T(M, type, b)` (§2-Manifest-vs-latent).
- **Readout / interface `R`** — *through what interface* the task is run. Implicit in PG2 (the
  text-shell was the natural reader); **counterfactual and load-bearing in π**, where the same
  decoder read three different ways gives three different "capabilities." Write capability as
  **`C_{T,R}(M, budget)`** — minimally, always name the **task @ interface**.

**The capability ledger (every distinct object "capability" has named in this program):**

| label | task @ interface | what measures it | status |
|---|---|---|---|
| `MMLU@base-text-shell` | free-standing 4-way text QA; decoder run as a standalone LM through **base** `embed_tokens`/`lm_head` | W11-A, W16, W17, SAV, SHARP | deleted (manifest) / re-priceable (latent); in π **fully counterfactual** — the decoder never runs this way in deployment |
| `RefCOCO·VQA@VLM-forward` | grounded image-conditioned language (what PaliGemma is *for*) | A1 tower-swap, GraftLM | retained in PG2 ("re-specialization, not collapse"); 0% installed by a rank-8 graft |
| `LIBERO@native-policy` | closed-loop action success (what π0/π0.5 are *deployed to do*) | — | **NEVER measured here** — geometry-only firewall; the deferred function arm |
| `MMLU@π0-own-embed` | same text QA, read through the policy's **own** input embeddings | — | **untested**; the decisive readout that would separate *erased* from *co-adapted-away-from-the-base-reader* (VLAT open item) |

**The three π traps a bare "capability" invites — never collapse these:**
1. "π0 deleted the capability" **must** mean "`MMLU@base-text-shell` scores at chance" — *not*
   "π0 lost reasoning," and emphatically *not* "π0 is a worse robot." π0 **gained** its deployed
   ability (`LIBERO@native-policy`); the loss is on an axis π0 is never asked to serve.
2. "Deleted" = inaccessible **through that interface** ≠ erased from the weights. SHARP-2 proves the
   gap: `MMLU@base-text-shell` re-prices at 64k (so it is present in *some* form), and the
   own-embed readout that would settle erased-vs-relocated is untested.
3. The program measured a capability π0 is **never asked for** (text QA) and did **not** measure the
   one it **exists for** (robot success). So no statement here bears on whether π0 is a good robot —
   and the geometry track ("π0 *extends* PG1's directions", E2b/N5C) is a claim about
   **computation/substrate**, not capability at all. *Extends* (weights) and *deleted*
   (`MMLU@base-text-shell`) are different objects, not a contradiction (§1: different rulers).

**The discipline.** Never write bare "capability." Whenever a sentence says
preserved / deleted / consumed / installed, it names the **task** and the **interface** (and the
budget when relevant) or it is ambiguous. This is the third disambiguation axis, alongside the
**level** subscript (§2-Preservation) and the **budget** subscript (§2-Manifest-vs-latent).

### Calibration & dispersion (the distribution layer splits in two) *(added 2026-06-10, W16 fold)*
- **First principles.** The output distribution `p` carries two separable properties. **Content**:
  *where* the mass points — argmax identity, KL to a reference. **Shape**: *how concentrated* it is —
  entropy / temperature; operationally, per-item answer-option logit spread (**dispersion**) and Brier
  score against the uniform reference (4-way uniform ⇒ Brier 0.75). **Calibration** is the
  shape-vs-truth match: `P(correct | confidence = c) ≈ c`.
- **The field's usage.** "The distribution is preserved/recovered" is stated as one property (a KL
  number), and margin/logit-gap statistics are read as graded evidence of retained knowledge —
  conflating the two halves.
- **What we found (W16).** On the deleted decoder the two halves **dissociate**: content is gone
  (accuracy at chance; rank-AUC vs floor ns; *fewer* correctly-top-ranked items than a random decoder,
  0.221 vs 0.239) while shape is intact and **matched to its own ignorance** — near-uniform answer
  logits (spread 0.361 vs the random decoder's 1.980, ≈5.5×) and Brier 0.774 ≈ the uniform value,
  where the random decoder is sharp-and-wrong (1.116). A +1.70-nat margin elevation over the floor —
  superficially "retained signal" — is fully accounted for by this dispersion difference. So
  margin-type statistics **scale with logit spread** and are dispersion-confounded as deletion probes;
  rank statistics (AUC) are the dispersion-invariant readout. (Caught by the W16 result-critic; the v1
  "retained-signal tail" reading is retracted.)
- **The nuance.** Say **preserved-at-distribution-shape**, never "calibration machinery": the
  measurement is a *property of the outputs* at one operating point (uniform confidence at chance
  accuracy), not an identified mechanism and not graded calibration across confidence levels. The
  candidate mechanism — trained hidden-state norms/geometry preserved (W8) feeding a co-adapted
  unembedding (+ the architecture's logit softcap), so deletion rewrote *content* without un-training
  *scale* — is a **labeled hypothesis, untested** (its causal localization is open). The
  trained-then-deleted state is **calibrated-at-the-floor**: knowledge deleted, uncertainty profile
  sane — distinguishable from never-trained (sharp + wrong) by shape alone, with zero item-level
  knowledge required.

### Manifest vs latent capability (the dispositional layer) *(added 2026-06-10; estimand frozen in the 2026-06-09 dispositional program spec)*
- **First principles.** `C_T(M, type, b)` = best `score(T)` reachable from `M` within edit budget `b`
  of a given type ∈ {prompt, params/rank, data, steps}. **Manifest** capability is the zero-budget
  point `C_T(M, 0)` — what §2-Capability measures. **Latent** capability is the rest of the function.
- **The field's usage.** Fragmented, one budget axis per community: *elicitation* / evals-as-lower-
  bounds (frontier evals), *relearnability* and *suppression-vs-erasure* (unlearning), *plasticity*
  (continual learning), *savings* (cognitive science), *effective data transferred* (transfer scaling
  laws). No source measures one capability across budget types on one model.
- **What we found so far.** For the deleted text capability the measured points are: prompt budget
  → 0 (W14-R, 18 transforms); zero-gradient weight perturbation → 0 (W16: quantization + noise,
  two-stage screen→confirm); data-free rank budget → a cliff (no recovery below ~hundreds of
  *specific* ΔW-subspace directions — GraftLM/E-Q1; half-restore ≈ full-rank — W14 arm-3). The
  **data axis — the one reuse economics actually price — is unmeasured** (W17 on PG2; SAV-π along
  the deployment chain: conserved vs consumed).
- **The nuance.** "Has the capability" needs a **budget subscript** the way "preserved" needs a level
  subscript (§2-Preservation): every behavioral eval is a lower bound (the elicitation reading), and
  "deleted" so far means *deleted at every budget we probed*, not at all budgets. The open redemption
  hypothesis (pre-registered direction, untested — SAV-B): the preserved representational block may
  certify **latent** capability (cheap relearnability) even though it provably fails to certify
  **manifest** capability — which would make the upper stack the dispositional layer's instrument
  rather than a broken one.

### Geometry
- **First principles.** The arrangement of the activation set — Gram `hᵢ·hⱼ`, cosines, distances.
  Answers *where the points sit*, not what is done with them.
- **The field's usage.** "Representation geometry" (CKA, mutual-kNN, the Platonic Representation
  Hypothesis) is used as a proxy for *representational content* — converging geometry ⇒ converging
  "understanding"; alignment ⇒ shared meaning.
- **What we found.** (i) The model **ingests image information without geometric convergence** —
  image tokens are *not* pulled into the text manifold; alignment fails the Platonic prediction
  (W3). Ingestion ≠ alignment. (ii) Text geometry was **preserved** while text capability was
  **destroyed** (W8 + W11-A). (iii) The geometry instruments were the **least reliable** in the
  whole program — projector-space artifacts (W3) and underpowered anchors (W10).
- **The nuance.** Geometry is a **descriptive statistic of where vectors sit** — neither necessary
  (ingestion works without convergence) nor sufficient (preserved geometry, lost capability) for
  capability. It answers *"where are the activations,"* not *"what does the network do with
  them."* Using geometric alignment as a proxy for function is shown to be unsafe on a real
  system.

### Computation (of the network)
- **First principles.** The learned linear map between features, `h_out = W h_in`; its fine-tuning
  change decomposed `M = UᵀΔWV` (gain on the diagonal, routing off it). The **edges**, where
  capability lives.
- **The field's usage.** Often implicit, and frequently conflated with representation — "the model
  computes/represents X" used as one claim.
- **What we found.** (i) The image→answer pathway is a **depth-ordered circuit** (lower-LM ingest →
  upper-LM read — W5), and its locus is **functional, not parametric**: the weight change is
  *uniform full-rank across depth* (W1), so "where the computation is" ≠ "where the weights
  changed." (ii) Capability was overwritten (W11-A) precisely while features/geometry persisted —
  so **the thing that changed is the computation**, the weighting/routing over a fixed feature
  set.
- **The nuance.** Computation is the **coupling / weighting / routing over features** — a separate
  object from the features (directions) and the geometry (arrangement). **Capability lives here.**
  You can hold the features fixed and change the computation (full-rank re-weighting) and thereby
  repurpose what the model does. And even "where the computation lives" is subtle: **functional
  locus ≠ parametric locus.**
- **Pin "re-weighting" — the doc's most load-bearing verb, and probably a misnomer.** It is an
  *umbrella*: "the model changed how it uses its existing feature directions, **within their
  existing span** (W8), **without adding new ones** (W4/W9), via a **full-rank** change (W1)." The
  *form* of that change splits three ways — in W_before's SVD basis, `M = UᵀΔWV` has: **gain**
  (diagonal — rescale existing directions; the volume-knob picture the word "re-weighting" connotes),
  **in-span routing** (off-diagonal — *recombine* existing directions into new combinations), and
  **out-of-span / new directions** (intruder dimensions). This is an established axis — DoRA's
  *magnitude vs direction* (2402.09353), SVFT's *diagonal vs off-diagonal M* (2405.19597),
  neuroscience *gain modulation vs changing selectivity* (Salinas & Sejnowski). **What the LLM
  literature finds is the opposite of what the word implies:** direct SVD measurements of full
  fine-tuning report **singular values nearly frozen while singular vectors rotate** (Jin et al.
  2508.16546; Si et al. 2505.23099) — i.e. **routing-dominant, not gain** — with **out-of-span ≈ 0**
  (no intruder dimensions, Shuttleworth et al. 2410.21228; consistent with our in-span W8). So the
  likely truth is **routing-dominant** — the LM **re-routed** (rewired which existing features combine)
  more than it **re-weighted** (rescaled them), **though not gain-free** (§3.6: both, split by
  sub-mechanism — W4 gain, W5 routing) — which makes the "no new learning" misreading worse, not better:
  re-routing *builds new computations out of old parts*. **W12 measured this on PaliGemma**
  (`w12-gain-routing-prereg`@`0f4d81b`; base→pt LM, 182 decoder matrices, against the matched-random
  null the literature omits; DISCOVERY) and the literature's picture is **confirmed *and* corrected**.
  *Confirmed:* top singular vectors **rotate** (same-index cosine ≈0.3), and routing (off-diagonal M)
  carries **≈50% of the in-span energy** and — causally, §6C — the **text-forgetting** (routing-only
  reconstruction forgets free-standing text R_cap 0.98 vs gain-only 0.30). *Corrected:* with the
  dimension-counting null, **exact-gain is 18× its random baseline** — the single most anomalous weight
  feature, which the raw-rotation literature missed — *yet* only **~0.5% of absolute energy** (gain is
  **enrichment**-dominant, **not energy**-dominant). And the surprise: **out-of-span is at the
  dimension-counting null** (¬H_new — ≈75% of MLP ΔW energy but unenriched, confirming W8 in-span) **yet
  causally necessary for the vision install** (the in-span reconstruction recovers **0/300** RefCOCO vs
  0.33 for full). So "re-weighting" is a **MIXED, gain-enrichment-dominated** change whose *function*
  lives elsewhere — routing carries the forgetting, and the install **requires** an out-of-span term
  (in-span reconstruction is insufficient — 0/300), though **necessity is not privilege**: a random ΔW
  of equal norm also has ~75% out-of-span energy, so whether out-of-span is functionally *special* is
  **untested**: **enrichment ≠ energy ≠ function**, the magnitude≠function lesson on the
  weight-decomposition axis. Read "re-weighting" as *re-use-without-addition (in-span, W8),
  gain-enrichment-dominated, with the function carried by routing (forgetting) plus an
  out-of-span-**necessary** install component — carrier untested (W12)*.

### Substrate
- **First principles.** The pretrained weights you start from, `W_before` — the matrices, not the
  activations.
- **The field's usage.** "The pretrained substrate" — a stable foundation you *build on*; reuse =
  extend the substrate; the base capability is assumed to persist underneath.
- **What we found.** The two towers reuse **asymmetrically** — vision is preserved and merely
  re-addressed (cheap; S_A = 0.93 — A1; the connector a *diffuse re-basis* of pre-existing SigLIP
  structure — W11-B), while the LM is **rewritten** (S_B = 0.16 — A1) and its **original capability
  is overwritten, not extended** (W11-A).
- **The nuance.** A substrate is **not a passive foundation you build on top of** — it is a
  **finite resource that gets re-allocated**, and adapting it for a new task can **destroy its
  original function**. The right metaphor is *remodel* (same material, repurposed, old use lost),
  not *build-on-top*. Reuse is **not free** and is **subsystem-asymmetric**: a perceptual
  substrate can be kept and re-addressed cheaply; a language substrate, fully fine-tuned, is
  consumed. More precisely the asymmetry is **capability-type**, not just subsystem: **narrow-fault**
  (lookup/perceptual, low routing-demand) capabilities borrow cheaply; **wide-fault** (compositional,
  high routing-demand) capabilities are consumed and rewritten (§2-Retrieval-geometry). The
  borrowed-geometry archive's associative-recall win (frozen substrate 8.6× at matched capacity) is the
  **non-perceptual** witness that it is the *capability type*, not "vision vs language", that sets the
  cost.

### Retrieval-geometry → content-addressable retrieval (the narrow-fault corner)
- **First principles.** A *content-addressable (associative-memory) readout*:
  `out = Σⱼ softmax(q·kⱼ)·vⱼ` — a similarity lookup over stored directions. Preserve the directions
  (the geometry) and the lookup is preserved.
- **The term — *not a term of art*.** "Retrieval-geometry" is **our informal shorthand**; for
  external/paper text rename to *content-addressable (associative-memory) retrieval over
  linear-representation geometry*. It decomposes into three attested constructs: **mechanism** =
  associative memory / attention-as-one-step-retrieval (modern Hopfield, Ramsauer et al. 2020,
  arXiv:2008.02217; scaled dot-product attention, Vaswani et al. 2017, arXiv:1706.03762);
  **why-it-borrows** = the Linear Representation Hypothesis (directions → inner-product readout, Park
  et al. 2023, arXiv:2311.03658); **empirical locus** = retrieval heads (sparse, causal copy-paste;
  Wu et al. 2024, arXiv:2404.15574) ⊃ induction heads (Olsson et al. 2022, arXiv:2209.11895).
- **What we found — the fault line has variable width.** Where a capability is a lookup over existing
  directions (low routing-demand), borrowing the representation borrows the capability — a
  **narrow-fault** capability: the vision tower (kept + re-addressed, S_A = 0.93 — A1) and, from the
  borrowed-geometry archive, associative recall (frozen wins 8.6× at matched capacity). Where it needs
  new couplings (compositional / stack state — Dyck-2 depth-2), the function is rewritten —
  **wide-fault**.
- **The nuance — *ours to claim*.** *Fault-line width* (how far *encoded* overshoots *used*) and the
  hypothesis **width ≈ routing demand** are **not in the literature** — no source formalises
  representation-preserved-while-computation-changes as a graded, routing-indexed width. Definitions, so
  the claim is testable: **width**(C) `:= 1 − mean_{P: decodability(P) ≥ τ} causal-use(P)` ∈ [0,1]
  (causal-use(P) = fractional behaviour change when P is ablated); **routing demand**(C) `:= min
  off-diagonal energy fraction of any ΔW achieving score(C) ≥ θ` — an *intrinsic* property of the task
  (narrow = a fit exists that is mostly gain / read-side; wide = every adequate fit needs routing —
  §3.6), distinct from the routing fraction *realised* by one fit. Pre-register as our original,
  falsifiable hypothesis. The narrow-fault wins are *consistent with* (not predicted by) LRH +
  associative-memory theory.

### Install / installation (the verb that smuggles in modularity)
- **First principles.** `W_after = W_before + ΔW`, with ΔW chosen so `score(task) ≥ θ`.
  "Install" names the ΔW; the real questions are *what* it does (add a direction? rescale? re-route?)
  and *where* it lands.
- **The field's — and our own — usage.** "Fine-tuning *installs* a capability / a feature / a
  module." The word is borrowed from software — you install a discrete component and it *appears* —
  and it quietly assumes capability change is **additive and modular**: a new thing is bolted onto
  the substrate. We used it loosely throughout this program; it needs pinning.
- **What we found — "install" runs on two *orthogonal* axes, and the intuitive package (a new
  feature, bolted on in one place) holds on neither:**
  - **install-*what*** (which layer is installed):
    - *feature-install* — a new decoder direction, absent before / present after, surviving the
      direct-activation cross-check: **= 0** (W4/W9); nothing new enters the dictionary.
    - *capability-install* — the model crosses from not-doing to doing (the `<loc>`-emission policy
      flips on, R_cap leaves the floor): **happens, but by *re-weighting* existing directions** —
      only inside the ΔW-change-subspace, only at ~eff-rank; random subspaces fail at every rank
      (GraftLM). **No new feature is created in the act of installing the capability.**
  - **install-*where*** (how the change is distributed): the connector that "installs readability"
    is a **diffuse re-basis across ~200–300 of its 1152 singular directions**, **not** a
    concentrated few-direction install (W11-B).
  The axes are independent — a capability-install can be concentrated *or* diffuse — so packaging
  them as one word mis-cues.
- **The nuance.** "Install" imports a **modularity assumption the mechanism contradicts**: a
  capability can be installed **without installing any feature** (it is a *re-weighting* of existing
  directions, not an added module — W4/W9 + GraftLM), and a capability can be **overwritten without
  removing any feature** (W11-A). So in this domain *"install a capability"* should be read as
  **"re-weight the existing substrate until it computes the new function"** — non-additive,
  subspace-constrained, rank-expensive — **not** "add a new component." Whenever the program says
  *install*, it must say **install-*what*** (feature vs capability) **and install-*where***
  (concentrated vs diffuse).

### Preservation / Emergence (the two words the dissociation breaks most)
- **First principles.** "Preserved" / "emergent" are predicates that need a **level subscript**:
  preserved-at-`h` (geometry/features) can coexist with lost-at-behaviour (capability). Always write
  the subscript.
- **The field's usage.** "The model preserved X" / "a new ability emerged" — stated flatly, as if
  preservation and emergence were single-valued.
- **What we found.** Preservation is **level-relative**: features preserved, geometry preserved,
  distribution recoverable — capability **not** (W11-A). And a **new capability profile emerged
  (grounded reading) with no new features** (W4/W9 + W11-A) — emergence of *capability* without
  emergence of *features*.
- **The nuance.** Always ask *preserved/emergent at which level?* — features, geometry,
  distribution, computation, or capability. They move independently. "No new features" and "a new
  ability appeared" are **both true at once**; capability can emerge or vanish purely through
  **re-weighting**, with the representational inventory unchanged.

### Imported vocabulary — what other fields call the dispositional layer *(added 2026-06-10, from the 2026-06-09 cross-community survey; ✓ = claim-verified in that survey's cite pass; ◻ = classic/unverified — cite-verify gate before any confirmatory use)*

At least twelve communities each hold one face of manifest-vs-latent capability under their own
name. Use their terms exactly (cite, don't re-coin); each row says what the term reduces to and
which of our objects it maps onto.

| term | community | first principles | maps onto (ours) | source |
|---|---|---|---|---|
| **effective data transferred** | transfer scaling | the extra target-data a from-scratch model would need to match the fine-tuned one; power law in model size + FT data | the natural unit for W17/SAV relearning curves | arXiv:2102.01293 ✓ |
| **ossification** | transfer scaling | a pretrained init that performs *worse* than from-scratch in the high-data regime — weights locked into a basin the target cannot cheaply escape | the **negative disposition**: latent capability below the fresh-init reference; candidate mechanism for SAV's H_consumed | arXiv:2102.01293 ✓ |
| **warm-start gap / shrink-and-perturb** | optimization | warm-started training generalizes worse than fresh init at matched train loss; cured by shrinking weights toward init + noise | threat to SAV: "consumed" must be separated from warm-start *pathology* — shrink-and-perturb is the published control | arXiv:1910.08475 ✓ |
| **pre-learned data size (D_l)** | transfer scaling | treat the init as worth `D_l` virtual target samples; explains the pre-power phase of fine-tuning curves | the per-checkpoint scalar SAV fits along the chain | arXiv:2402.02314 ✓ |
| **suppression vs erasure** (hiding/removing; dormant/deleted) | unlearning | does an edit hide knowledge (restorable at tiny budget) or remove it | our deletion-vs-suppression axis (W14-R, W16) — same question, adversarial regime | arXiv:2410.08827 ✓ · arXiv:2505.22310 ✓ |
| **relearnability / relearning attack** | unlearning | "removed" knowledge returns after a few fine-tuning steps — even on retain-only data (no forget examples) | W17's retain-only arm imports this control verbatim | arXiv:2505.22310 ✓ |
| **Anamnesis Index** | unlearning | relearn effort ÷ from-scratch effort to reach a performance threshold | candidate summary measure beside our `savings(c)` / `n_half` | arXiv:2201.05629 ✓ |
| **elicitation / elicitation gap** | frontier evals | every behavioral eval is a lower bound; fine-tuning elicitation closes deliberately-hidden gaps with ~1 demonstration | manifest `C_T(M,0)` as a lower bound on latent | arXiv:2405.19550 ✓ |
| **compute-equivalent gain (CEG)** | frontier evals | a post-training enhancement expressed as the training-compute multiplier yielding equal benefit | candidate exchange rate for collapsing C_T budget *types* into one currency | arXiv:2312.07413 ✓ |
| **excess description length (EDL)** | elicitation theory | the information the fine-tuning data must *supply*: ≈ 0 when eliciting (capability already present), large when teaching | W17's shuffled-label floor; the elicit-vs-teach discriminator | arXiv:2601.04728 ✓ |
| **plasticity / loss of plasticity** | continual learning | the ability-to-learn as a decaying resource; under long training deep nets can become worse learners than a linear net | the third account in the stability ledger (manifest-old, latent-old, future trainability); SAV's consumption axis | Nature 10.1038/s41586-024-07711-7 ✓ |
| **target-fitting capacity** | continual RL | best loss reachable on fresh targets within a fixed optimization budget | `C_T`'s ancestor, for generic targets rather than a named capability | arXiv:2204.09560 ✓ |
| **sharpening vs creation** | RLVR post-training | post-training concentrates probability on what the base already supports vs adds new support | the behavioral twin of re-weighting-vs-new-features (W4/W9) | arXiv:2504.13837 ✓ |
| **metric-induced (mirage)** | emergence | thresholded metrics manufacture discontinuities that vanish under continuous readouts | W16-A's audit and our `metric-induced (graded)` verdict label | arXiv:2304.15004 ✓ |
| **savings** | cognitive science | relearning is measurably cheaper than first learning (Ebbinghaus) | SAV's namesake; `savings(c)` estimand | classic ◻ |
| **availability vs accessibility** | memory psychology | stored-in-memory (available) vs retrievable-right-now (accessible) — Tulving & Pearlstone | the half-century-old ancestor of both encoded-vs-used and manifest-vs-latent | classic (1966) ◻ |

Two cautions that travel with the table. (i) **Ossification + the warm-start gap define the
negative disposition** — relearning from an adapted init can underperform a fresh init for
*optimization* reasons, so SAV's H_consumed has two readings (substrate genuinely spent vs
warm-start pathology); shrink-and-perturb is the published control that separates them and belongs
in the SAV prereg's threat table. (ii) The parameter-budget elicitation-curve work (Donoway et al.)
is deliberately **absent** from this table — still unverified at claim level; it enters nothing
until it clears the gate.

---

## 3. The meta-thesis

ML's working vocabulary treats *distribution, geometry, features, computation, capability* as a
**stack of synonyms for "what the model knows."** Our program shows it is two blocks split by a
**representation / function fault line**: the upper three are **representational summaries** that
fine-tuning *preserved together*; the lower two are the **function** it *rewrote together* — for the
**wide-fault** LM subsystem measured here; for narrow-fault capabilities (perceptual lookup,
associative recall) the seam nearly closes (§2-Retrieval-geometry). They do
not all float free of one another — capability is the **behavioral readout of the computation**,
not a fifth independent thing.

> **The representational summaries were preserved while the computation under them was rewritten —
> so the geometry held while the capability was overwritten.**

The systematic error the field makes is **measuring an upper (representational) layer and inferring
a lower (functional) one** — reading a feature, a CKA score, or a closed KL gap as evidence about
*capability*. Each of those inferences failed here, on a flagship public model, under
pre-registered adversarial test. The verb that performs the conflation is **"install"** (§2): it
presumes capability arrives as an added module, when it arrives by *re-weighting existing
directions*.

**Why this is not merely an instrument limitation — the sharpened claim.** A skeptic can object
that "features preserved" is only true of the slice of the representation the SAE can see (2–22%
goes unmodeled), and the lost capability might live in the unseen residual — which would collapse
the dissociation into "we measured the wrong part." But the capability difference is pinned
**instrument-free**: the W11-A swap-back diagnostic localizes it to the **decoder weights** (no SAE
involved), and W1 shows that weight change is **full-rank across every layer**. A sparse / low-rank
instrument **cannot, by construction, represent a full-rank rewrite.** So the honest claim is
sharper than "representation ≠ function": **the coarse / sparse / low-rank representational
summaries the field relies on are structurally blind to the full-rank computational rewrite where
the capability lives.** The blindness is not a footnote — it is the finding.

**W13 — the parameter-space adversarial test (2026-06-02, DISCOVERY, n=1 tower; verdict SCOPED by a
§9-7 adversarial critic — see the retraction below).** The claim above is, on its face, a limitation
of *representational* instruments. W13 (`2026-06-01_w13_apd_spd_prereg.md`) set out to test its
strongest *parameter-space* form — *does ΔW admit a small sparse parameter basis?* — against
sparse-dictionary coding. Thresholds frozen by recipe before the runs, values recomputed from
`results/w13_real_dw`: eff-rank 1440.3, N_sparse = 64, N_dense = 720, τ\* = 0.9; the capability gate is
behavioral (RefCOCO `<loc>`-flip, CEILING acc 0.32), never Frobenius. **Measurement**
(`results/w13_sparse_full` + `results/w13_lowrank_full`, g6e, n = 300): an energy-ranked
sparse-dictionary truncation of ΔW installs **zero RefCOCO capability at every atom budget up to
k = 1280/matrix** (R_cap = 0.000 across k ∈ {32…1280}); the optimal low-rank arm fires only at
rank-1024 (R_cap = 0.938; 0.000 through rank-512 — the KL≠capability cliff, reproduced at scale). §6C
necessity (stands): top-1024 ΔW directions install RefCOCO 0.297 while 8 random 1024-dim subspaces of
ΔW's range install 0.000 ± 0.000 (gap +0.297, `results/w13_necessity_v2`).

**What this does and does NOT establish (§9-7 critic, before belief).** An earlier draft of this entry
claimed the meta-thesis "survives the strongest available adversary." **That is retracted as
overclaimed.** The adversary actually deployed was *weaker* than the pre-registered one, for three
reasons: **(i)** the shipped dictionary (K_max = 1280 atoms in the min-dimension space) is
**undercomplete on 5 of 7 matrix types** — Q/O (dim 2048) and all MLP (dim 2304), i.e. exactly the
load-bearing matrices — so the overcomplete reuse that defines this arm as *stronger than SVD* was
never realized where the capability lives; **(ii)** the ladder selects the **top-k most-used
(highest-energy) atoms**, the same family as SVD truncation, which cannot by construction prefer the
low-energy tail where capability provably sits — so "sparse strictly worse than SVD" is partly built
in, not discovered; **(iii)** the prereg's **behavioral positive-control-#2 — a HALT gate** (plant a
behaviorally-causal sparse-but-full-rank edit, graft it through the *same* top-k path, require
behavioral recovery) — **was not run**, so on the behavioral axis the null is not yet distinguishable
from instrument impotence (the Tier-1/2 97%-recovery control validated a *different* instrument: fp64,
Frobenius/atom-recovery-scored, genuinely overcomplete on a toy — not the verdict instrument).

**Scoped verdict — INCONCLUSIVE (the sparse adversary is behaviorally impotent on this ΔW).** The
critic's flaw (i) was then fixed and re-run (`results/w13_sparse_oc`): a genuinely overcomplete
dictionary (K = 2·dim on every matrix — MLP 4608, Q/O 2303, K/V 2048), with an in-experiment validity
gate (the full-dictionary reconstruction must install capability, else the null is uninterpretable).
The gate **fired**: even at k = 4608 (the *full* overcomplete dict) the sparse-dictionary
reconstruction installs **RefCOCO R_cap = 0.000** — zero capability at every k. So the L1-learned
sparse-dictionary instrument **cannot behaviorally reconstruct ΔW at all** (its energy bias misses the
low-energy tail that carries the `<loc>` capability), and therefore **cannot adjudicate** whether a
small sparse parameter basis exists. The result is **method impotence, not the absence of a basis** —
the prereg's HALT condition (§5/§9-step-4). **H_invisible is NOT upheld against parameter-decomposition;
the parameter-space test is inconclusive.** What DOES stand, instrument-independently: capability needs
a ~eff-rank edit in the *specific* top-ΔW directions (low-rank N_behav ≈ 1024; §6C necessity gap +0.297,
random-1024 = 0), and no *energy-driven* method — neither rank-r SVD below ~1024 nor L1
sparse-dictionary coding at any size — installs it; the behaviorally-causal structure resists every
energy-ranked low-dimensional summary tried here. The §3 meta-thesis's *representational* form stands on
W1+W8+W11+W12; its *parameter-space* sharpening remains open — a faithful test needs a sparse method
that is not energy-biased (e.g. SPD's behavioral causal-importance objective, or a behaviorally-gated
dictionary), plus the still-owed planted-behavioral positive-control-#2. Other scope: single n = 300
DISCOVERY readout (no sealed confirmation half); fp32 fits; n = 1 tower.

The constructive version: **capability is realized by the computation — the full-rank
weighting/routing over a feature set — not by the features or the geometry, which are its
preserved-but-blind summaries.** If you want to know what a fine-tuned model *can do*, make it *do
the thing*; no representational proxy is safe.

## 3.5 What the framework predicts (falsifiable)

A taxonomy that predicts nothing is relabeling. The fault-line + instrument-blindness picture makes
testable claims; each names what would falsify it.

1. **Feature-match ⇏ capability-match.** Two checkpoints with matched sparse-feature dictionaries
   (high overlap, emergent fraction ≈ 0) can differ arbitrarily in downstream capability. *Falsified
   if* feature-overlap reliably bounds the capability gap.
2. **Capability transfer needs a full-rank, subspace-specific edit.** A fine-tuning-acquired
   capability cannot be grafted into the base by a low-rank (≪ eff-rank) or random-subspace edit; it
   requires a ~eff-rank edit inside the ΔW change-subspace. *(GraftLM confirms this for RefCOCO; the
   prediction is that it generalizes across tasks/models.)* *Falsified by* a cheap low-rank graft
   reaching ceiling.
3. **Representation-similarity upper-bounds nothing about capability.** Across a base→fine-tune
   family, CKA / feature-overlap will not monotonically predict retained base-capability. *Falsified
   if* similarity reliably tracks retained capability.
4. **The blindness is resolution-dependent.** As a representational instrument is refined toward full
   rank (denser SAE, higher-rank geometry), the "preservation" signal should weaken — the rewrite
   becomes visible. *Falsified if* a full-rank-faithful representational instrument still reports the
   representation as preserved.

## 3.6 The optimization underpinning — why gradient descent produces this shape

The dissociations above are not coincidences of one model; most of the *shape* of the rewrite falls
out of how gradient descent updates a weight matrix. This section derives the empirical findings from
first principles (marking what is rigorous vs. intuition), and gives the math that turns "re-weighting"
into a measurable quantity.

**The one fact everything follows from: each update is an outer product.** For any matrix computing
`y = W x`, the gradient is `∂L/∂W = δ xᵀ`, where `δ = ∂L/∂y` is the back-propagated error at the
output and `x` is the input activation. So every step adds a **rank-1 outer product** `−η·δ xᵀ`, and
the whole fine-tuning delta is their accumulation:
`ΔW = −η · Σ_steps Σ_batch δ xᵀ`. Everything about the rewrite's shape is read off this. *(Rigorous.)*

- **Why it re-uses existing directions (in-span; no new features).** The update is **built from `x`** —
  and `x` is the activation the *pretrained* model already produces. GD can only construct its update
  out of directions the network currently exposes; it cannot reference a direction the activations
  don't contain. So the read side of every update is a re-combination of existing features. This is the
  optimization cause of W8's *in-span* and W4/W9's *no-new-features* — and it matches the literature's
  *no-intruder-dimensions* finding for full FT. *(Rigorous on the read side. The write side is **not**
  fully in-span: W12 finds the vision install is causally carried by **out-of-span** weight energy
  (in-span-only reconstruction recovers 0/300 RefCOCO) — `δ` can point into output directions the base
  did not previously drive. Forgetting, by contrast, is in-span/routing. So "in-span" is a read-side
  guarantee, not a write-side one.)*
- **Why it is full-rank and depth-uniform (demystifying W1).** A sum of **many diverse rank-1 terms is
  generically full-rank.** Thousands of steps × diverse data × a different `(δ, x)` each step ⇒ a pile of
  outer products spanning almost everything. **Full-rank is just what accumulated GD on diverse data
  gives — not evidence of high information content** (hence it coexists with GraftLM's heavy tail: high
  rank, concentrated content). Backprop reaches every layer, so every layer accumulates its own pile. *(Rigorous.)*
- **Gain vs. routing, in GD terms.** Whether an outer product `δ xᵀ` *rescales* an existing mapping
  (**gain**) or forges a *new* input→output coupling (**routing**) depends on the **angle between the
  needed error `δ` and the output `x` already drives**: aligned ⇒ gain; pointing somewhere new ⇒ routing.
  This predicts our case is **both, split by sub-mechanism** — suppress-on-text (W4) is gain; the
  image→answer ingestion circuit (W5), where image tokens must drive outputs text never produced, is
  routing — and it is consistent with the literature's *routing-dominant* reading of full FT. *(Conjecture,
  testable by §3.6's measurement.)*
- **Why the SAE still says "no new features" even under routing — the weight/activation boundary.**
  Routing rotates **weight** singular vectors *within the existing span* (rewires which feature feeds
  which output) — it changes the **edges**, not the **nodes**. The SAE catalogs **activation** directions
  (nodes), which can stay put while the weight wiring among them is re-routed. So *weight-space in-span
  routing* and *no new activation features* are **consistent, not contradictory** — and this is precisely
  **why the SAE is blind to the rewrite**: it inspects nodes; routing changes edges. *(Rigorous distinction;
  the node-preservation is the W8/W4 measurement.)*
- **Why the capability lives in GD's own subspace (explains GraftLM).** GD writes the change into exactly
  the subspace spanned by its own gradients' `(δ, x)`. The task's required couplings *are* those
  accumulated outer products, so they live in the ΔW-subspace and nowhere else — a *random* subspace has
  no reason to contain that structure, so it cannot host the capability. GraftLM's subspace-necessity is
  "GD wrote the answer in the basis it traced." *(Explains a confirmed result.)*
- **The regime.** This is **lazy in the feature basis** (directions reused — no new SAE features, in-span)
  but **rich in the coupling** (full-rank routing) — a specific point in the Chizat–Bach / feature-learning
  landscape: the *nodes* are frozen-ish, the *wiring among them* is rewritten.

**The math that makes "re-weighting" measurable.** Put `ΔW` in `W_before`'s SVD basis (`W_before = U Σ Vᵀ`):
`M = Uᵀ ΔW V`. With the **full** orthonormal `U, V`, the Frobenius norm is preserved *exactly*
(`‖M‖² = ‖ΔW‖²`), so in this basis the energy splits **two ways** — there is **no out-of-span term, by
construction**:

```
  gain (rescale existing pairings)     =  ‖diag(M)‖² / ‖ΔW‖²        (diagonal)
  in-span routing (recombine pairings) =  ‖offdiag(M)‖² / ‖ΔW‖²     (off-diagonal)
                                          ── these two sum to 1 ──
```

Two corollaries, kept distinct because conflating them is the easy mistake:
- **"No intruder dimensions" is *not* read off this `M`.** In the full basis every direction of `ΔW` is
  trivially in-span, so an out-of-span term is **identically zero** — it cannot be an empirical "≈ 0".
  The Shuttleworth *no-intruder* finding (2410.21228) is the **separate** claim that `W_after`'s top
  singular directions are not new relative to `W_before`'s — a comparison of the two SVDs, not a property
  of `M`.
- **An out-of-span term is measurable only under truncation.** Take the top-`r` (effective-rank) basis
  `U_r, V_r`; then `‖M_r‖² ≤ ‖ΔW‖²` and `out-of-span = (‖ΔW‖² − ‖M_r‖²)/‖ΔW‖² ≥ 0` is the energy `ΔW`
  places outside `W_before`'s dominant subspace. For a square full-rank matrix at `r = full` this is again
  0; the term only has content for rank-deficient / rectangular projections (the W12 prereg handles the
  per-matrix-shape case).

This is the diagonal/off-diagonal split (SVFT's `ΔW = U M Vᵀ`) applied to the *observed* delta. It is
instrument-free (no SAE), runs on cached weights, and replaced "re-weighting, form-unspecified" with a
number. **W12 ran it** (`w12-gain-routing-prereg`@`0f4d81b`; base→pt LM, 182 decoder matrices; DISCOVERY):
the off-diagonal (routing) term *does* dominate the in-span energy (≈50%) and causally carries the
text-forgetting — but the **dimension-counting null** the prior literature omits reveals **gain is 18×
enriched** (the most anomalous component, yet ~0.5% of energy, and *non-functional*), and the
**out-of-span** term — at the null in magnitude — is **necessary for the vision install** (in-span
reconstruction recovers 0/300; but *necessity is not privilege* — a random ΔW of equal norm also has
~75% out-of-span energy, so whether out-of-span is functionally *special* is **untested**). The
energy prediction held; the *function did not follow the energy* (**enrichment ≠ energy ≠ function** —
§2-Computation). Caveat: DISCOVERY (no confirmatory weight), n = 1, and the causal split rides on a full
reconstruction that itself recovers only 0.33 RefCOCO.

## 4. Honest scope and caveats

- **n = 1, and that is the right n for this claim.** One model system (PaliGemma 2; 3B primary, 10B
  replicated on the anchor). That is **sufficient by construction**: the field relies on an implicit
  rule — *preserved/matched representations ⇒ preserved function* — and **one clean counterexample
  makes that rule unsafe**, the way a single black swan refutes "all swans are white." We claim
  exactly that existence, plus a **labeled conjecture** for why it should recur (full-rank
  fine-tuning + sparse instruments → the blindness is architecture-general — so *where to look*, not
  a claim we have looked). We do **not** claim the dissociation is common or present in any
  particular other model; that needs more systems.
- **Scope of W11-A — and an honest asymmetry.** Free-standing text knowledge-probe (MMLU) + fluency
  were lost; **grounded language was retained** — a *re-specialization*, not total collapse. Caveat
  we carry rather than hide: the *loss* was measured directly (MMLU/perplexity, decoder-isolated),
  while the *retention* is inferred from the grounded-task anchor (A1), a different axis — so
  "traded X for Y" is firmly established on the X (loss) side and anchor-supported on the Y
  (retention) side, **not co-measured on one capability axis.**
- **Instrument-relativity is the thesis, not a caveat.** "No new features" is basis-relative (FVU
  2–22%) and "preserved geometry" is metric/gallery-relative — but, per §3, that *is* the claim: the
  coarse instruments are structurally blind to the full-rank rewrite. The **instrument-free spine**
  (weights → computation → capability, via W1 + the W11-A decoder swap-back) carries the load;
  features/geometry preservation corroborates it and shows *which* lenses go blind.
- **Not a claim that representation is useless.** Representation-level measurement is *generative*
  (it found the mechanism); it is just **not a substitute for behavioral capability measurement.**
- **Not "just catastrophic forgetting."** That the original task degrades under fine-tuning is old
  news; the W11-A *forgetting* alone would be a footnote. What is new is **the dissociation under
  green lights**: catastrophic forgetting is normally read as "the model changed," but here the
  field's standard *representational* instruments report the decoder as **preserved** (no new
  features, geometry intact) at the very moment its capability is gone — and we give the
  **mechanism** for the gap (a full-rank re-weighting the sparse instruments are blind to). The
  contribution is the methodological warning aimed at the representation-similarity era — *your
  preservation metrics read green while the function is gone* — not the observation that forgetting
  exists. (Likewise it is not a restatement of intrinsic-dimension / lottery-ticket work: those are
  about *trainability* at low rank; this is about where an *already-trained* capability lives and
  why low-rank/coarse views miss it.)
- **Apply the lesson to "capability" itself.** We operationalize capability by specific behavioral
  tests (MMLU, RefCOCO acc@0.5) — themselves proxies for a broader construct. So the disciplined
  claim is *"behaviorally-measured task capability dissociates from representational measures,"* not
  a metaphysical claim about capability-in-itself. The doc's own rule applies to its own headline
  noun.

## 5. Implications

- **For interpretability methodology.** Pair every representational claim with a **behavioral /
  causal** capability test; never let a feature count, an alignment score, or a KL recovery stand
  in for capability. The program's reliable instruments were behavioral, weight-space, and
  feature-emergence; the geometry instruments were the unreliable ones.
- **For model reuse.** Reusing a pretrained LM by full fine-tuning **overwrites its original
  capability** — the mechanistic case for parameter-isolated adapters / knowledge-insulation when
  the original ability must survive. The perceptual substrate, by contrast, is cheap to keep and
  re-address. Reuse economics are **subsystem-asymmetric**, and the language side is **destructive
  unless insulated.**

---

## 6. One-line version

*Distribution, geometry, and features are representational summaries; computation and capability are
the function. Fine-tuning preserved the three summaries and rewrote the function in the same model —
and because the rewrite is full-rank, the sparse/low-rank instruments that read those summaries are
structurally blind to it. Capability is realized by the computation, not the features or geometry;
no representational proxy is safe for it.*

## 7. Provenance (concept ← evidence)

| Concept | Nuance | Grounding experiment(s) |
|---|---|---|
| Features | preserved/re-weighted ≠ capability; basis-relative | W4 (emergent=0), W9 (Diff-SAE sealed-half), W8 |
| Capability | distribution ≠ capability; re-allocated not added | GraftLM capability readout (58% KL / 0% RefCOCO), W11-A |
| Geometry | descriptive, not function; not nec./suff. for capability | W3 (Platonic null), W8 (preserved), W10 (unreliable) |
| Computation | the weighting/routing where capability lives; functional ≠ parametric locus; "re-weighting" form measured (gain-enrichment-dominated; function in routing (forgetting) + an out-of-span-necessary install component, carrier untested) | W5 (depth-ordered circuit), W1 (uniform full-rank), W11-A, W12 (gain/routing split: gain 18× enriched, enrichment≠energy≠function) |
| Substrate | finite resource re-allocated, not a foundation built-on; asymmetric reuse | A1 (0.93 vs 0.16), W11-A (overwrite), W11-B (diffuse re-basis) |
| Install/installation | three layers (feature/capability/locus) that dissociate; capability "installed" by re-weighting, not added as a module | W4/W9 (feature-install=0), GraftLM (capability-install by re-weighting, ΔW-subspace, ~eff-rank), W11-B (locus diffuse, not concentrated) |
| Preservation/Emergence | level-relative; capability change without feature change | W4/W9 + W8 + W11-A together |
| Representation | vehicle-level linear directions; preserved upper block | W4/W9 + W8 (preserved); LRH arXiv:2311.03658 / superposition 2209.10652 |
| Encoded vs used | encoded ⇏ used; cross the seam causally | W8 + W11-A, GraftLM (58% KL / 0% RefCOCO); Belinkov 2102.12452 / Elazar 2006.00995 / Geiger 2303.02536 |
| Retrieval-geometry → content-addressable retrieval | narrow-fault: lookup borrows; width ≈ routing (OURS) | A1 vision 0.93, BG assoc-recall 8.6×, W5 routing; Hopfield 2008.02217 / retrieval-heads 2404.15574 |
| Calibration / dispersion | distribution splits: content deleted, shape preserved + floor-matched; margin statistics dispersion-confounded (rank-AUC is the invariant readout) | W16 (`results/w16/metrics.json::post_critic_descriptive`: spread 5.5×, Brier 0.774 ≈ uniform, AUC ns; PR #69) |
| Manifest vs latent capability | capability is budget-relative; deleted at prompt + zero-gradient + low-rank budgets; data budget pending | W14-R (prompt = 0), W16 (zero-gradient = 0), GraftLM/E-Q1 + W14 arm-3 (rank cliff); W17 / SAV-π (data — PENDING) |
| Capability indices (task @ interface) | "capability" carries task `T` + budget + **interface `R`**; bare use ambiguous; π's text readout is counterfactual, robot success never measured | W11-A/W16/W17/SAV (`MMLU@base-text-shell`), A1/GraftLM (`@VLM-forward`), VLAT open item (`@π0-own-embed`); `LIBERO@native-policy` not measured (firewall) |

*Numbers cited here are pointers; the canonical values + CIs live in each workstream's result doc.
This note asserts no number it cannot trace.*
