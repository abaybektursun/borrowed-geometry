# MISSION — Borrowed Geometry

*North-star for this project. `paper/DRAFT.md` is the evidence of record; `EXPERIMENT_PLAN.md` is the experimental science; this file is why we run any of it.*

---

## The one question

Does a frontier multimodal model that has **never seen robotics or spatial data** contain reusable computational structure — features, geometry, uninterpretable computation — that **persists through adaptation** and gives a **measurable advantage on embodied control** (OGBench)? And if so: ***what* is being reused, and *where does it hide*?**

**Freezing is our cleanest probe — not the claim.** Freezing the substrate pins the pretrained contribution at 100%: any transfer must be pretrained structure and nothing else, which is what makes the controls below unambiguous. But the thesis is stronger and *not* contingent on frozen weights. **Even under full fine-tuning, hidden geometry and uninterpretable computation from pretraining are preserved** — the manifold-preservation literature shows this repeatedly. We simply do not know **what** that preserved structure is or **where** it hides. Frozen experiments prove it exists and is load-bearing; adaptation experiments ask what survives when the weights move. Both serve the same mission.

## The gap we attack: VLA transfer works, but it is alchemy

The production paradigm of frontier robotics is already borrowed geometry. PaliGemma 2 bolts a vision encoder onto a pretrained LLM through thin alignment layers. Physical Intelligence's π-series builds state-of-the-art robot policies on **frozen Gemma-family substrates** with a thin (~10%) trainable action expert. Upgrading only the substrate (PaliGemma 3B → Gemma 3 4B) roughly **halves failure rate** at fixed action-expert architecture — direct production evidence that *substrate quality drives downstream capability*.

But the field has **no controlled-isolation evidence** (does the substrate matter, or is the architecture enough?) and **no mechanistic account** (what specifically does pretraining contribute?). It is a working recipe, not understanding. We try to dig one layer deeper.

## The bet: a robotics-naive substrate is the clean experiment

We study **Gemma 4 31B** — a multimodal Pareto-frontier model pretrained on text and natural images only. Robotic state-action sequences, joint kinematics, manipulation rewards, 2D bit-grids, and continuous-control feedback appear **nowhere** in its pretraining.

This is the methodological core, not a caveat. If a model that never saw robotics still helps control, then whatever helps **cannot be** "it already learned robotics." It must be more general structure — geometry, computation, representational priors. **The robotics-naivety is a negative control built into the substrate choice.**

## What "useful" means, operationally

Mechanism-agnostic. Anything extractable from the pretrained weights (frozen *or* fine-tuned) — a layer slice, an attention head, a manifold direction — counts as useful **iff** it yields a measurable advantage on a task the substrate never saw, **judged against matched controls**. Primary testbed: OGBench (offline goal-conditioned RL). Supervised proxies (copy, associative recall, CA, addition) are instruments — they support clean per-bit-error metrics for mechanism work.

## Vocabulary (the operational framework)

- **Substrate** — the pretrained slice we reuse (canonical probe: Gemma 4 31B L24–L29, ~2.93B params). Frozen in our cleanest experiments; but the structure of interest is also what *persists when the substrate is updated*.
- **Trainable interface** — the small (113K–6M param) encoder + statistics-matcher + decoder that maps a non-pretraining modality into the substrate's input space and reads task signal out.
- **Borrowed geometry** — the substrate's representational structure repurposed across a modality boundary it never saw. Freezing demonstrates it most cleanly, but the structure survives adaptation — borrowed geometry is *not* contingent on frozen weights.
- **Computational exaptation** — a unit shaped by one pretraining pressure (e.g. text token-copying) recruited for analogous computation in another domain, whether its weights are frozen or fine-tuned.

## Why expect it to work at all (theory)

Convergent priors, not coincidence. Deep nets approximate natural-world functions cheaply because physics is low-order, symmetric, and hierarchical (Lin–Tegmark–Rolnick). The **Platonic Representation Hypothesis** (Huh–Isola, 2405.07987) holds that representations across architectures and modalities converge toward a shared statistical model of reality. If so, a frontier model's geometry encodes structure useful *wherever that structure applies* — including control — and frozen-substrate + thin-readout is a pretrained generalization of **reservoir computing**.

## What we have established (existence proofs — see `paper/DRAFT.md`)

These are frozen-substrate experiments *by design* — freezing isolates the pretrained contribution so cleanly that the controls are unambiguous. They prove the structure **exists** and is load-bearing; they do not bind it to frozen use.

- **It transfers.** Frozen Gemma + IQL beats published GCIQL on scene-play-task1 by **+4.33pt** (n=3, all three seeds >96%) — a published-SOTA win on manipulation data the substrate never saw. *This is the "frozen layers work on the simple single-arm single-cue task" result.* (§3.1)
- **The pretraining is load-bearing, not the architecture.** On cube-double-task1 the pretrained slice reaches **~60%** where a random-init Gemma slice of identical shape collapses to **0.89%** (n=3) — **+59pt of substrate isolation**, the cleanest such measurement we have. A random-init transformer never escapes chance on CA Rule 90. (§3.2)
- **It is mechanistically localizable.** Head **L26.28** is independently the #4/192 English token-copier *and* the #2 most-critical head for binary-copy ablation — the same weight atom doing the same computation in two unrelated domains. (§4)

## What would falsify the mission

"Useful structure extracted from a frontier model" is supported **only** if the pretrained substrate beats **matched controls**: random-init same-architecture slice, random frozen transformer with correct attention scaling, matched-capacity from-scratch trained model. If it does not, the benefit is generic high-dimensional random features (lottery-ticket / reservoir), **not** anything extracted from Gemma specifically.

**Every headline claim carries its control. A result without its control is not a result.**

## The frontier — where we go now

We have shown the structure **transfers** under the cleanest probe (frozen). The deep half of the mission is the other regime: **when we fine-tune, what pretrained geometry survives, and where does it hide?** Adapting to extract *more* without destroying what made the substrate useful is exactly the manifold-preservation problem — which is why that survey matters. Map of the territory (verified May 2026):

- Preservation methods split by output type. Representation-space losses (Gram / CKA / Gromov-Wasserstein, e.g. **MPS-Tuning**, 2508.12877) work for **VLM classification**. They **collide** with control gradients in **flow-matching VLAs**, where the field instead uses gradient-space projection (**AEGIS**, 2604.16067) or spectral parameter isolation (**VLA-GSE**, 2605.06175).
- **Our regime is a third, unmapped one: offline-RL control on a borrowed LLM substrate.** Whether the cross-modal gradient collision even occurs under IQL (vs flow-matching MSE) is **untested** — and is the sharpest open question we are positioned to own.

Open fronts: (1) adapt-without-forgetting in the offline-RL regime; (2) VLA-GSE-style spectral keep-vs-adapt as a principled upgrade over freeze+LoRA; (3) cross-modality head ablation — does the L24 "broader-manifold" facet localize the way the named heads do?; (4) cross-model replication once a second small-scale Pareto-frontier model exists.

## Scope — what this is NOT

Not an attempt to beat robotics SOTA. Not a product VLA. Not a claim that "frozen VLAs are viable." The deliverable is **understanding**: identifying the reusable substrate and its mechanism, so that the alchemy of pretrained-substrate reuse becomes something one can reason about and predict.

## Honest limits

Single-model (Gemma 4 31B is the only small-scale Pareto-frontier model as of 2026). Cross-modality results are single-task within each benchmark. Mechanism evidence is on supervised proxies. These bound the claims — they do not blunt the question.
