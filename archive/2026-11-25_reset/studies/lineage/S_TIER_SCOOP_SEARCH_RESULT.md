# S-tier scoop search — RESULT

**Run:** 2026-08-22, five parallel lane agents against `S_TIER_SCOOP_SEARCH_BRIEF.md`.
**Per-lane detail:** `scoop_lane_0.md` · `scoop_lane_1.md` · `scoop_lane_2.md` · `scoop_lane_3.md` · `scoop_lane_4.md` (1,656 lines total).

**Integrity:** **206 / 206 unique arXiv IDs resolve with matching titles** (batch-verified at the
arXiv API by the lead after the agents finished, independently of their own checks). Every claim
quoted in this summary was re-verified by the lead at the paper's full text — not taken from an
agent's paraphrase. No agent asserted an arXiv ID for an OpenReview-only paper.

## Verdicts

| Lane | Claim | Verdict |
|---|---|---|
| **0** | Mechanism: avoided subspace + Adam attribution + optimizer-swap | **NARROWED** — 2 of 3 pairwise combinations already published |
| **1** | Pre-flight forgetting forecast: before-the-run + held-out chain + baseline | **NARROWED** — (a)+(c)+held-out exists; only *chain* and *per-capability magnitude* survive |
| **2** | Optimizer-mismatch damage localized to a subspace, or fixed by projection | **NARROWED** — neither disjunct done; 4 qualifiers now load-bearing |
| **3** | RL vs SFT deltas in the sink basis, optimizer attribution, energy-matched null | **NARROWED** — element (a) **dead**; (b) and (c) survive tightly |
| **4** | Tamper-resistance via optimizer-avoided placement | **NARROWED** — one paper does preconditioner-aware *placement* |

**No lane returned SCOOP. No lane returned SURVIVES.** Every direction is viable; none is as open
as written.

---

## Cross-lane findings — things more than one lane found independently

### 1. The name "gradient sink" is taken (Lanes 0, 3, 4 — independently)

**arXiv:2603.17771, *Attention Sinks Induce Gradient Sinks: Massive Activations as Gradient
Regulators in Transformers*.** Coins the term in print for backward-pass gradient concentration at
attention-sink tokens — 25 uses — in the adjacent massive-activations literature. Lane 4 confirms it
is the **only** arXiv hit for the literal phrase. This is precisely the "sink usually means the
*attention* sink" hazard the brief named, and our house term collides head-on. **Rename before
submission.**

### 2. The closest prior to the whole program was already an anchor, and its content had not been read (Lanes 0, 3)

**arXiv:2605.16600, *Where Pretraining writes and Alignment reads: the asymmetry of Transformer
weight space*.** Measures weight deltas against the **input-activation covariance eigenbasis**,
energy-normalizes, and reports our observation. Verified verbatim (§5 / App. H.1.1):

> *"ĉ_topk ranges from 0.053 to 0.156, indicating anti-alignment with the highest-variance
> activation directions."*

**Element (a) is prior art on our exact object with our exact normalization.**

**But the cause is entirely unclaimed.** Lead's full-text grep: **`optimizer` = 0, `adam` = 0,
`sgd` = 0, `second moment` = 0.** It explains the pattern by *anisotropic gradient accumulation* —
a live rival hypothesis we must now beat, not ignore.

The same paper contains the brief's Rule-4 hazard in a single sentence — RSF *above* an isotropic
null while *anti-aligned* relative to eigenvalue mass. Same data, opposite-sounding claims.
**Every writeup must name the null on both sides, every time.**

### 3. The Adam mechanism sentence is already in print (Lane 0)

**arXiv:2211.09359** states it word-for-word (verified):

> *"AdamW normalizes the gradient update of each parameter using an estimate of their second
> moments. Thus, parameters with consistently high gradients will change less when using AdamW than
> with SGD."*

…and runs the AdamW↔SGD swap. Two scope limits save us, both verified: it is **"How to Fine-Tune
Vision Models with SGD"** — vision, not LLMs — and **`subspace` = 0 occurrences**; its object is a
*layer*, not a directional subspace. **arXiv:2608.05136** ("The Loss Does Not See the Basis, but
Adam Does") independently runs a genuine preconditioner edit isolating anisotropy as cause, on a
different object.

### 4. What is actually left

> **(a) is published without the cause. (b) is published without the subspace. Nobody joins them.**
> Our defensible novelty is **the Adam attribution FOR the avoided directional subspace,
> demonstrated by optimizer swap** — plus the reader-gain half. Cite 2605.16600 as the prior
> *observation*; position the contribution as *the cause*.

---

## THREATS TO OUR PREMISES — act on these before spending compute

These matter more than the verdicts. Each is verified at full text by the lead.

### T1 — A published inversion of the reader-gain result (Lane 2)

**arXiv:2605.07302, *Pretraining Induces a Reusable Spectral Basis for Downstream Task
Adaptation*** asks our question in our own words — *"why do certain directions remain unexplored
during finetuning?"* — and answers the deletion-cost question **backwards** (App. I):

> *"masking leading singular vectors causes immediate performance degradation, whereas masking from
> the bottom can remove up to 90% of trailing singular vectors with negligible impact."*

We claim deleting high-energy directions costs *less* than an energy-matched random control.
**Two things protect us and both were verified:** its object is **weight** singular vectors, not
activation energy (`activation` = **0** in full text), and it uses **no matched null**
(`energy-matched` = 0, `matched null` = 0). But the shape is a direct prior for our first bullet and
an inversion of our fourth. **Settle this before building on reader gain.**

### T2 — If Adam concentrates ΔW into the same directions, the sink inverts (Lane 2)

Multiple independent sources (Moonlight arXiv:2502.16982, Evil Spectra, Muon^p) report Adam
**concentrates** ΔW into few directions. This is compatible with the sink **only if**
"directions ΔW concentrates in" ≠ "high-activation-energy directions." **If they coincide, the sink
inverts.** This is a cheap check on cached weights — run it first, it costs nothing.

### T3 — The mechanism may be weakest exactly where Lane 3 plans to test it (Lane 3)

**arXiv:2602.07729** Fig. 2, verified verbatim:

> *"SFT exhibits approximately 22× higher standard deviation in √v compared to RLVR
> (σ_SFT = 5.11×10⁻⁶ vs σ_RL = 2.29×10⁻⁷) … the second-moment, central to AdamW's adaptive learning
> rates may be far less load-bearing"* in RLVR.

If directionally right, the Adam sink is **weaker in RL**. Lane 3's design must account for this.

### T4 — The obvious pre-flight statistic is already a published negative (Lane 1)

**arXiv:2602.20433** (108 controlled OLMo-style models), verified verbatim §3.3:
*"Catastrophic forgetting is largely independent of effective rank."*
**Correctly scoped:** the negative covers *effective rank, isotropy, unembedding and final-layer
geometry*. It does **not** test input-activation-covariance geometry or an optimizer-avoided
subspace. It kills the obvious statistic, not our object — but it means the obvious framing is
already refuted in print.

### T5 — Second-moment mechanism reported with the opposite emphasis (Lane 2)

**arXiv:2602.11185 (Spectra)** has Adam's normalization *"contracting **tail** update magnitudes"*
rather than suppressing the high-energy spike. A tension, not a refutation — three distinct objects
are in play (input-activation covariance, gradient spectrum, SVD of the elementwise V). Say which.

### T6 — Two sign tensions reviewers will raise (Lane 0)

**arXiv:2102.07686** (*Does the Adam Optimizer Exacerbate Catastrophic Forgetting?*) finds Adam
forgets **more** than SGD. **arXiv:2207.14484** finds Adam's preconditioner lets it **enter**
high-curvature regions SGD cannot. Different quantities from ours, but pre-empt both.

---

## Closest paper per lane

| Lane | Closest | Why it is closest |
|---|---|---|
| 0 | **arXiv:2605.16600** | Element (a) on our exact object with our exact normalization; `optimizer`=0 |
| 1 | **arXiv:2607.23711** (*The Intruder Threshold*) | Per-layer critical update strength from the measured spectrum of W alone, **no fitted parameters**, pre-specified, 9,840 layer scans, mean AUC 0.89, "holds unchanged on six third-party adapters" |
| 2 | **arXiv:2605.06654** | Eq. 2 defines `𝓛_forget(ΔW) ≜ ½𝔼[‖ΔWx‖₂²]` with x "the input activation of pretraining data at θ₀" — **our object exactly**, one eigendecomposition short (`eigen`=0, `principal`=0, `subspace`=1, bibliography only) |
| 3 | **arXiv:2606.07082** | SFT/OPD/RLVR deltas in one shared basis, one null: "global update density decreases from SFT to OPD to RLVR: 92.73%, 46.28%, and 27.76%" |
| 4 | **arXiv:2607.22929** (HarmAlign) | Preconditioner-aware placement: asks whether an Adam attacker "circumvents the Ω(τ²log(1/ε)) barrier via its per-coordinate second-moment normalization" and picks a basis so diagonal rescaling cannot undo it |

**Lane 4 nuance:** HarmAlign *manufactures* immovability with curvature (loss-landscape shaping —
already carved out by our own "as opposed to" clause) rather than exploiting immovability the
optimizer already exhibits. **Hazard:** HarmAlign's "second moments" are of **activations**, not
Adam's optimizer state. Method names verified real: `HarmAlign` ×64 in 2607.22929, `SpecDef` ×105
in 2602.18868.

**Lane 4 also found the field asking for our lane.** arXiv:2602.18868 (the RepNoise group) closes
its abstract: *"future works will need to investigate methods that are not equivalent to controlling
convergence rate."* And arXiv:2605.14605's taxonomy of 15 defenses reduces them all to two
mechanisms, neither of which is an optimizer-avoided subspace — and its security argument is the
**inverse** of ours: those defenses make the gradient *small*; ours is **large gradient, suppressed
update**.

---

## Coverage — reported honestly

**Loop-until-dry was reached in every lane.**

| Lane | Rounds | Queries | New in-lane per round |
|---|---|---|---|
| 0 | 12 | ~107 | [6,6,6,7,3,0,1,0,1,3,0,0] |
| 1 | 13 | 64 | dry on 12–13 |
| 2 | 8 (+2 delegated) | ~130 | [8,9,10,0,4,3,0,0] |
| 3 | 7 | 54 | [20,0,4,2,0,0,0] |
| 4 | 9 | 109 | [12,9,0,0,3,0,0,0,0] |

### Gaps that are NOT covered negatives

1. **arXiv has no full-text search API.** A paper that localizes the effect in a body section
   without saying so in its abstract is **invisible to this entire sweep**. Structural, not fixable
   by more queries.
2. **Lane 4's WebSearch budget was exhausted (200/200) before its first call.** Google Scholar, lab
   blogs, Alignment Forum/LessWrong, and GitHub were **never swept for Lane 4**. An Alignment Forum
   post proposing optimizer-aware placement would not have been found. Lanes 0 and 3 also hit the
   200/200 cap mid-run.
3. **OpenReview is Cloudflare-gated** on all endpoints except `/notes/search`. Every OpenReview
   paper in Lane 2 is **ABSTRACT-ONLY and must stay UNVERIFIED**, including its two most
   consequential forums. Lane 3 was rate-limited at 20 req/25s, leaving ~16 forum IDs seen only as
   IDs, never as titles.
4. **Semantic Scholar 429'd** in Lanes 2, 3, and 4 — blocking "cited by" for arXiv:2502.16982,
   2506.19697, 2605.07302, 2602.11185, and blocking keyword search for all of Lane 4. Logged as
   failures, **not** as null results.
5. **Lane 0 has 7 papers tagged UNVERIFIED** that must be fetched before quoting.

### One lead worth a manual browser look
OpenReview forum **`7ffJo4vtTY`** — reportedly the only source putting "privileged directions" in
**weight** space (right singular vectors of W) rather than activation space. Cloudflare-blocked.

---

## Recommended next actions

1. **Rename the house term** — "gradient sink" is taken by arXiv:2603.17771.
2. **Run T2 first** — it is free (cached weights) and it can invert the central finding.
3. **Settle T1** — reconcile reader gain against arXiv:2605.07302's App. I, being explicit that the
   objects (weight SVs vs activation energy) and nulls (none vs energy-matched) differ.
4. **Re-scope Lane 0's contribution to the CAUSE**, citing arXiv:2605.16600 for the observation and
   beating its anisotropic-gradient-accumulation explanation.
5. **Lane 3 must account for T3** before committing GPU time.
6. **Lane 2 is the most open** — but it must now clear arXiv:2605.06654, which is one
   eigendecomposition from the claim.
