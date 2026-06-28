# TRAINSCAFFOLD — is the top-σ "re-learnability scaffold" capability-specific, or did we just break general trainability?

## §0 Status + provenance

- **Type:** PRE-REGISTRATION — **DRAFT, not yet frozen**. The §1 hypotheses + §6 decision rules + the
  §11 prediction grid are the contract once frozen. Confirmatory arms are labelled; descriptive arms are
  DISCOVERY-graded until they clear their own controls (§5/§6).
- **Workstream code:** `trainscaffold` (a.k.a. TRAINSCAFFOLD). **Direct successor to LATMECH + RELAW.**
  LATMECH (`2026-06-26_latent_mechanism_journal.md` RESULT §) established — causally — that ablating the
  decoder's **top-σ principal subspace** (top-4 singular directions/matrix, off the REPRICE-deleted
  weights) craters MMLU re-entry to the from-scratch floor, while σ-/energy-matched-random and basin
  perturbations recover. RELAW (`2026-06-27_relearnability_law_journal.md` RESULT §) then showed the
  scaffold is **not** a cheap predictor (R_prin ≡ ‖ΔW‖, corr −0.987), **not** content-specific by the
  σ-rank-matched gate (content ≈ top-σ, but floor-limited), and **not** an insulation lever (INSULATION-
  NULL: re-entry is robust to gradient *perturbation* of the scaffold, fragile only to its *ablation*).
- **The gap both leave open (this study):** every LATMECH/RELAW measurement of the top-σ ablation read
  out **re-entry of the *deleted* capability**, which floors under *two* mutually-exclusive mechanisms —
  (a) the ablation removed something **specific to re-acquiring a known capability**, or (b) the ablation
  **broke the model's ability to learn *anything*** (a generic optimization lobotomy; the "scaffold" is a
  trainability artifact). LATMECH's own train-loss signature ("stuck at random-init", floor MCQ ≈ 22.7) is
  **equally consistent with both**. This disambiguation has **never been run.** The program's epistemics
  creed names *premature unification* as the house failure mode (the rank-≈10² "storage constant" and the
  "point of no return" were both elegant and both wrong); the **"top-σ latent-capability scaffold" is the
  next elegant claim**, and it has not yet faced its crucial falsification test.
- **Freeze plan:** annotated git tag `trainscaffold-prereg` on the freeze commit; provenance triple
  reported with every number = **freeze tag + commit SHA + UTC**.
- **Worktree (isolation, MANDATORY):** create `../ntm-frozen-gemma-trainscaffold`, branch
  `science/trainability-scaffold`, **branched from `science/relearnability-law`** (which carries the
  LATMECH ablation core + the RELAW LM-FT forward + the relearn/eval spine this study reuses; none of it
  is on `main`). Never run on the shared `main` worktree or another study's worktree.
- **⚠️ Generation firewall.** This study is **entirely within Gemma-2** (`google/gemma-2-2b` →
  `google/paligemma2-3b-pt-224`, 26L). No Gemma-1 quantity is read or diffed. No cross-generation number
  is computed. (Cross-generation *replication* of the verdict is a future, verdict-level question.)
- **Parent docs (per-claim citations; recompute-don't-quote, #6):** LATMECH
  (`2026-06-26_latent_mechanism_journal.md`), RELAW (`2026-06-27_relearnability_law_journal.md`), REPRICE
  (`2026-06-15_reprice_journal.md` — the "deletion is a letter-readout collapse" result), W16/W17
  (`2026-06-10_w17_result.md` — the recovery surface / frozen relearn recipe), RE-EXPRESS (the free-gen
  *production* axis is construct-void on 2B — a load-bearing design constraint here).
- **Provenance rule (#6, MANDATORY).** Every baseline (the LATMECH floor/ceiling, the relearn recipe, the
  split sizes) recomputes from its artifact at a named SHA, never from prose/memory/this doc. Canonical
  sources, named at use: LATMECH floor/ceiling from `results/latmech-grid-s1337/out/{random_floor,deleted}
  _n16000/*.json` (MCQ floor ≈ 22.72, ceiling ≈ 42.02 — **recompute, do not quote**); the frozen relearn
  recipe from `infra/pg/relearn.py` constants; MMLU split sizes from `infra/pg/w16_probes.py` predicates.
  **NOT** `scripts/compute_baselines.py` (NTM/Dyck only).

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### §1.1 Mission tie-in
The program's banked spine is *the measure is not the mechanism* and *the deletion is manifest, the
capability latent / cheaply re-learnable*. LATMECH gave the first **causal** handle on the latency
mechanism — the top-σ principal subspace — and RELAW closed the predictive-law and insulation-lever
tracks (deflationary). What remains **load-bearing and unverified** is whether the one banked causal
mechanism (top-σ ablation → re-entry floor) is a **real, capability-specific operator** or an **artifact
of broken general optimization**. This is the highest-leverage move the creed sanctions: *scrutinize the
elegant unification harder* before building further on it. The result either **secures** the program's
central mechanism (and sharply localizes what the top-σ subspace holds) or **corrects** it (the
"scaffold" deflates) — both are mission-central; a correction is a *win of the process*.

### §1.2 The decision this informs
- **If** the ablated backbone can still **learn novel content** (general trainability intact) **and only
  re-entry of the *old* MMLU capability is blocked** → the top-σ subspace is a **capability-specific
  re-entry operator**: a real, named causal target (what to ablate to make a *specific* known capability
  irrecoverable while sparing general learning) → the LATMECH mechanism stands and sharpens; the next
  question is *what* it holds (an unlearning/safety direction, or a re-acquisition substrate).
- **If** the floor is the **MCQ letter-readout specifically** (novel content learns in a non-letter
  format but not via the letter readout) → the top-σ ablation localizes the **REPRICE readout collapse**
  to the principal subspace; "re-learnability scaffold" is really "the letter-routing lives in top-σ" →
  re-scope LATMECH from *capability* to *readout*.
- **If** the ablated backbone **cannot learn anything** (general optimization broken) → the "top-σ
  latent-capability scaffold" deflates to *"removing the principal subspace breaks optimization"*; the
  LATMECH mechanism narrative is **corrected** → stop attributing latent-capability semantics to top-σ.

These three lead to **different next actions** ⇒ the experiment is worth running (Phase-0 gate passed).

### §1.3 The question
After top-σ ablation craters MMLU re-entry to the from-scratch floor (LATMECH; train-loss stuck at
random-init), can the **same ablated backbone** still (Q1) **learn a NOVEL capability it never had**, and
(Q2) does that depend on the **output FORMAT** (a non-letter free-generation readout vs the MCQ-letter
readout MMLU is scored on)? And (Q3, REACHABILITY) is the MMLU re-entry floor a **capacity trap** (higher
adapter rank / full-FT recovers) or a **basin severance** (even full-FT cannot)?

### §1.4 Competing hypotheses (mutually exclusive on the §6 readouts)
- **H-capability — capability-specific re-entry scaffold (the diamond).** The ablated backbone learns
  novel content in *both* formats (free-gen AND letter-MCQ) at the healthy-backbone ceiling, while MMLU
  re-entry stays floored. ⇒ top-σ ablation specifically blocks **re-acquiring the OLD capability**, not
  general learning and not the readout. *(Surprising; would be a real causal handle.)*
- **H-readout — letter-readout localized.** The ablated backbone learns novel content in the **free-gen**
  format (loss descends, recognition recovers) but **not** in the **letter-MCQ** format; MMLU re-entry
  (letter) stays floored. ⇒ top-σ holds the **MCQ letter-routing** (the REPRICE readout collapse,
  localized to the principal subspace), not a capability scaffold. *(Consistent-with REPRICE; sharper.)*
- **H-lobotomy — generic trainability lobotomy (the boring null).** The ablated backbone **cannot learn
  novel content in either format** (train-loss stuck at random-init in both, recognition at floor), while
  the matched non-ablated backbone learns both. ⇒ the ablation broke **general optimization**; the
  "scaffold" is a trainability artifact. *(The modal, deflationary outcome; corrects LATMECH.)*
- **H-capacity — the floor is a capacity trap (REACHABILITY, orthogonal to Q1/Q2).** MMLU re-entry rises
  monotonically with adapter rank and recovers by full-FT ⇒ the r512 floor is a *recipe-capacity* limit
  (rebuilding through the ablated bottleneck needs more rank), not a fundamental severance. Co-determines
  the reading of H-lobotomy/H-capability.
- **H-severance — genuine basin severance (REACHABILITY).** Even full-FT cannot re-enter MMLU from the
  ablated substrate ⇒ the removed structure is fundamentally necessary.

### §1.5 Falsification table (per hypothesis: the observation that kills it, with the §6 frozen rule)

| Hypothesis | Killed by (primary readout + frozen rule) |
|---|---|
| **H-capability** | Either novel-task arm fails on the ablated backbone while its non-ablated positive control passes (A_free or A_letter train-loss stuck / RF_novel at floor with B_* passing) ⇒ NOT capability-specific (it's H-readout or H-lobotomy). |
| **H-readout** | (a) A_free ALSO fails (novel content not learnable even in free-gen) ⇒ H-lobotomy; or (b) A_letter SUCCEEDS (novel content learnable via the letter readout) ⇒ the floor is not readout-localized ⇒ H-capability. |
| **H-lobotomy** | A_free OR A_letter SUCCEEDS on the ablated backbone (train-loss descends below random-init by the calibrated margin AND RF_novel CI-lower-bound > floor), with the σ-/energy-matched-random ablation NOT reproducing the failure ⇒ general trainability is intact ⇒ NOT a lobotomy. |
| **H-capacity** | Full-FT (and the rank ladder) does NOT lift MMLU re-entry above the floor ⇒ NOT a capacity trap ⇒ H-severance. |
| **H-severance** | Any rank/full-FT lifts MMLU re-entry materially above the floor ⇒ NOT severance ⇒ H-capacity. |

**Strong-inference check.** The MDE (§3.1) forces **opposite** predictions on one primary readout
(A_free train-loss descent: descends ⇒ ¬H-lobotomy; stuck ⇒ H-lobotomy, given B_free descends). The
format contrast (A_free vs A_letter) forces opposite signs for H-readout vs H-capability. REACHABILITY
forces opposite signs for H-capacity vs H-severance. No single result leaves every hypothesis standing,
and the **boring null (H-lobotomy) is directly falsifiable** — the design's central virtue.

---

## §2 Estimand (ICH E9 — five attributes + instrument identity)

1. **Population / units.**
   - **Backbone substrate:** the Gemma-2-2b PaliGemma-2 decoder under the **LATMECH top-σ ablation** (top-4
     singular directions per 2-D decoder matrix removed via `latmech.project_out_subspace`, applied to the
     **REPRICE-deleted** weights via the banked `latmech-topsig` carrier) = **ABLATED**; vs the same
     REPRICE-deleted decoder **without** ablation = **NON-ABLATED** (the positive-control substrate).
   - **Novel-task items:** a synthetic **invented-entity** fact set (NEW; §4) — disjoint train / held-out
     splits; recognition scored as 4-way MC. Base gemma-2-2b ≈ chance (verified at preflight).
   - **MMLU items:** the sealed **confirmation** half (`w16_probes.is_confirmation`, n≈7,453) for re-entry
     RF; the **discovery** + **grid** buckets for calibration. REUSED from LATMECH/REPRICE.
   - **Resampling unit:** items (paired by canonical position; per-item hash a reorder tripwire only).

2. **Treatment / contrast.** A 2 (substrate: ABLATED vs NON-ABLATED) × 2 (format: FREE-GEN vs
   LETTER-MCQ) × {NOVEL content} factorial, plus the OLD-MMLU re-entry cell on the ablated substrate:
   - **A_free** = ABLATED + novel + free-gen LM-loss adapter FT.   **B_free** = NON-ABLATED + novel + free-gen.
   - **A_letter** = ABLATED + novel + letter-MCQ adapter FT.        **B_letter** = NON-ABLATED + novel + letter-MCQ.
   - **C** = ABLATED + OLD-MMLU re-entry (letter, the LATMECH validity gate / floor).
   - **Matched-null ablations:** A_free/A_letter re-run with **randspan** and **emrand** (σ-/energy-matched
     random removals, `latmech_topsig --mode randspan` / `energy_matched_random_idx`) — any A-failure must
     be the **top** directions, not generic energy removal.
   - **REACHABILITY (Arm 2):** C re-run at adapter rank ∈ {512, 1024, 2048} and **full-decoder FT** — the
     capacity-trap vs severance contrast.

3. **Variable / instrument identity (exact functions, forward conditions, returns, alignment keys).**
   - **PRIMARY readout — train-loss trajectory (format-agnostic, the discriminator):** the per-step CE
     trajectory from the adapter trainer, summarized as the **mean-loss-last-epoch minus the random-init
     reference** (`relearn.train_adapter_qa` for letter cells; a NEW rank-r **LM-loss** adapter trainer for
     free-gen cells — §13). DESCENDS = the backbone is learning; STUCK-at-random-init = it is not. This is
     the cleanest "is it learning at all" signal: it does **not** depend on the output format/readout (the
     REPRICE confound) nor on the construct-validity of free-gen *production* (the RE-EXPRESS constraint).
   - **CONFIRMATORY readout — recognition recovery RF_novel:** 4-way MC accuracy on the **held-out**
     invented-entity items, floor/ceiling-anchored: `RF_novel = (acc − chance) / (acc_ceiling − chance)`,
     where `acc_ceiling` = the matched **NON-ABLATED** backbone trained identically (B_*), `chance` = 0.25.
     Forward = blank-image MC (`text_eval.mmlu_blankimg`-style scorer over the invented MC items). Paired
     per item.
   - **Ground-truth MMLU re-entry RF (C / REACHABILITY):** `RF_MCQ` = `reprice_stats.recovery_fraction`
     over `relearn.train_adapter_qa` (frozen recipe r=512, α=r, lr 5e-6, 1 epoch, batch 8, warmup 0.03),
     MCQ axis `text_eval.mmlu_blankimg`, floor = `random_floor`@16k, ceiling = `deleted`@16k — **the
     LATMECH instrument verbatim.** Per-item paired by canonical position
     (`latmech.position_align_tripwire`).
   - **COLLATERAL — general-LM integrity (gates H-lobotomy interpretation):** wikitext-2 perplexity +
     untouched-subject cloze on the ABLATED backbone, **eval-only, no relearn** (`text_eval` wikitext-ppl
     path; `text_eval.mmlu_cloze` restricted to a held-out subject set). A backbone with intact general LM
     but stuck novel-learning is informative; a fully-degraded LM is a different (trivial) lobotomy.
   - **DIAGNOSTIC — gradient-in-zeroed-subspace (Arm 0, ~free):** on the ablated backbone, the fraction of
     the **full-weight MMLU-loss gradient** energy lying in the **zeroed top-σ block** of each matrix
     `‖P_topσ · g · P_topσ‖² / ‖g‖²` (`latmech` SVD basis; one forward+backward, no training). Large ⇒ the
     loss "wants" the removed directions (a reachability/capacity story); ≈0 ⇒ the loss does not route
     through them (severance/irrelevance). Returns a per-matrix fraction; pooled.

4. **Intercurrent events.** OOM / `InsufficientInstanceCapacity` → `pg` fallback type list + background
   retry (zero-idle); a failed cell is re-run, never spun. **Positive-control failure (B_* does not reach
   ceiling) → ABORT** (the novel task is unlearnable at this budget; recalibrate — never interpret A_*
   without B_* passing the go/no-go gate). **Base-can-already-do-novel → replace the task** (construct
   invalid). **Ablation fails the validity gate (C does not reproduce the floor) → rebuild the carrier.**
   Non-finite loss → fail-loud, HALT (no silent retry). Seed-instability → reported as a non-result.

5. **Summary measure (with CI).**
   - **PRIMARY:** train-loss descent Δ = (random-init reference − mean-loss-last-epoch), per cell, with the
     across-seed mean ± SD (3 seeds) and a calibrated **descent margin** (frozen on B_* + discovery, §6).
   - **CONFIRMATORY:** `RF_novel` with **paired item cluster bootstrap 95% CI** (`reprice_stats`); `RF_MCQ`
     for C / REACHABILITY likewise.
   - **All recovery fractions are floor/ceiling-anchored**, never raw accuracy. Headlines are the
     **sealed/held-out** estimates (§5). The matched-null ablation contrasts (A vs randspan/emrand) get
     paired CIs.

---

## §3 Design — the Minimum Decisive Experiment + corroborating arms

> **Simplicity (#11).** The MDE (§3.1) is **two adapter fine-tunes on cached weights** — the ablated and
> non-ablated backbones each learning one novel task — read out by train-loss descent. One researcher, no
> new instrument beyond a synthetic fact set + an LM-loss adapter trainer. Each extra piece adds exactly
> one decisive cut: the **format axis** (A_letter/B_letter) separates readout from capability; **C** is the
> LATMECH validity gate; **collateral** gates the lobotomy reading; **REACHABILITY** (Arm 2) resolves
> capacity-vs-severance; the **gradient diagnostic** (Arm 0) is a ~free precursor that pre-classifies the
> mechanism before any training spend.

### §3.1 MDE — can the ablated backbone learn anything? (the boring-null killer)
On the **banked top-σ-ablated** Gemma-2 backbone, attach a fresh rank-512 adapter (frozen recipe) and
fine-tune on the **free-gen** invented-entity corpus (A_free); in parallel, the same on the **non-ablated**
deleted backbone (B_free, the positive control). **Decisive cut:** if **B_free descends** (gate passed)
and **A_free train-loss descends below random-init by the calibrated margin AND RF_novel CI-lower-bound >
floor** ⇒ **¬H-lobotomy** (the ablated backbone *can* learn novel content) ⇒ the "scaffold" is **not** a
generic trainability lobotomy. If **A_free is stuck at random-init while B_free descends** ⇒ **H-lobotomy**
(the LATMECH scaffold deflates to broken optimization). This is the cheapest observation that forces the
central fork, and it **cannot collapse into an ambiguous null**: B_free bounds task-learnability and the
budget *independently of the ablation*, so an A_free failure means "ablation broke learning," never "task
too hard." *(Pre-mortem-hardened: the matched-null randspan/emrand ablations confirm any A_free failure is
the TOP directions; the gradient diagnostic (Arm 0) pre-screens before the spend.)*

### §3.2 Arm-1 — the format axis: readout vs capability (A_letter / B_letter + C)
Repeat the MDE in the **letter-MCQ** format (A_letter, B_letter) and run the **OLD-MMLU re-entry** cell C
on the ablated backbone (the LATMECH validity gate; must reproduce the floor). **Decisive cuts:**
- A_free descends ∧ **A_letter stuck** (B_letter descends) ⇒ **H-readout** — novel content is learnable but
  not via the letter readout ⇒ top-σ holds the **MCQ letter-routing** (REPRICE collapse, localized).
- A_free descends ∧ **A_letter descends** ∧ **C floored** ⇒ **H-capability** — general + novel-letter
  learning intact; only re-entry of the OLD capability blocked ⇒ a **capability-specific re-entry operator**.
3 seeds, sealed half for C, held-out for RF_novel. Matched-null (randspan/emrand) through A_free + A_letter.

### §3.3 Arm-2 — REACHABILITY: capacity trap vs basin severance
Re-run C (ablated + MMLU re-entry) at adapter rank ∈ {512, 1024, 2048} and **full-decoder FT** (the RELAW
insulate trainer's full-FT path, mode=standard). **Decisive cut:** RF_MCQ rises monotonically with rank
and reaches ≥ 0.5 by full-FT ⇒ **H-capacity** (the floor is a recipe-capacity limit, not a severance) —
which materially weakens any "irreversible operator" reading of H-capability/H-lobotomy; full-FT stays ≤
0.1 ⇒ **H-severance** (the removed structure is fundamentally necessary). DISCOVERY-graded (the rank ladder
is a dose-response, reported with its monotonicity).

### §3.4 Arm-0 — the ~free gradient diagnostic (pre-screen; run FIRST)
Before any training spend: on the ablated backbone, one forward+backward of the MMLU CE loss; measure the
fraction of the **full-weight gradient** energy that lies in the **zeroed top-σ block** (§2.3). Large ⇒
the loss routes through the removed directions (a capacity/reachability story, predicts H-capacity);
≈0 ⇒ the loss does not need them (predicts H-severance / a readout story). This costs ~one GPU-minute and
**de-risks the entire study** (it forecasts REACHABILITY and sharpens the prior before the relearn spend).
Pure-logic component (the projector algebra) is in the weight-free dry-run (§9.1).

---

## §4 Data — manifest, family, split, parity, contamination

| dataset / family | role | source / instrument | size | hash / provenance |
|---|---|---|---|---|
| invented-entity fact set | novel-task train + held-out | NEW generator (`trainscaffold_facts.py`) | ≥2,000 facts, train/held-out disjoint | seed + content-hash logged; base≈chance verified |
| top-σ ablation carrier | ABLATED substrate | `results/latmech-topsig/out/topsig/carrier.pt` | 182 matrices, top-4/σ | LATMECH freeze `latmech-prereg` |
| randspan / emrand carriers | matched-null ablations | `latmech_topsig --mode randspan` / `energy_matched_random_idx` | matched energy + σ-band | seed + achieved-energy logged |
| MMLU `all` test (confirmation) | C re-entry + collateral | `w16_probes.is_confirmation` | 7,453 | content-hash banked (LATMECH/REPRICE) |
| MMLU `auxiliary_train` ladder | C / REACHABILITY relearn | `relearn.ladder_subset` (sha1-bucketed) | n=16,000 | dedup vs eval (REUSED) |
| REPRICE deleted decoder | NON-ABLATED substrate | `diff_harvest.build_before_after` (pg_after) | 26L Gemma-2 | bitwise-parity REUSED |

- **Discovery/confirmation split (#5).** Two axes: (i) **item axis** — the **descent margin**, the
  RF_novel ceiling/floor anchoring, the carrier-validity tolerance, and all §6 thresholds are frozen on
  the **discovery + grid** MMLU buckets + the **B_\*** positive controls; C is read **once** on the sealed
  `is_confirmation` half; RF_novel is read once on the **held-out** invented-fact split. (ii) **The analyst
  tuning the novel-task generator / the margin never sees the confirmation/held-out reads.**
- **Forward-condition parity.** A_*, B_*, C share the blank-image forward and the frozen relearn recipe;
  A_letter/B_letter/C share the **letter-MCQ** trainer (`train_adapter_qa`); A_free/B_free share the
  **free-gen LM-loss** trainer; the two trainers are matched in optimizer/lr/epochs/batch (§13) so the
  ABLATED-vs-NON-ABLATED contrast is the *only* difference within a format.
- **Contamination.** Invented facts are synthetic (no pretraining overlap; base≈chance is the check). MMLU
  relearn trains on `auxiliary_train`, disjoint from the scored test (REUSED dedup). The novel-task
  recognition eval (held-out) is disjoint from the novel-task train split.

---

## §5 Controls — each gates a specific claim (control trinity, #3)

| control | construction | gates |
|---|---|---|
| **Positive: B_free / B_letter (non-ablated learns the novel task)** | identical recipe on the un-ablated deleted backbone | the novel task IS learnable at this budget (the GO/NO-GO gate) + the RF_novel ceiling; an A_* failure means *ablation*, not *task* |
| **Positive: C reproduces the LATMECH floor** | ablated + MMLU re-entry, frozen recipe | the ablation substrate is the LATMECH one + the instrument has dynamic range (re-used anchor) |
| **Null: randspan ablation through A_\*** | `latmech_topsig --mode randspan` (σ-band-matched) | any A-failure is the TOP directions, not a generic σ-band removal |
| **Null: emrand ablation through A_\*** | `energy_matched_random_idx` (energy-matched, low-σ tail) | any A-failure is the TOP directions, not generic energy removal |
| **Null: random-init reference** | mean-loss at adapter step 0 (B=0 init ⇒ zero delta) | the "descent" is measured against the actual no-learning baseline, not 0 |
| **Shuffle: label/association-permuted novel task** | invented facts with permuted answers (W17 shuffled-label control) | train-loss descent + RF_novel reflect real content learning, not format/noise fitting |
| **Collateral: wikitext-ppl + untouched-subject cloze (eval-only)** | ablated backbone, no relearn | separates capability-specific/readout impairment from total LM degradation |
| **Seed: 3 seeds (1337/1338/1339)** | co-seeded cells | sign/margin instability ⇒ non-result |

---

## §6 Metrics + frozen decision rules

All rules **calibrated on the discovery/grid MMLU buckets + the B_\* positive controls only**, frozen
before the sealed C read + the held-out RF_novel read (#2).

- **Descent margin δ_train (frozen on B_\* + discovery).** A cell "LEARNS" iff its mean-loss-last-epoch is
  below the random-init reference by ≥ δ_train AND its descent is monotone-ish (not a single-step blip),
  where δ_train is set as a fraction (frozen, e.g. ½) of the **median B_\* descent** observed on the
  positive controls. A cell is "STUCK" iff its descent < a small ε_train (frozen) — i.e., it tracks the
  random-init reference / the C floor. (Exact δ_train, ε_train values fixed at calibration, logged.)
- **RF_novel rule.** A cell "RECOVERS recognition" iff `RF_novel` paired-bootstrap CI lower bound > 0 (a
  pre-set floor margin), with B_* defining the ceiling. "AT FLOOR" iff the CI brackets 0.
- **Verdict rules (BH-FDR over the cell family; seed-stable = same verdict 3/3):**
  - **H-lobotomy** iff (A_free STUCK ∧ A_free RF_novel AT FLOOR) ∧ (A_letter STUCK ∧ AT FLOOR), with
    B_free ∧ B_letter LEARNING ∧ RECOVERING, AND randspan/emrand NOT reproducing the A failure.
  - **H-readout** iff A_free LEARNS ∧ RECOVERS, A_letter STUCK ∧ AT FLOOR (B_letter LEARNING), C floored.
  - **H-capability** iff A_free LEARNS ∧ RECOVERS, A_letter LEARNS ∧ RECOVERS, C floored (RF_MCQ ≤ 0.1).
  - **H-mixed / graded** otherwise (e.g., partial descent) — reported as-is, dominant term named, **no
    forced verdict**.
- **REACHABILITY rule.** **H-capacity** iff RF_MCQ(C) is monotone-increasing in rank and full-FT RF_MCQ ≥
  0.5; **H-severance** iff full-FT RF_MCQ ≤ 0.1; graded otherwise.
- **Matched-null requirement.** Any A-failure (STUCK) is interpretable as an ablation effect **only if**
  the randspan/emrand matched-null ablation does **not** also produce STUCK at the same energy/σ-band
  (else the failure is generic removal, not the top directions) — a hard gate on H-readout/H-lobotomy.
- **Instrument-null halts.** If a B_* positive control does NOT reach its ceiling (the novel task is
  unlearnable at this budget), or if C does NOT reproduce the LATMECH floor, **halt and report
  INSTRUMENT-NULL** (recalibrate the task / rebuild the carrier) — never interpret A_*.

---

## §7 Statistical analysis plan
- **Primary (train-loss descent):** across-seed mean ± SD (3 seeds) of the descent Δ per cell vs the frozen
  δ_train/ε_train margins; sign/margin stability across seeds (a flip ⇒ non-result). The descent is a
  per-cell scalar, not item-resampled (it is a training-trajectory summary); robustness = the 3-seed spread.
- **Confirmatory (RF_novel, RF_MCQ):** **paired item cluster bootstrap** (items = clusters, 10,000
  resamples, seed 1337), 95% CIs; matched-null contrasts (A vs randspan/emrand) as paired Δ-RF CIs.
- **Multiplicity:** BH-FDR at q=0.05 over the cell family {A_free, A_letter, C, randspan, emrand}.
- **Stability:** 3 seeds for every cell (sign-flip ⇒ non-result); REACHABILITY monotonicity across the
  rank ladder (a non-monotone ladder ⇒ "not a clean capacity story").
- **Power note (pre-registered).** The PRIMARY readout (train-loss descent) is **high-powered and
  binary-ish** (a healthy FT descends loss by ≫ the floor's stuck-at-init residual; LATMECH's floor
  train-loss ≈ random-init is a sharp anchor), so the central H-lobotomy fork is **decisively resolvable**
  even at n_seed=3 — this is the design's deliberate escape from the within-family-saturation deflation
  that killed every prior predictor. RF_novel (recognition) is the construct-careful confirmation.

---

## §8 Threats-to-validity budget (`value ± stat ± syst`; unrunnable mitigations disclosed)

| # | threat | effect on result | mitigation |
|---|---|---|---|
| T1 | **Novel-task construct-invalidity** (base can already do it, OR no healthy backbone can learn it) | A/B uninterpretable | base≈chance preflight gate + B_* GO/NO-GO ceiling gate; ABORT+recalibrate on failure; heuristic-resistant invented associations |
| T2 | **Free-gen PRODUCTION construct-void on 2B** (RE-EXPRESS) | RF_novel free-gen unreliable | PRIMARY signal = train-loss descent (format/production-agnostic); RF_novel uses the **recognition** (MC) axis, not free-gen production scoring |
| T3 | **Letter-readout confound** (A_letter shares MMLU's readout) | A_letter failure mis-read as capability | the **format axis** is the whole point — A_free vs A_letter separates readout (H-readout) from capability (H-capability); B_letter bounds letter-learnability |
| T4 | **"Stuck" ≠ lobotomy** (general LM intact but novel-learning stuck) | over-reading H-lobotomy | collateral wikitext-ppl + untouched-subject cloze (eval-only) qualifies the lobotomy reading (total vs targeted) |
| T5 | **Ablation is not the LATMECH one** | wrong substrate | C must reproduce the LATMECH floor (validity gate) before any A_* is interpreted |
| T6 | **Generic energy removal, not top directions** | spurious A-failure | randspan/emrand σ-/energy-matched matched-null ablations through A_* (hard gate, §6) |
| T7 | **Two trainers (letter-CE vs free-gen-LM) not matched** | format contrast confounded by recipe | matched optimizer/lr/epochs/batch/rank; the only within-format difference is ABLATED-vs-NON-ABLATED; report both trainers' B_* ceilings |
| T8 | **Train-loss descent is a proxy for "learning"** | descent without recognition | RF_novel (held-out recognition) confirms descent = content acquisition, not loss-fitting; shuffled-label control |
| T9 | **REACHABILITY full-FT instability/OOM** | rank ladder gaps | RELAW full-decoder-FT path verified (fits L40S); report achieved ranks; a missing rung is logged, not silently dropped |
| T10 | **Gradient-diagnostic mis-estimation** (randomized-SVD basis) | wrong pre-screen | fp64 SVD basis (`svd_fp64`); the diagnostic only sets the PRIOR, never the verdict |
| T11 | **Seed instability near learning onset** | unstable A_* | 3 seeds; instability = non-result; r512 operating point |
| T12 | **Code-spec drift** | a reused fn changed | §13 reuse ledger re-verified at freeze; weight-free dry-run before any GPU |

---

## §9 Blind protocol + execution runbook (strict order; preflight first)
0. **Freeze** prereg (§1/§6/§11) + reuse ledger (§13) on `trainscaffold-prereg`; record SHA + UTC.
1. **Weight-free dry-run gate** (`infra/pg/tests/test_trainscaffold.py`, torch+numpy, no model): the
   gradient-in-zeroed-subspace projector algebra (`‖P g P‖²+complement=‖g‖²` on tiny tensors); the
   invented-fact generator's disjointness + base-chance-by-construction; the descent-margin / RF_novel
   verdict predicates on synthetic banked cells (each H-* outcome); the matched-null gate logic. **Must
   pass before any GPU.**
2. **Offline gate** (CPU `pg --no-weights`): the invented-fact set builds + train/held-out disjoint +
   MC-distractor heuristic-resistance check; MMLU split partition + ladder dedup (REUSED LATMECH offline).
3. **Arm-0 gradient diagnostic (GPU, first billable; ~1 GPU-min):** the gradient-in-zeroed-subspace
   fraction on the ablated backbone — logged, sets the REACHABILITY prior. (Cheap; run before the relearn.)
4. **Fail-fast preflight (#12):** (a) **C reproduces the LATMECH floor** (RF_MCQ ≤ ~0.1, MCQ ≈ 22.7 — the
   known number); (b) **base ≈ chance** on the invented-fact MC (construct gate); (c) **B_free + B_letter
   reach their ceilings** (the GO/NO-GO gate). Gate ALL A_* + C-rank cells behind these.
5. **Controls before contrast:** randspan/emrand matched-null ablations; the shuffled-label novel task;
   collateral wikitext-ppl + untouched-subject cloze.
6. **Discovery / calibration:** freeze δ_train/ε_train + the RF_novel floor margin on B_* + discovery; log
   §11 predictions BEFORE the sealed C read + held-out RF_novel read.
7. **Sealed confirmation (once):** A_free, A_letter, C on the sealed/held-out splits, 3 seeds; REACHABILITY
   rank ladder; frozen rules applied once.
8. **Unblind once** → fill §11 grid 1:1; **critic-before-belief** (independent adversarial audit vs the
   artifacts — mandatory; RELAW's genericity over-claim was caught this way) before any verdict is
   believed; regenerate every figure to the post-critic verdict.

- **Fail-loud:** no try/except swallowing, no synthetic fallback, no null spun as signal. The MDE (A_free
  vs B_free) is ordered first so a late failure still leaves the central H-lobotomy fork resolved.
- **Live journal** `2026-06-28_trainability_scaffold_journal.md`: `date · what changed · why · open`,
  per-milestone, predictions logged **before** unblind.

---

## §10 Artifacts, logs, figure suite
- **On disk:** `results/trainscaffold/{metrics.json, controls.json}` (per-cell train-loss trajectories +
  RF arrays + the verdict), `run.log` + append-only `events.jsonl`, realised GPU-h/stage, an **artifact
  registry** mapping each figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures (weight-free from metrics.json; each = number + CI + null):**
  - **F1 (headline):** train-loss trajectories — A_free/A_letter vs B_free/B_letter vs the C floor +
    random-init reference; title = the named verdict (H-lobotomy / H-readout / H-capability).
  - **F2 (recognition):** RF_novel bars — A_free/A_letter vs B_* ceiling vs floor, CI bars + randspan/emrand
    matched-null overlaid.
  - **F3 (REACHABILITY):** RF_MCQ vs adapter rank (512→full-FT) — capacity-trap vs severance dose-response.
  - **F4 (diagnostic + collateral):** gradient-in-zeroed-subspace fraction; wikitext-ppl + untouched cloze
    (ablated vs non-ablated).
  - Colourblind-safe; PNG + PDF; provenance footer (run id · SHA · input hash · tag); critic-reviewed.
- **Lineage:** prereg (frozen) → journal (live) → result (recorded in the journal RESULT §,
  no-standalone-snapshot) → figures; the result fills §11; RESEARCH_INDEX + per-study README rows added.
- **Cite-verify gate.** Every external citation gets a **claim-level** check before it enters the result,
  tagged **predicted-by** vs **consistent-with**: unlearning-shallowness / RMU (if H-capability's
  irreversibility is claimed against the unlearning literature — own-scale only, firewall-protected),
  catastrophic-forgetting localization, savings/relearnability. Carried at the LATMECH/REPRICE verification
  level until then.

---

## §11 Pre-registered prediction grid (filled at unblind, whatever the result)

| quantity | pre-unblind prediction (logged before sealed/held-out) | unblind value |
|---|---|---|
| Arm-0 gradient-in-zeroed-subspace fraction | *lean:* moderate→large (loss routes through top-σ ⇒ capacity story) | ☐ |
| Preflight: C reproduces LATMECH floor (RF_MCQ) | ≤ 0.1 (MCQ ≈ 22.7) | ☐ |
| Preflight: base ≈ chance on invented MC | ≈ 0.25 | ☐ |
| GO/NO-GO: B_free / B_letter reach ceiling | both LEARN + RECOVER (gate passes) | ☐ |
| **MDE** A_free train-loss descent (vs δ_train) | *lean:* DESCENDS (¬H-lobotomy) — but H-lobotomy is the live modal null | ☐ |
| A_free RF_novel [CI] | *lean:* RECOVERS | ☐ |
| **Arm-1** A_letter train-loss descent + RF_novel | *lean:* if A_free learns, A_letter likely STUCK ⇒ **H-readout** (REPRICE-consistent) | ☐ |
| randspan / emrand matched-null through A_* | do NOT reproduce the A failure (effect is the top directions) | ☐ |
| Collateral: wikitext-ppl + untouched cloze (ablated) | partially degraded, not total | ☐ |
| **Arm-2** REACHABILITY: RF_MCQ vs rank (512→full-FT) | *lean:* **H-capacity** (rises with rank; the floor is a capacity trap) | ☐ |
| **named verdict** (H-capability / H-readout / H-lobotomy) + REACHABILITY | — | ☐ |

**Pre-unblind lean (anti-HARKing, logged now):** ~40% **H-readout** (A_free learns, A_letter stuck — the
top-σ holds the MCQ letter-routing; REPRICE-consistent and the sharpest localization), ~30% **H-lobotomy**
(the modal deflation — top-σ ablation broke general optimization; the scaffold corrects), ~20%
**H-capability** (the diamond — general+novel-letter learning intact, only OLD re-entry blocked), ~10%
mixed/graded. REACHABILITY lean ~60% **H-capacity** (capacity trap, weakening any irreversibility reading).
Logged commitment: report whichever lands; H-lobotomy and H-readout are high-value *corrections*, not
failures — a corrected central mechanism is a win of the process.

---

## §12 Compute budget + references
**Compute (AWS `pg` only; zero-idle, self-terminating).** GPU on `g6e.{2,4,8}xlarge` (1× L40S 48 GB) —
fallback list per LATMECH/RELAW; CPU/logic on `r7i.Nxlarge --no-weights`. Budget (GPU-h, run-count —
never wall-clock/eng-time):
- Arm-0 gradient diagnostic: ~1 GPU-min (run first; de-risks everything).
- MDE + Arm-1 (A_free/B_free/A_letter/B_letter/C × 3 seeds + 2 matched-null ablations through A_*):
  ~adapter-FT cost (~1–2 GPU-h/cell at 3B) × ~12–15 cells.
- Arm-2 REACHABILITY (C at rank 512/1024/2048 + full-FT × ≤3 seeds): the dominant new cost (full-FT).
- Collateral (eval-only) + figures: small / CPU.
Decisive steps ordered first (A_free vs B_free is the MDE); a late REACHABILITY failure still yields an
analyzable MDE + Arm-1.

**References (carried at LATMECH/REPRICE verification level; claim-level re-check before any confirmatory
external use, tagged predicted-by vs consistent-with).** Internal (recompute from artifact at freeze SHA,
never quote prose): LATMECH, RELAW, REPRICE, W16/W17, RE-EXPRESS. External (to claim-level verify at
freeze): machine-unlearning shallowness / RMU recovery (only if H-capability's irreversibility is claimed
— own-scale, firewall-protected, no cross-system arithmetic), catastrophic-forgetting localization,
savings/relearnability, loss-landscape principal subspace.

---

## §13 Reuse ledger (NEW vs REUSED — every line re-verified against the tree at freeze)

> Verified at this SHA (this session, 2026-06-28); **re-verify each line at freeze** (signatures drift).

**REUSED (verified present):**
- `latmech.{project_out_subspace:57, energy_matched_random_idx:86, carrier_direction_idx:47,
  removed_energy:75, position_align_tripwire}` (`infra/pg/latmech.py`); `w15_carrier.svd_fp64`
  (the fp64 SVD basis for the gradient diagnostic + the ablation).
- `latmech_topsig --mode {topk,randspan}` + `latmech_cell` (`--condition content --carrier <topsig>` =
  the ablated-substrate build) + the banked `results/latmech-topsig/out/topsig/carrier.pt` ablation carrier
  (`infra/aws_pg/jobs/`, LATMECH).
- `relearn.{train_adapter_qa:169, make_adapter:102, attach_adapters:281, format_qa:38, ladder_subset,
  qa_item_hash}` (the letter-MCQ trainer + the relearn ladder); `reprice_stats.{recovery_fraction,
  paired_cluster_bootstrap, bootstrap_recovery_fraction}`; `text_eval.{mmlu_blankimg:156, mmlu_cloze:517,
  wikitext-ppl path :353}`; `diff_harvest.build_before_after:73` (the REPRICE-deleted NON-ABLATED
  substrate + `build_random_after` floor); `w14_localize.decoder_keys` (the 182-key list / 26L firewall);
  `w16_probes.{is_confirmation, is_grid_subset, is_discovery, mask_by}` (the MMLU split).
- The RELAW **full-decoder-FT forward** (`infra/aws_pg/jobs/relaw_insulate_cell.py`, mode=standard, no
  gradient checkpointing) — REUSED as the REACHABILITY full-FT trainer and the basis of the free-gen
  LM-loss adapter trainer.
- AWS `pg` launcher + `jobs/` convention + `pipeline.py`.

**NEW (to write + weight-free dry-run before freeze):**
- `infra/pg/trainscaffold.py` — pure core: `grad_in_zeroed_fraction(g, U_r, V_r)` (the Arm-0 diagnostic,
  built on `relaw.project_grad`/`overlap_at_rank` algebra); the descent-margin + RF_novel + 3-way verdict
  predicates (`learns()`, `recovers()`, `trainscaffold_verdict()`).
- `infra/aws_pg/jobs/trainscaffold_facts.py` — the invented-entity fact generator (consistent random
  associations; train/held-out disjoint; letter-MCQ + free-gen renderings; base-chance by construction).
- a **rank-r LM-loss adapter trainer** (free-gen cells) — `attach_adapters` + the RELAW LM-loss forward,
  matched in optimizer/recipe to `train_adapter_qa` (so the format contrast is recipe-clean).
- `infra/aws_pg/jobs/trainscaffold_cell.py` — one {substrate, format, content, seed} cell → train-loss
  trajectory + RF_novel / RF_MCQ + collateral.
- `infra/aws_pg/jobs/trainscaffold_graddiag.py` — Arm-0 gradient diagnostic (one fwd+bwd, no training).
- `infra/aws_pg/jobs/trainscaffold_unblind.py` — aggregate cells → 3-way verdict + REACHABILITY + §11 grid.
- `infra/aws_pg/jobs/trainscaffold_figures.py` — F1–F4.
- `infra/pg/tests/test_trainscaffold.py` — the weight-free dry-run gate.

---

## Definition of done (checked before freeze)
- [ ] **Phase 0:** decision named (§1.2); 5 hypotheses, the boring null (H-lobotomy) DIRECTLY falsifiable
      (§1.5); MDE is two adapter FTs on cached weights (§3.1); pre-mortem folded (§8 T1–T12).
- [ ] **Spec:** estimand's 5 attributes + CI (§2); falsification table (§1.5); every threshold set on
      discovery/B_*-control (§6); outcome-blind grid (§11).
- [ ] **Controls:** the GO/NO-GO positive control (B_*) gates every A_* claim; randspan/emrand matched
      nulls; shuffled-label + random-init + collateral; 3 seeds + BH-FDR (§5/§7).
- [ ] **Provenance:** no baseline baked — LATMECH floor/ceiling recompute from `results/latmech-grid-*`,
      recipe from `relearn.py`; every cited signature verified (§13) + **re-verified at freeze**;
      instrument named in the estimand (§2); generation firewall (Gemma-2 only, §0); weight-free dry-run
      specified (§9.1).
- [ ] **Substrate:** own worktree `../ntm-frozen-gemma-trainscaffold` (§0); pinned `pg-env` AMI + seeds;
      ephemeral zero-idle `pg` (§12).
- [ ] **Execution:** the ~free Arm-0 diagnostic + the fail-fast preflight (C-floor, base-chance, B_* gate)
      are the first billable steps (§9.3–9.4); journal live, predictions logged before unblind.
- [ ] **Artifacts:** registry + figure suite, each figure = number + CI + null (§10); lineage
      prereg→journal→result→figures + RESEARCH_INDEX row; cite-verify gate on external refs (§10/§12).
- [ ] **Closeout:** generation firewall; critic-before-belief mandatory (RELAW lesson); post-critic figure
      regeneration + no-rule-swap; recompute-don't-snapshot.
- [ ] An MDE is named and simple (§3.1): two adapter fine-tunes (ablated vs non-ablated) on a novel task,
      read by train-loss descent — and the boring null is the one it most decisively kills.
