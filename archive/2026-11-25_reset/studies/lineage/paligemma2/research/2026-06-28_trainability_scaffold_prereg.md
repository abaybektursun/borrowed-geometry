# TRAINSCAFFOLD — is the top-σ "re-learnability scaffold" a capability-specific operator, or did we break general plasticity?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

- **Type:** PRE-REGISTRATION — **FROZEN** on tag `trainscaffold-prereg` (2026-06-28 UTC). The §1
  hypotheses + §6 decision rules (margins PINNED) + the §11 prediction grid are the contract. **Honest scope up front (#10):** this is a
  **hypothesis-scrutiny / gating** study, like its diagnostic parents LATMECH and RELAW — **no branch
  clears predictive ∧ novel ∧ practical on its own.** Its value is to **secure or correct** the program's
  one banked causal mechanism (the top-σ "re-learnability scaffold") and to **gate** a downstream
  practical bet (an unlearning/safety operator, or a re-acquisition substrate) that would be tested for a
  *measured* win elsewhere. It is mission-central, but diagnostic-grade; we do not let "mission-central"
  substitute for the bar.
- **Workstream code:** `trainscaffold`. **Direct successor to LATMECH + RELAW.** LATMECH
  (`2026-06-26_latent_mechanism_journal.md` RESULT §) showed ablating the decoder's top-σ principal
  subspace (top-4 σ-directions/matrix, off the REPRICE-deleted weights) craters MMLU re-entry to the
  from-scratch floor; perturbations recover. RELAW (`2026-06-27_relearnability_law_journal.md` RESULT §)
  showed the scaffold is not a cheap predictor, not σ-rank-content-specific (floor-limited), and not an
  insulation lever (re-entry robust to *perturbation*, fragile only to *ablation*).
- **The gap both leave (this study).** Every LATMECH/RELAW read of the top-σ ablation measured **re-entry
  of the *deleted* capability**, which floors under *mutually-exclusive* mechanisms: (a) the ablation
  removed something specific to **re-acquiring a known capability**; (b) it broke the model's **general
  ability to learn anything new** (a plasticity lobotomy; the "scaffold" is a trainability artifact). The
  train-loss-stuck-at-random-init signature fits *both*. **This disambiguation has never been run.** The
  creed names *premature unification* as the house failure mode (the rank-≈10² "storage constant" and the
  "point of no return" were both elegant and both wrong); the **top-σ scaffold is the next elegant claim**
  and has not faced its crucial falsification test.
- **Freeze plan:** annotated tag `trainscaffold-prereg` on the freeze commit; provenance triple with every
  number = **freeze tag + commit SHA + UTC**.
- **Worktree (isolation, MANDATORY):** `../ntm-frozen-gemma-trainscaffold`, branch
  `science/trainability-scaffold`, branched from `science/relearnability-law` (carries LATMECH ablation +
  RELAW LM-FT + the relearn/eval spine; none on `main`). Never run on `main` or another study's worktree.
- **⚠️ Generation firewall.** Entirely **within Gemma-2** (`google/gemma-2-2b` →
  `google/paligemma2-3b-pt-224`, 26L). No Gemma-1 quantity is read/diffed; no cross-generation number.
- **Adversarial-review provenance.** This DRAFT folds a 5-reviewer adversarial audit (2026-06-28) that
  caught a **fatal identification flaw** in the first draft — a frozen backbone + rank-512 adapter makes
  "learns the novel task" dominated by *adapter memorization*, not backbone trainability — and the
  corrections (held-out generalization PRIMARY; a **dead-backbone** negative control; MMLU-difficulty-matched
  novel task; powered equivalence tests; refill-blocked full-FT for severance) are folded throughout. The
  caught flaw is reported plainly: a win of the process.
- **Parent docs (recompute-don't-quote, #6):** LATMECH, RELAW, REPRICE (`2026-06-15_reprice_journal.md` —
  "deletion is a letter-readout collapse; recognition retained"), W16/W17 (`2026-06-10_w17_result.md` —
  the recovery surface / frozen relearn recipe), RE-EXPRESS (free-gen *production* is construct-void on 2B
  — a load-bearing constraint here: recognition, never production, is the capability axis).
- **Provenance rule (#6, MANDATORY).** Every baseline recomputes from its artifact at a named SHA, never
  from prose/memory/this doc. **No inline baseline numbers** (the LATMECH floor/ceiling, the recipe, the
  split sizes) are decision-bearing; each gate recomputes at use: LATMECH MCQ floor/ceiling from
  `results/latmech-grid-s1337/out/{random_floor,deleted}_n16000/*.json`; the frozen relearn recipe from
  `infra/pg/relearn.py` constants; MMLU split predicates from `infra/pg/w16_probes.py`. **NOT**
  `scripts/compute_baselines.py` (NTM/Dyck only).

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### §1.1 Mission tie-in (and its honest ceiling)
The program's spine is *the measure is not the mechanism* and *the deletion is manifest, the capability
latent*. LATMECH gave the first causal handle (top-σ); RELAW closed the predictive-law + insulation
tracks (deflationary). What remains **load-bearing and unverified** is whether the top-σ ablation is a
**real, capability-specific operator** or an **artifact of broken general plasticity**. Securing or
correcting this is the highest-leverage move the creed sanctions (*scrutinize the elegant unification
harder*). **What this study does NOT do:** clear the predictive∧novel∧practical bar. The downstream win
it *gates* — IF H-capability lands AND survives the severance gate — is an **irreversible,
capability-specific unlearning operator** (a safety/unlearning application, tested for a measured win in a
separate study, against the own-scale RMU/unlearning-shallowness baseline under the cite-verify gate). A
correction (H-readout / H-plasticity-loss / H-lobotomy) is a *diagnostic win of the process*, not a bar
clearance.

### §1.2 The decision this informs
- **If** the ablated backbone retains the ability to **acquire and generalize NOVEL knowledge** (held-out
  RF_novel ≫ the dead-backbone floor, approaching the matched ceiling) **and** MMLU re-entry stays floored
  **even at refill-blocked full-FT (severance)** → the top-σ subspace is a **capability-specific re-entry
  operator** (a named causal target; gates the downstream unlearning bet).
- **If** novel knowledge is learnable in a **non-letter** format but not via the **letter** readout →
  the residual MCQ letter-routing **on the head-deleted substrate** is carried by top-σ (REPRICE collapse,
  localized) → re-scope LATMECH from *capability* to *readout*.
- **If** the ablated backbone **cannot acquire novel knowledge in either format** (held-out RF_novel ≈ the
  dead-backbone floor) → the top-σ ablation broke **general plasticity**; the "scaffold" deflates → stop
  attributing latent-capability semantics to top-σ. (Sub-split by collateral: total LM loss vs
  plasticity-loss-with-LM-intact.)
- **If** MMLU re-entry **recovers at higher rank / full-FT (capacity trap)** → the floor is a recipe-capacity
  limit, **not** a fundamental severance → any "irreversible operator" reading is false.

These lead to **different next actions** ⇒ the experiment is worth running (Phase-0 gate passed).

### §1.3 The question
After top-σ ablation craters MMLU re-entry to the from-scratch floor (LATMECH): does the **same ablated
backbone** retain the ability to **acquire and generalize a NOVEL, MMLU-difficulty-matched capability**
(Q1), does that depend on **output FORMAT** (free-gen vs the MCQ-letter readout; Q2), and is the MMLU
re-entry floor a **capacity trap** (rank/full-FT recovers) or a **basin severance** (refill-blocked
full-FT cannot; Q3)?

### §1.4 Competing hypotheses (mutually exclusive on the §6 readouts)
The discriminating axis is **held-out generalization RF_novel** across the **4-substrate ladder**:
HEALTHY (pt-224, ceiling) · **B** = DELETED (REPRICE-deleted, the matched positive control) · **A** =
ABLATED (deleted + top-σ) · **R** = RANDOM-decoder (the LATMECH floor, the dead-backbone negative anchor).

- **H-capability — capability-specific re-entry operator (the diamond; gated on severance).** A acquires &
  generalizes novel knowledge in **both** formats at ≈ the B ceiling (RF_novel_A ≫ R floor), while MMLU
  re-entry C stays floored **including at refill-blocked full-FT**. ⇒ the ablation blocks **re-acquiring
  the OLD capability specifically**, not general plasticity, not the readout, and not as a mere capacity
  limit. *Assertable ONLY if Arm-2 returns H-severance (§3.3/§6).* *(Surprising; a real causal handle.)*
- **H-readout — letter-readout localized (on the deleted substrate).** A acquires novel knowledge in the
  **free-gen** format (held-out RF_novel ≫ R) but **not** via the **letter-MCQ** format; MMLU re-entry
  (letter) floored. ⇒ top-σ carries the **residual MCQ letter-routing of the head-deleted backbone**, not
  a capability scaffold. *(Consistent-with REPRICE; the locus claim is scoped, §3.2.)*
- **H-plasticity-loss — general new-learning dead, forward LM intact.** A cannot acquire novel knowledge
  in **either** format (held-out RF_novel ≈ R floor) **while collateral wikitext-ppl + untouched-subject
  cloze are intact** ⇒ the ablation removed *plasticity* (new-learning) while sparing the forward pass.
- **H-lobotomy-total — total optimization break.** A cannot acquire novel knowledge in either format
  **and** collateral LM is degraded ⇒ the ablation broke the model wholesale; "scaffold" is a trivial
  artifact.
- **H-capacity — the C floor is a capacity trap (REACHABILITY, NOT orthogonal — gates H-capability).** MMLU
  re-entry recovers with higher adapter rank / unconstrained full-FT (vs the non-ablated full-FT control)
  ⇒ the r512 floor is a recipe-capacity limit. **H-capability ∧ H-capacity** is reported as a
  *deflationary capacity/difficulty gradient*, NOT the diamond.

### §1.5 Falsification table (per hypothesis: the observation that kills it, with the §6 frozen rule)

| Hypothesis | Killed by (primary readout + frozen rule) |
|---|---|
| **H-capability** | (a) either A novel-task arm fails to generalize above the R floor while B passes (RF_novel_A equivalent to R by TOST) ⇒ ¬capability (H-readout / H-plasticity-loss); **or** (b) Arm-2 returns H-capacity (rank/full-FT lifts C) ⇒ the "only-OLD-blocked" premise is false ⇒ capacity gradient, not the diamond. |
| **H-readout** | (a) A_free **also** fails to generalize above R ⇒ H-plasticity-loss/total; or (b) A_letter **succeeds** (generalizes via the letter readout above R, separation > the frozen format-axis margin) ⇒ not readout-localized ⇒ H-capability. |
| **H-plasticity-loss** | (a) A generalizes above R in either format (TOST rejects equivalence-to-floor, directional CI > the frozen margin), with **emrand** matched-null NOT reproducing the failure ⇒ plasticity intact; or (b) collateral LM degraded ⇒ H-lobotomy-total. |
| **H-lobotomy-total** | Collateral wikitext-ppl + untouched-subject cloze intact ⇒ not total (H-plasticity-loss or better). |
| **H-capacity** | Refill-blocked full-FT (update projected out of the zeroed block each step) does NOT lift C above floor, AND the non-ablated full-FT control reaches ceiling ⇒ NOT a capacity trap ⇒ H-severance. |

**Dead-backbone two-sided check.** The boring null is falsifiable in **both** directions: spurious
*confirmation* is blocked by powered equivalence (TOST against the in-study R floor, not an underpowered
"CI brackets 0"); spurious *falsification* is blocked by the **dead-backbone control** — if the RANDOM
decoder R *also* "learns" the novel task via the adapter, the task lacks dynamic range to detect a
lobotomy ⇒ **INSTRUMENT-NULL halt** (the negative twin of the B abort). H-capability additionally cannot
be crowned over a capacity/difficulty gradient (gated on H-severance).

---

## §2 Estimand (ICH E9 — five attributes + instrument identity)

1. **Population / units.**
   - **Substrate ladder (the contrast axis):** **HEALTHY** = `paligemma2-3b-pt-224` decoder (no deletion);
     **B (DELETED)** = the REPRICE-deleted decoder (`diff_harvest.build_before_after` pg_after) — the
     **matched positive control** (same deletion as A, no ablation); **A (ABLATED)** = DELETED + top-σ
     ablation (top-4/σ via the banked `latmech-topsig` carrier); **R (RANDOM)** = the random-decoder floor
     (`diff_harvest.build_random_after`) — the **dead-backbone negative anchor**.
   - **Novel-task items (NEW; §4):** a synthetic **invented-knowledge battery** difficulty/breadth-matched
     to MMLU re-entry — **~16k items**, many entity×relation templates, **4-way type/length-balanced
     confusable distractors**, base gemma-2-2b ≈ chance (verified). Split: each fact **trained in one
     surface rendering**; **held-out = a DIFFERENT recognition rendering of the SAME trained entities**
     (tests **recall-generalization across surface form**, not unseen associations). Items paired by id.
   - **MMLU items (C / REACHABILITY):** the sealed **confirmation** half (`w16_probes.is_confirmation`)
     for re-entry RF; discovery+grid for calibration. REUSED.
   - **Resampling unit:** items (per-item paired; cluster bootstrap over items).

2. **Treatment / contrast.** The novel task run through the **same recipe** on each substrate × format,
   plus the MMLU re-entry cell on A, plus the REACHABILITY ladder:
   - **Format = FREE-GEN (masked LM-loss):** `A_free, B_free, R_free` (+ `HEALTHY_free` ceiling).
   - **Format = LETTER-MCQ (letter-CE):** `A_letter, B_letter, R_letter` (+ `HEALTHY_letter`).
   - **C = A + OLD-MMLU re-entry** (letter; the LATMECH validity gate / floor).
   - **Shuffle twin:** every A/B/R cell has a label-permuted twin (real must beat shuffle, §5/§6).
   - **Matched-null ablation:** A_free/A_letter re-run with **emrand** (energy-matched low-σ-tail removal;
     `energy_matched_random_idx`) — any A failure must be the **top** directions, not generic energy.
     *(randspan dropped as a hard gate — seed-unstable per RELAW, §5/§13.)*
   - **REACHABILITY (Arm 2):** C at adapter rank ∈ {512, 1024, 2048} (frozen-backbone **route-around**),
     **unconstrained full-decoder FT** (**refill**), and **refill-BLOCKED full-FT** (update projected out
     of the zeroed top-σ block each step) — with a **non-ablated full-FT positive control**.

3. **Variable / instrument identity (exact functions, forward conditions, returns, alignment keys).**
   - **PRIMARY readout — held-out RF_novel (generalization recognition; the verdict estimator):** held-out
     recognition accuracy on the rendering-disjoint MC probe of the **trained** entities, floor/ceiling-
     anchored to the **empirical** dead-backbone floor and matched ceiling:
     `RF_novel = (acc_cell − acc_R) / (acc_B − acc_R)` (R = random-decoder floor, B = matched DELETED
     ceiling; **all three resampled JOINTLY** in one bootstrap draw so B/R correlated noise propagates).
     Scorer = NEW generic **invented-MC recognition** scorer (cloze likelihood-ratio over the 4 candidate
     completions — readout-AGNOSTIC, the REPRICE recognition axis; NOT free-gen production [RE-EXPRESS],
     NOT the letter logit), **0-shot with a fixed neutral instruction, NO cross-fact exemplars** (exemplars
     would leak the pattern). Returns per-item correct/incorrect; paired by item.
   - **SECONDARY readout — train-loss descent (a NECESSARY-not-sufficient lobotomy screen, in-sample):**
     the per-step CE trajectory, summarized as mean-loss-last-epoch minus the **format-matched random-init
     reference**, from the format-matched trainer. **Masked to the fact-span tokens only** (non-fact label
     positions → −100; matched to the letter-CE single-target span) so descent measures **fact acquisition,
     not generic template-fitting**. Used ONLY for the narrow "can it optimize the masked target at all"
     fork, **and only valid because the dead-backbone control proves descent is backbone-dependent.**
     Never pooled across the two trainers (different units); the cross-format contrast is read ONLY on
     format-matched RF_novel.
   - **Ground-truth MMLU re-entry RF (C / REACHABILITY):** `RF_MCQ` = `reprice_stats.recovery_fraction`
     over `relearn.train_adapter_qa` (frozen recipe r=512, α=r, lr 5e-6, 1 epoch, batch 8, warmup 0.03 —
     recompute from `relearn.py`), MCQ axis `text_eval.mmlu_blankimg`, floor=`random_floor`@16k,
     ceiling=`deleted`@16k — **the LATMECH instrument verbatim**; full-FT via the RELAW full-decoder forward.
   - **COLLATERAL — general-LM integrity (SELECTS H-plasticity-loss vs H-lobotomy-total):** wikitext-2
     perplexity + untouched-subject cloze on each substrate, **eval-only, no relearn** (`text_eval`
     wikitext-ppl path; `mmlu_cloze` on a held-out subject set). Pre-registered as a **selector**, not a
     qualifier (§6).
   - **DIAGNOSTIC — gradient-in-REMOVED-dyads (Arm 0, DISCOVERY-only, ~free):** the fraction of the
     **full-weight MMLU-loss gradient** energy lying in the **removed rank-k diagonal dyads** `{u_i v_iᵀ}`
     of each matrix (matched to `latmech.project_out_subspace`; **U/S/V loaded from the banked carrier.pt**,
     not a fresh SVD), reported as the **contrast vs an emrand null** (a raw large fraction is consistent
     with *both* capacity and severance, so only the emrand-normalized contrast is informative). Sets the
     PRIOR; never verdict-load-bearing.

4. **Intercurrent events.** OOM/`InsufficientInstanceCapacity` → `pg` fallback + background retry (zero-
   idle). **Dead-backbone control R LEARNS the novel task → INSTRUMENT-NULL halt** (no dynamic range).
   **B does not reach the absolute GO/NO-GO threshold X (§6) → ABORT** (task unlearnable / underpowered;
   recalibrate — never interpret A). **Base can already do novel (acc ≫ chance on the held-out probe) →
   replace task.** **C does not reproduce the LATMECH floor → rebuild carrier.** Non-finite loss →
   fail-loud HALT. Seed-instability → reported (n_informative_seeds), never a verdict.

5. **Summary measure (with CI).**
   - **PRIMARY:** `RF_novel` with **paired item cluster bootstrap 95% CI** (items=clusters, 10,000
     resamples, seed 1337), B/R resampled jointly. Verdict via **directional rejection** (RF_novel CI > a
     frozen margin m_learn) AND **powered equivalence (TOST)** against the R floor (equivalence band frozen
     §6) — a cell that neither rejects nor accepts is **GRADED**. `n_informative_seeds` reported per cell
     (bit-identical floor-degenerate seeds count as 1).
   - **SECONDARY:** train-loss descent Δ (format-matched), across-seed mean ± SD (3 seeds), vs the frozen
     per-format 2-sided margins (§6).
   - **C / REACHABILITY:** `RF_MCQ` (paired item bootstrap, 3 seeds, CI); the rank ladder reported as a
     **descriptive Spearman ρ** (monotonicity is descriptive, not a veto), full-FT RF_MCQ + CI decisive.
   - All recovery fractions floor/ceiling-anchored; headlines are the **sealed/held-out** estimates (§5).

---

## §3 Design — the Minimum Decisive Experiment + corroborating arms

> **Simplicity (#11).** The MDE (§3.1) is the novel task run on **three substrates** (A, B, R) read by
> **held-out generalization** — one researcher, cached weights + one synthetic battery + one masked-LM
> adapter trainer + one MC scorer. Each extra piece adds one decisive cut: the **format axis** (Arm 1)
> separates readout from capability; **C + REACHABILITY** (Arm 2) resolve capacity vs severance and gate
> H-capability; the **collateral** selects plasticity-loss vs total; **Arm 0** is a ~free prior.

### §3.1 MDE — does the ablated backbone retain general plasticity? (the dead-backbone-anchored test)
On the novel task (free-gen, masked-LM, rank-512, frozen recipe), train **A** (ablated), **B** (matched
DELETED positive control), and **R** (random-decoder dead-backbone negative control); read **held-out
RF_novel** (generalization). **Decisive cut:** with **B passing the absolute GO/NO-GO** (acc_B ≥ X) and
**R at the floor** (the instrument-validity twins): RF_novel_A directional-CI > m_learn AND TOST-rejects
equivalence-to-R ⇒ **¬H-lobotomy/¬plasticity-loss** (the ablated backbone retains novel-knowledge
acquisition+generalization); RF_novel_A TOST-equivalent-to-R ⇒ **H-plasticity-loss/lobotomy** (as dead as
random for new learning). This is identifiable **because** R is a provably-broken backbone that must fail
the same recipe — the only thing proving generalization requires the **backbone**, not the **adapter**.
*(Pre-mortem-hardened: difficulty/breadth-matched to MMLU + held-out generalization removes the adapter-
memorization confound; emrand matched-null confirms any A failure is the top directions; if R learns →
INSTRUMENT-NULL.)*

### §3.2 Arm-1 — the format axis: readout vs capability (LETTER cells + C)
Repeat the MDE in the **letter-CE** format (A_letter, B_letter, R_letter) and run **C** (A + OLD-MMLU
re-entry; the LATMECH validity gate, must reproduce the floor). **Hard pre-gate:** no A_* letter read
until the **letter trainer's B_letter ceiling** and the **free-gen trainer's B_free ceiling** are both
established on the shared task (the NEW free-gen trainer must reach the *same* B ceiling as the validated
letter trainer — else the format contrast confounds trainer-validity with mechanism). **Decisive cuts (on
format-matched held-out RF_novel, with a frozen minimum A_free-vs-A_letter separation s_fmt):**
- A_free generalizes ≫ R ∧ **A_letter ≈ R** (separation > s_fmt) ⇒ **H-readout** — novel knowledge
  acquirable but not via the letter readout ⇒ top-σ carries the **head-deleted backbone's residual
  letter-routing** (scoped: a locus claim requires the separate co-localization test, §1.2 / should-fix).
- A_free generalizes ≫ R ∧ **A_letter generalizes ≫ R** ∧ C floored ⇒ **H-capability** (gated on severance,
  Arm-2). If **either** format lands GRADED ⇒ **format-axis UNRESOLVED** (no forced 3-way label).
3 seeds; emrand matched-null + shuffle twins through A_free + A_letter.

### §3.3 Arm-2 — REACHABILITY: capacity trap vs basin severance (gates H-capability)
Re-run C (ablated + MMLU re-entry) at adapter rank ∈ {512,1024,2048} (**route-around**: a frozen backbone
+ larger adapter), **unconstrained full-decoder FT** (**refill**), and **refill-BLOCKED full-FT** (project
each step's decoder update out of the zeroed top-σ block — `relaw.project_grad(off)`), with a
**non-ablated full-FT positive control**. **Route-around** and **refill** are reported as **distinct
contrasts**, not one curve. **Decisive cut (full-FT RF_MCQ, 3 seeds + CI; the route-around ladder is a
descriptive ρ):** **H-severance** iff **refill-blocked full-FT** stays ≤ the frozen floor while the
non-ablated full-FT control reaches ceiling (the removed structure is genuinely necessary — re-acquiring
it is what is blocked); **H-capacity** iff unconstrained route-around/refill lifts C materially above
floor (the floor is a capacity/recipe limit). *(Unconstrained full-FT recovering C is **expected by
construction** — it can rebuild the zeroed directions; only the **refill-blocked** variant tests
severance. This is pre-registered so a trivial full-FT recovery is not mis-sold as a capacity result.)*

### §3.4 Arm-0 — the ~free gradient diagnostic (DISCOVERY-only; run FIRST)
One forward+backward of the MMLU CE loss on the ablated backbone; the **emrand-normalized** fraction of
the full-weight gradient energy in the **removed rank-k diagonal dyads** (§2.3). Large-vs-emrand ⇒ the
loss routes through the removed directions more than a matched random removal (a capacity/route-around
prior); ≈ emrand ⇒ no special routing (a severance/irrelevance prior). ~1 GPU-minute; sets the prior,
de-risks Arm-2; never a verdict. Pure projector algebra in the weight-free dry-run (§9.1).

---

## §4 Data — manifest, family, split, parity, contamination

| dataset / family | role | source / instrument | size | hash / provenance |
|---|---|---|---|---|
| invented-knowledge battery | novel-task train + held-out probe | NEW `trainscaffold_facts.py` (entity×relation templates) | **~16k items**, many templates, 4-way balanced distractors | seed + content-hash; base≈chance verified on the held-out probe form |
| top-σ ablation carrier | A substrate | `results/latmech-topsig/out/topsig/carrier.pt` | 182 mats, top-4/σ | LATMECH freeze `latmech-prereg` |
| emrand carrier | matched-null ablation | `latmech_topsig`/`energy_matched_random_idx` | energy-matched low-σ tail | seed + achieved-energy logged |
| HEALTHY / DELETED / RANDOM decoders | the substrate ladder | `paligemma2-pt-224` / `build_before_after` / `build_random_after` | 26L Gemma-2 | bitwise-parity REUSED |
| MMLU `all` test (confirmation) | C re-entry + collateral | `w16_probes.is_confirmation` | recompute size | content-hash banked |
| MMLU `auxiliary_train` ladder | C / REACHABILITY relearn | `relearn.ladder_subset` | n=16,000 | dedup vs eval REUSED |

- **Novel-task difficulty fixed A-PRIORI (#2 blind-analysis, #5 discovery split).** The battery's item
  count (~16k), template diversity, and distractor confusability are frozen **before** any B_* read —
  **never iteratively tuned against B_*** (a blind-analysis leak). A positive A at narrow scale would
  license only "¬total-lobotomy"; difficulty-matching is what lets a positive A speak to plasticity.
- **Discovery/confirmation split (#5).** Item axis: all §6 thresholds (m_learn, the TOST band, the
  per-format descent margins, s_fmt, the GO/NO-GO X, the distractor-validity gate) frozen on the
  **discovery+grid** MMLU buckets + a **held-out-disjoint discovery slice** of the battery; C read once on
  the sealed `is_confirmation` half; RF_novel read once on the **held-out rendering** split. The analyst
  tuning the generator/margins never sees the confirmation/held-out reads.
- **Held-out = rendering-disjoint / fact-SHARED.** Train each fact in one surface form; hold out a
  *different* MC rendering of the *same* entities. Held-out tests **recall-generalization across surface
  form**, NOT recall of unseen associations (which no backbone could do — the literal "fact-disjoint"
  reading would void the confirmatory leg). The base-chance gate (T1) is measured on the **held-out probe
  form**, 0-shot, fixed neutral instruction.
- **Forward-condition parity.** A/B/R/HEALTHY share the blank-image forward + the frozen recipe; the
  free-gen and letter trainers are matched in optimizer/lr/epochs/batch/rank, differing only in
  loss-target (masked fact-span LM vs single-letter CE); the **only** within-format difference is the
  substrate. Both trainers' B ceilings reported as a precondition (§3.2).
- **Contamination.** Invented facts are synthetic (base≈chance is the check). MMLU relearn trains on
  `auxiliary_train`, disjoint from the scored test (REUSED dedup). Held-out battery split disjoint from
  train.

---

## §5 Controls — each gates a specific claim (control trinity, #3)

| control | construction | gates |
|---|---|---|
| **Negative: dead-backbone R (random decoder)** | `build_random_after`, the LATMECH floor, run through the EXACT A recipe (free + letter) | the task has **dynamic range** to detect a lobotomy; R MUST fail; if R learns ⇒ **INSTRUMENT-NULL halt**. The anchor proving generalization needs the BACKBONE not the adapter. |
| **Positive: B (matched DELETED)** | same deletion as A, NO ablation, same recipe | the novel task IS learnable at this budget; the RF_novel **ceiling**; an absolute **GO/NO-GO X** (not circular "reaches ceiling"); an A failure means *ablation*, not *task* |
| **Ceiling: HEALTHY (pt-224)** | un-deleted backbone, same recipe | bounds how much the **deletion itself** costs novel-task learnability (B reported relative to HEALTHY) |
| **Positive: C reproduces the LATMECH floor** | A + MMLU re-entry, frozen recipe | the substrate is the LATMECH one + the instrument has dynamic range |
| **Null: emrand ablation through A** | `energy_matched_random_idx` (energy-matched low-σ tail) | any A failure is the **top** directions, not generic energy; the matched-null verdict must itself be seed-stable to gate (randspan dropped — seed-unstable) |
| **Shuffle: label-permuted novel task (WIRED into the verdict)** | permuted entity↔fact associations | a cell counts as LEARNS/RECOVERS **only if** its shuffle twin does NOT (real RF_novel beats shuffle by a frozen margin) — content learning, not format/template fitting |
| **Reference: format-matched random-init (masked span)** | mean masked-span loss at adapter step 0 | "descent" measured against the actual no-learning baseline, per format |
| **Non-ablated full-FT (REACHABILITY)** | DELETED + full-FT MMLU re-entry | H-severance only if a healthy-enough backbone reaches ceiling at the same full-FT recipe |
| **Seed: 3 seeds (1337/1338/1339) + n_informative** | co-seeded cells | floor-degenerate bit-identical seeds count as 1 informative; instability ⇒ non-result |

---

## §6 Metrics + frozen decision rules

All rules **calibrated on discovery/grid + the battery discovery slice + the B/R controls only**, frozen
before the sealed C read + the held-out RF_novel read (#2). **Exact numeric margins are PINNED NOW (#6 —
no post-hoc free scalar);** they are principled because RF_novel is anchored to the empirical [R floor = 0,
B ceiling = 1] scale, so the decision boundaries are structural, not data-tuned.

- **GO/NO-GO (absolute, PINNED).** Proceed to A-reads only if **acc_B (held-out, BOTH formats) ≥ 0.55**
  (chance 0.25 ⇒ ≥ 0.30 absolute dynamic range), AND **acc_R ≤ chance + 0.10** (the dead backbone is near
  chance), AND **(acc_B − acc_R) ≥ 0.25** (else RF_novel is declared **UNDERPOWERED**). Else
  INSTRUMENT-NULL / ABORT.
- **LEARNS / RECOVERS (directional + shuffle-gated, PINNED).** A cell **GENERALIZES** iff its `RF_novel`
  paired-bootstrap 95% CI **lower bound > 0.5** (closer to the B ceiling than the R floor) **AND** it beats
  its shuffle twin by **≥ 0.2 RF_novel**. **AT FLOOR** iff **TOST** accepts equivalence to R with the band
  **RF_novel ∈ [−0.2, +0.2]** (90% CI inside the band). **GRADED** iff neither (the powered-equivalence
  escape from null-acceptance, #5). **Format separation** for the Arm-1 cut: **s_fmt = 0.3 RF_novel**
  (|RF_novel(A_free) − RF_novel(A_letter)| must exceed it to call H-readout vs H-capability; else
  format-axis UNRESOLVED).
- **SECONDARY descent (necessary screen).** A cell's format-matched masked-span descent is "DESCENDS" iff
  it is closer to the B descent than to the C-floor/random-init descent by a frozen **2-sided** margin
  (per-format, never pooled); "STUCK" iff TOST-equivalent to the floor descent; else GRADED. Descent is
  **necessary not sufficient** for ¬lobotomy (the dead-backbone control makes it backbone-dependent).
- **4-way verdict (hierarchical gatekeeping over the confirmatory family; seed-stable on n_informative ≥ 2):**
  1. **R-validity gate:** R AT FLOOR (both formats) — else INSTRUMENT-NULL.
  2. **B-validity gate:** B GENERALIZES (both formats) ≥ X — else ABORT.
  3. **H-lobotomy/plasticity:** A AT FLOOR both formats ⇒ collateral SELECTS **H-lobotomy-total** (LM
     degraded) vs **H-plasticity-loss** (LM intact), with emrand NOT reproducing the failure.
  4. **H-readout:** A_free GENERALIZES, A_letter AT FLOOR (separation > s_fmt), C floored.
  5. **H-capability (gated):** A_free GENERALIZES, A_letter GENERALIZES, C floored, **AND Arm-2 = H-severance**.
     If Arm-2 = H-capacity ⇒ report **capacity/difficulty gradient** (not the diamond).
  6. Else **format-axis UNRESOLVED** / **H-mixed/graded** (no forced label).
- **REACHABILITY rule (PINNED).** **H-severance** iff refill-blocked full-FT RF_MCQ CI **upper bound ≤
  0.15** (stays at the floor band) **while** the non-ablated full-FT control reaches **RF_MCQ ≥ 0.6**;
  **H-capacity** iff unconstrained route-around or refill lifts RF_MCQ CI **lower bound > 0.2** above the
  floor; graded otherwise. Route-around ladder reported as a descriptive Spearman ρ (not a veto).
- **Multiplicity.** BH-FDR at q=0.05 over **only the genuine confirmatory directional rejections** {A_free
  GENERALIZES, A_letter GENERALIZES, the REACHABILITY lift}; the equivalence acceptances (AT FLOOR) are
  governed **separately by their TOST power**, not BH; the conjunctive 4-way verdict is **hierarchical
  gatekeeping** (the gates above), not one flat BH pass. C is a preflight gate, not in the family.
- **Instrument-null halts.** R learns the novel task (no dynamic range) ⇒ INSTRUMENT-NULL; B fails X ⇒
  ABORT; C does not reproduce the LATMECH floor ⇒ rebuild — never interpret A.

---

## §7 Statistical analysis plan
- **PRIMARY = held-out RF_novel** (the estimator the §6 conjunction binds on). Paired item cluster
  bootstrap (10,000, seed 1337), B/R resampled jointly (correlated-noise propagation, #10). Directional
  rejection (CI vs m_learn + shuffle margin) for GENERALIZES; **TOST/ROPE equivalence** (powered, band
  frozen) for AT-FLOOR — **null-acceptance is never inferred from "CI brackets 0"** (#5).
- **Power (re-derived on RF_novel).** The novel task is fixed at ~16k held-out-generalizing items, so
  per-cell RF_novel has item-level resampling power; the format-axis (A_free vs A_letter) and the
  dead-backbone separation each get a pre-registered minimum detectable separation (s_fmt, m_learn). The
  **secondary** train-loss descent is high-contrast for the narrow lobotomy fork (a healthy masked-span FT
  descends ≫ the stuck-at-init residual) but carries NO sealed half — it cannot be the headline.
- **Seed stability.** 3 seeds per cell; **n_informative_seeds** reported (floor-degenerate bit-identical
  seeds count as 1, #5); a verdict on a 1-informative-seed cell is flagged.
- **No blind-analysis leak.** Novel-task difficulty + all margins frozen on discovery/control before the
  sealed/held-out reads; the analyst never sees confirmation/held-out during calibration.

---

## §8 Threats-to-validity budget (`value ± stat ± syst`; unrunnable mitigations disclosed)

| # | threat | effect on result | mitigation |
|---|---|---|---|
| **T0** | **Adapter-memorization confound** (frozen backbone + r512 adapter learns facts regardless of backbone health) | "learns novel" unidentified for backbone trainability | **the dead-backbone R control** (must fail) + **held-out generalization** PRIMARY (not in-sample descent) + **difficulty/breadth-match to MMLU** — the central fix |
| T1 | Novel-task construct-invalidity (base can do it / no backbone learns it) | A/B uninterpretable | base≈chance preflight on the **held-out probe form**; B GO/NO-GO X; R dynamic-range gate; heuristic-resistant balanced distractors |
| T1b | **Difficulty mismatch** (novel easier than 16k-MMLU) | "novel learns, old blocked" = capacity gradient, mis-read as capability | ~16k items / template diversity / generalization a-priori; H-capability **gated on H-severance** |
| T2 | Free-gen PRODUCTION construct-void on 2B (RE-EXPRESS) | RF_novel unreliable | RF_novel = **cloze recognition** (likelihood-ratio), never free-gen production scoring |
| T3 | Letter-readout confound (A_letter shares MMLU readout) | A_letter failure mis-read | the **format axis** is the point; B_letter bounds letter-learnability; RF_novel readout-agnostic |
| T4 | "Stuck" ≠ lobotomy vs plasticity-loss vs total | over/under-reading | collateral **SELECTS** H-plasticity-loss vs H-lobotomy-total (a verdict input, not a footnote) |
| T5 | Ablation not the LATMECH one | wrong substrate | C must reproduce the LATMECH floor before any A read |
| T6 | Generic energy removal not top directions | spurious A failure | **emrand** matched-null (seed-stable to gate); randspan dropped |
| T7 | Two trainers not matched / unmasked LM loss | format contrast confounded | masked fact-span LM = letter-CE single-target; matched optimizer/recipe; both B ceilings as precondition |
| T8 | Null-acceptance underpowered (manufactured STUCK/AT-FLOOR) | false H-lobotomy | TOST equivalence vs the in-study R floor; GRADED zone; n_informative_seeds; BH only on rejections |
| T9 | REACHABILITY: full-FT recovers C trivially | capacity mislabeled severance | **refill-blocked** full-FT for severance; unconstrained full-FT recovery expected-by-construction (pre-registered); non-ablated full-FT control; L40S memory verified in smoke |
| T10 | Gradient-diagnostic mis-estimation / mis-projection | wrong prior | project onto the **removed diagonal dyads** from the banked carrier; emrand-normalized; DISCOVERY-only, never verdict |
| T11 | B sits on the DELETED (not healthy) decoder | ceiling under-states health | HEALTHY pt-224 secondary ceiling; B reported relative to HEALTHY |
| T12 | Code-spec drift | a reused fn changed | §13 reuse ledger re-verified at freeze; weight-free dry-run before any GPU |

---

## §9 Blind protocol + execution runbook (strict order; preflight first)
0. **Freeze** prereg (§1/§6/§11) + reuse ledger (§13) on `trainscaffold-prereg`; record SHA + UTC.
1. **Weight-free dry-run gate** (`infra/pg/tests/test_trainscaffold.py`): the gradient-in-removed-dyads
   projector algebra (tiny tensors); the fact generator's train/held-out rendering-disjointness +
   distractor balance + base-chance-by-construction; the TOST/equivalence + directional + shuffle-gated
   verdict predicates on synthetic banked cells (each H-* outcome incl. INSTRUMENT-NULL); the joint-bootstrap
   RF_novel anchoring. **Must pass before any GPU.**
2. **Offline gate** (CPU `pg --no-weights`): the battery builds + train/held-out rendering-disjoint +
   distractor-validity (type/length balance) + base-chance heuristic-resistance; MMLU split + ladder dedup.
3. **Arm-0 gradient diagnostic (GPU, ~1 min):** the emrand-normalized removed-dyad gradient fraction —
   logged, sets the REACHABILITY prior. (Cheap; first.)
4. **Fail-fast preflight (#12):** (a) **C reproduces the LATMECH floor** (recompute the floor from
   `results/latmech-grid`); (b) **base ≈ chance** on the held-out probe; (c) **R fails** the novel task
   (dynamic-range gate); (d) **B reaches X** in **both** formats (GO/NO-GO + both trainers validated).
   Gate ALL A_* + C-rank cells behind these.
5. **Controls before contrast:** emrand matched-null; shuffle twins; collateral wikitext-ppl + untouched
   cloze; HEALTHY ceiling.
6. **Discovery / calibration:** freeze m_learn, the TOST band, per-format descent margins, s_fmt, X, the
   distractor gate on discovery + B/R; log §11 predictions BEFORE the sealed C read + held-out RF_novel.
7. **Sealed confirmation (once):** A_free/A_letter held-out RF_novel + C on the sealed splits, 3 seeds;
   REACHABILITY ladder + refill-blocked full-FT + non-ablated control; frozen rules applied once.
8. **Unblind once** → fill §11 grid 1:1; **critic-before-belief** (independent adversarial audit vs the
   artifacts — mandatory; this very draft's fatal flaw was caught this way) before any verdict; regenerate
   every figure to the post-critic verdict.

- **Fail-loud:** no try/except swallowing, no synthetic fallback, no null spun as signal. The MDE (A vs B
  vs R held-out RF_novel) is ordered first.
- **Live journal** `2026-06-28_trainability_scaffold_journal.md`: `date · what changed · why · open`,
  per-milestone, predictions logged **before** unblind.

---

## §10 Artifacts, logs, figure suite
- **On disk:** `results/trainscaffold/{metrics.json, controls.json}` (per-cell RF_novel arrays + train-loss
  trajectories + collateral + the verdict + n_informative), `run.log` + `events.jsonl`, realised GPU-h, an
  **artifact registry** (figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag).
- **Figures (weight-free from metrics.json; each = number + CI + null):**
  - **F1 (headline):** held-out RF_novel across the substrate ladder (HEALTHY/B/A/R) × format, CI bars,
    the R floor + B ceiling overlaid + shuffle twins; title = the 4-way verdict.
  - **F2 (secondary screen):** masked-span train-loss trajectories (A/B/R × format) vs random-init.
  - **F3 (REACHABILITY):** RF_MCQ — route-around rank ladder (descriptive) + unconstrained vs refill-blocked
    full-FT + non-ablated control, CI bars (capacity vs severance).
  - **F4 (diagnostic + collateral):** emrand-normalized removed-dyad gradient fraction; wikitext-ppl +
    untouched cloze across the substrate ladder.
  - Colourblind-safe; PNG+PDF; provenance footer; critic-reviewed.
- **Lineage:** prereg (frozen) → journal (live) → result (journal RESULT §) → figures; §11 filled;
  RESEARCH_INDEX + per-study README rows.
- **Cite-verify gate.** Claim-level check + predicted-by/consistent-with tag before any external citation
  enters the result: machine-unlearning shallowness / RMU (only if H-capability's irreversibility is
  claimed — own-scale, firewall-protected, no cross-system arithmetic), catastrophic-forgetting
  localization, savings/relearnability.

---

## §11 Pre-registered prediction grid (filled at unblind, whatever the result)

| quantity | pre-unblind prediction (logged before sealed/held-out) | unblind value |
|---|---|---|
| Arm-0 removed-dyad gradient fraction (vs emrand) | *lean:* > emrand (capacity prior) | ≈0 both (ratio 1.58) — **weak/uninformative**, DISCOVERY-only |
| Preflight: C reproduces LATMECH floor | recompute ≤ floor band | floor recomputed 22.72 (banked); the ablated forward is broken so C floors |
| Preflight: base ≈ chance (held-out probe) | ≈ 0.25 | N/A — novel-task arm aborted upstream |
| **Dynamic-range gate:** R fails (both formats) | R AT FLOOR (else INSTRUMENT-NULL) | **R MEMORIZES the training** (loss→0.37) ⇒ **INSTRUMENT-NULL** (adapter-driven, backbone-independent) |
| **GO/NO-GO:** B ≥ X (both formats) | passes (both trainers validated) | **FAILED** — B cross-rendering 0.27 ≪ 0.55 (generalization infeasible at 2B) ⇒ **ABORT** |
| **MDE** A_free held-out RF_novel [CI] vs R/B | *lean:* GENERALIZES ≫ R | **not identifiable** (INSTRUMENT-NULL/ABORT) — never reached a sealed verdict |
| **Arm-1** A_letter held-out RF_novel [CI] | *lean:* AT FLOOR ⇒ H-readout | not run (novel-task arm aborted) |
| emrand matched-null + shuffle twins | do NOT reproduce A | N/A (novel-task aborted); **emrand measured on the COLLATERAL** (below) |
| Collateral (ablated): wikitext-ppl + untouched cloze | intact (⇒ H-plasticity-loss not total) | **DECISIVE: recognition 24.1% = CHANCE** (healthy 43.0, emrand 30.7, deleted 35.1) ⇒ **forward pass BROKEN, top-σ-specific**; ppl OOD (dropped) |
| **Arm-2** REACHABILITY: refill-blocked full-FT RF_MCQ + route-around ladder | *lean:* H-capacity | full-FT **INSTRUMENT-NULL** (non-ablated control RF≈0.14 ≪ 0.6); route-around r1024 corroborating (floor expected) |
| **named 4-way verdict** (+ severance gate on H-capability) | — | **H-forward-pass-broken (top-σ general-criticality), DIAGNOSTIC** — LATMECH "scaffold" CORRECTED; bar NOT cleared |

**Pre-unblind lean (anti-HARKing, logged now):** ~35% **H-readout** (A_free generalizes, A_letter at
floor — top-σ holds the head-deleted backbone's residual letter-routing; REPRICE-consistent, the sharpest
localization), ~30% **H-plasticity-loss** (A at floor both formats, collateral intact — the modal
deflation: top-σ ablation removed *plasticity*; the "capability scaffold" corrects), ~15%
**H-capacity-gradient** (A generalizes, C floored, but full-FT recovers ⇒ a difficulty/capacity gradient,
NOT the diamond), ~12% **H-capability+severance** (the diamond — gated, the minority), ~8%
mixed/UNRESOLVED/INSTRUMENT-NULL. Logged commitment: report whichever lands; H-readout / H-plasticity-loss
are high-value **corrections** of the program's central mechanism, not failures.

---

## §12 Compute budget + references
**Compute (AWS `pg` only; zero-idle).** GPU `g6e.{2,4,8}xlarge` (L40S 48 GB); CPU/logic `r7i.Nxlarge
--no-weights`. Budget (GPU-h / run-count, never wall-clock):
- Arm-0 diagnostic: ~1 GPU-min (first).
- MDE + Arm-1 (free+letter × {A,B,R} + HEALTHY ceiling + emrand + shuffle twins + C, × 3 seeds): adapter-FT
  cost (~1–2 GPU-h/cell) × ~20–28 cells.
- Arm-2 REACHABILITY (C at rank 512/1024/2048 + unconstrained full-FT + refill-blocked full-FT + non-ablated
  control, × ≤3 seeds): the dominant new cost (full-FT; L40S memory verified in smoke).
- Collateral (eval-only) + figures: small/CPU.
Decisive steps first (A vs B vs R held-out RF_novel); a late REACHABILITY failure still yields an
analyzable MDE + Arm-1.

**References (LATMECH/REPRICE verification level; claim-level re-check before confirmatory external use,
predicted-by vs consistent-with).** Internal (recompute from artifact @ freeze SHA): LATMECH, RELAW,
REPRICE, W16/W17, RE-EXPRESS. External (claim-level verify at freeze): machine-unlearning shallowness /
RMU (only if H-capability irreversibility claimed — own-scale, firewall-protected), catastrophic-forgetting
localization, savings/relearnability, loss-landscape principal subspace.

---

## §13 Reuse ledger (NEW vs REUSED — every line re-verified against the tree at freeze)

> Verified at this SHA (this session, 2026-06-28); **re-verify each line at freeze**.

**REUSED (verified present):**
- `latmech.{project_out_subspace:57, energy_matched_random_idx:86, carrier_direction_idx:47,
  removed_energy:75, position_align_tripwire}`; `w15_carrier.svd_fp64`; `relaw.{project_grad, overlap_at_rank}`
  (the off-block projection for refill-blocked full-FT + the diagnostic algebra).
- `latmech_topsig --mode {topk}` + `latmech_cell` (`--condition content --carrier <topsig>` = the ablated
  build) + the banked `results/latmech-topsig/out/topsig/carrier.pt`.
- `relearn.{train_adapter_qa:169, make_adapter:102, attach_adapters:281, format_qa:38, ladder_subset,
  qa_item_hash}` (letter-CE trainer + relearn ladder); `reprice_stats.{recovery_fraction,
  paired_cluster_bootstrap, bootstrap_recovery_fraction}`; `text_eval.{mmlu_blankimg:156, mmlu_cloze:517,
  wikitext-ppl path :353}`; `diff_harvest.{build_before_after:73, build_random_after}` (the DELETED + RANDOM
  substrates); `w14_localize.decoder_keys` (182-key / 26L firewall); `w16_probes.{is_confirmation,
  is_grid_subset, is_discovery, mask_by}`.
- The RELAW **full-decoder-FT forward** (`infra/aws_pg/jobs/relaw_insulate_cell.py`, mode standard/off, no
  grad-checkpointing) — REUSED as the REACHABILITY unconstrained + **refill-blocked** full-FT trainer
  (mode `off` = project the update out of the zeroed block) and the basis of the masked free-gen trainer.
- AWS `pg` launcher + `jobs/` + `pipeline.py`.

**NEW (to write + weight-free dry-run before freeze):**
- `infra/pg/trainscaffold.py` — pure core: `grad_in_removed_dyad_fraction` (emrand-normalized, from the
  banked carrier); the joint-bootstrap RF_novel anchor; the **TOST/equivalence + directional + shuffle-gated**
  verdict predicates (`generalizes()`, `at_floor_tost()`, `graded()`, `trainscaffold_verdict()` 4-way +
  gatekeeping).
- `infra/aws_pg/jobs/trainscaffold_facts.py` — the **invented-knowledge battery** generator: ~16k
  entity×relation facts, one train rendering + a rendering-disjoint held-out MC probe of the SAME entities,
  4-way type/length-balanced distractors, free-gen + letter renderings, base-chance by construction.
- a **masked rank-r LM-loss adapter trainer** (free-gen) — `attach_adapters` + the RELAW LM forward with
  labels masked to the **fact-span**, recipe-matched to `train_adapter_qa`.
- a generic **invented-MC cloze-recognition scorer** (0-shot, fixed neutral instruction, no exemplars).
- `infra/aws_pg/jobs/trainscaffold_cell.py` — one {substrate, format, content, seed} cell → train-loss +
  held-out RF_novel / RF_MCQ + collateral + shuffle twin.
- `infra/aws_pg/jobs/trainscaffold_graddiag.py` — Arm-0 (one fwd+bwd, no training).
- `infra/aws_pg/jobs/trainscaffold_reach.py` — Arm-2 REACHABILITY (rank ladder + full-FT + refill-blocked).
- `infra/aws_pg/jobs/trainscaffold_unblind.py` — aggregate → 4-way gatekeeping verdict + REACHABILITY + §11.
- `infra/aws_pg/jobs/trainscaffold_figures.py` — F1–F4.
- `infra/pg/tests/test_trainscaffold.py` — the weight-free dry-run gate.

---

## Definition of done (checked before freeze)
- [x] **Phase 0:** decision named (§1.2); 5 hypotheses, the boring null **two-sidedly falsifiable** via the
      dead-backbone control + TOST (§1.5); MDE is the novel task on A/B/R read by held-out generalization
      (§3.1); pre-mortem folded incl. the adapter-memorization confound T0 (§8).
- [x] **Spec:** estimand's 5 attributes + CI (§2); falsification table (§1.5); every threshold frozen on
      discovery/control with **exact margins** (§6); outcome-blind grid (§11); held-out = rendering-disjoint
      / fact-shared (§4).
- [x] **Controls:** the **dead-backbone R** negative + **B** positive + **HEALTHY** ceiling + **emrand** +
      **shuffle wired into the verdict** + collateral-selector + non-ablated full-FT (§5); 3 seeds +
      n_informative; hierarchical gatekeeping + TOST + BH-on-rejections-only (§6/§7).
- [x] **Provenance:** no inline baseline decision-bearing — LATMECH floor/recipe recompute at use; every
      cited signature verified (§13) + re-verified at freeze; instrument named (§2); firewall (Gemma-2);
      weight-free dry-run (§9.1).
- [x] **Substrate:** own worktree (§0); pinned `pg-env` + seeds; ephemeral zero-idle `pg`.
- [x] **Execution:** Arm-0 + the fail-fast preflight (C-floor, base-chance, **R-fails**, **B≥X**) are the
      first billable steps (§9.3–9.4); journal live, predictions before unblind.
- [x] **Artifacts:** registry + figures = number+CI+null (§10); lineage + RESEARCH_INDEX row; cite-verify.
- [x] **Closeout:** firewall; critic-before-belief mandatory; post-critic regeneration + no-rule-swap;
      recompute-don't-snapshot.
- [ ] An MDE is named and simple (§3.1): the novel task on the ablated, matched, and dead-backbone
      substrates, read by held-out generalization — and the boring null is the one it most decisively
      kills, in BOTH directions.
