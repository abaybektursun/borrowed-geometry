# TRAINSCAFFOLD — live research journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Lab-notebook for the trainability-scaffold study (prereg `2026-06-28_trainability_scaffold_prereg.md`).
Format per entry: `date · what changed · why · what's now open`. Predictions logged BEFORE any unblind.
Append at every milestone; never backfill in batch.

---

### 2026-06-28 · authored + adversarial-review-hardened + FROZEN · why · open

- **Question:** is the LATMECH top-σ "re-learnability scaffold" a capability-specific re-entry operator,
  or did the ablation break general plasticity? (LATMECH/RELAW measured only re-entry of the *deleted*
  capability — floors under both readings.)
- **5-reviewer adversarial workflow caught a FATAL identification flaw in the first draft** (reported in
  full, a win of the process): the backbone is FROZEN; only a rank-512 adapter (~83M params over 182
  matrices) trains — so "learns the novel task" is dominated by **adapter memorization**, not backbone
  trainability. "A_free descends ⇒ ¬H-lobotomy" was UNIDENTIFIED, and every STUCK/AT-FLOOR leg was an
  underpowered null-acceptance at n_seed=3. All 5 reviewers converged (no contradictions).
- **Folded all 13 must-fix:** held-out **generalization** RF_novel PRIMARY (train-loss demoted to a
  necessary-not-sufficient screen); a **dead-backbone R** (random-decoder) negative control that MUST fail
  (else INSTRUMENT-NULL — the anchor proving generalization needs the BACKBONE not the adapter);
  **MMLU-difficulty-matched** novel task (~16k items, diverse, held-out = rendering-disjoint/fact-shared);
  **masked** free-gen LM loss (fact-span only, = letter-CE target); **TOST/equivalence** for the null legs
  + n_informative_seeds; **refill-blocked full-FT** for severance (unconstrained full-FT recovery is
  expected-by-construction); H-capability **gated on H-severance**; emrand (not seed-unstable randspan) as
  the matched null; shuffle **wired into** the verdict; HEALTHY ceiling; **pinned margins** (m_learn=0.5,
  TOST ±0.2, s_fmt=0.3, GO/NO-GO acc_B≥0.55, R floor ≤chance+0.10, severance RF_MCQ≤0.15).
- **4-substrate ladder:** HEALTHY (pt) · B (DELETED, matched +control) · A (ABLATED) · R (RANDOM, dead −anchor).
- Reuse ledger re-verified at freeze: `build_random_after:237`, `relaw.project_grad:121`, the RELAW LM
  forward (`relaw_insulate_cell.py:131`), `text_eval.clean_text_perplexity:344`, the LATMECH ablation +
  carrier, relearn/eval spine — all present. FROZEN `trainscaffold-prereg`.

**Pre-unblind predictions (logged NOW, before any contrast — §11):** ~35% H-readout, ~30%
H-plasticity-loss, ~15% H-capacity-gradient, ~12% H-capability+severance (the gated diamond), ~8%
mixed/UNRESOLVED/INSTRUMENT-NULL. No branch clears predictive∧novel∧practical (a hypothesis-scrutiny/gating
study); H-readout / H-plasticity-loss are high-value *corrections* of the program's central mechanism.
- Open: implement (core + facts gen + masked LM trainer + jobs + tests) → validate (dry-run + offline +
  critic) → execute (Arm-0 → preflight: C-floor + base-chance + R-fails + B≥X → MDE → Arm-1 → Arm-2).

### 2026-06-28 · implemented + validated + execution underway · why · open

- **Implemented** 11 NEW files (all py_compile): `trainscaffold.py` (grad-in-removed-dyad fraction +
  joint-bootstrap RF_novel + the TOST/directional/shuffle-gated 4-way gatekeeping verdict), the
  invented-knowledge battery generator (~16k facts, rendering-disjoint/fact-shared, balanced distractors),
  the masked rank-r LM-loss trainer + the readout-agnostic cloze recognition scorer, the cell / graddiag /
  reach (refill-blocked full-FT) / unblind / figures / drytest / offline jobs.
- **Validation GREEN** (remote pg CPU): weight-free dry-run **18 tests pass**; offline gate — 16k battery
  builds + passes structural validity, MMLU split (disc 6589 / conf 7453, disjoint + dedup), and the
  **end-to-end RF_novel + 4-way verdict pipeline on planted cells** (GENERALIZES→H-capability,
  AT_FLOOR→H-plasticity-loss, GO/NO-GO pass).
- **GPU cell smoke (exit=0):** the full cell path runs end-to-end (ablated substrate build → masked-LM
  train → cloze recognition; no boundary-assert, no OOM). At tiny scale (25 steps, lr 5e-6) nothing
  learned (expected). Fixed a graddiag device bug (carrier loads CPU, grad on cuda).
- **Recipe calibration RUNNING** (the §9.6 step, on the B/R controls before any sealed read): B_free
  (matched DELETED +control, must reach the GO/NO-GO acc_B≥0.55) + R_free (dead-backbone −anchor, must
  floor acc_R≤0.35) at lr 5e-5 / 3 epochs (the frozen MMLU lr 5e-6 is too weak for novel-FACT acquisition;
  a stronger fact-learning recipe is calibrated on B/R, free=letter matched). The B−R gap IS the reviewer's
  central test — does novel-knowledge acquisition require the BACKBONE (B≫R) or just the adapter (B≈R ⇒
  INSTRUMENT-NULL / harder task). Decides the recipe + dynamic range before the MDE.
- Open: read calibration → freeze recipe → MDE (A_free/HEALTHY_free + shuffle) → Arm-1 → Arm-2 → unblind.

### 2026-06-28 · CALIBRATION → novel-task arm hits its pre-registered INSTRUMENT-NULL/ABORT gate · why · open

The §9.6 calibration (on the B/R controls, pre-sealed) **decisively shows the novel-task TRAINABILITY arm
is not identifiable at 2B — by EITHER route**, exactly as the §6 gates were designed to catch:
- **Same-rendering recall is adapter-driven, backbone-independent (the reviewer's T0 confound, fatal):**
  the rank-512 adapter fits the training facts REGARDLESS of backbone — R (random decoder) train-loss
  **24.96 → 0.37**, even LOWER than B (deleted) at 1.78. A learning mechanism with this much capacity
  memorizes arbitrary facts on a garbage backbone, so "A learns the novel task" carries no backbone
  signal ⇒ **INSTRUMENT-NULL** (§6: R learns ⇒ no dynamic range).
- **Cross-rendering generalization is infeasible (no ceiling):** at the strong recipe (lr 2e-4, 6 ep, 4k
  and 16k), B's train-loss descends (7.8→2.2) yet held-out cross-rendering recognition stays at **chance**
  (B 0.27, R 0.26). The matched backbone B fails GO/NO-GO (acc_B 0.27 ≪ 0.55) ⇒ **ABORT**. A 2B model +
  rank-512 adapter memorizes the training surface but does not bind arbitrary entity→object facts abstractly
  enough to recognize them through a different surface form.
- Arm-0 graddiag: removed-dyad gradient fraction ≈0 (carrier ≈ emrand, ratio 1.58) — a weak, uninformative
  prior (DISCOVERY-only); the MMLU gradient does not concentrate in the already-zeroed top-σ dyads.

**This is the instrument-validity discipline working: the pre-registered gates flagged the arm INVALID
before any sealed verdict.** It is also a genuine methodological finding — the reviewer's adapter-
memorization confound is empirically FATAL, and the proposed escape (held-out generalization) is infeasible
at this scale. **Any "can the ablated backbone learn a novel task" test is confounded by the learning
mechanism's own capacity** (adapter or full-FT fits arbitrary novel content regardless of backbone health).

**Pivot (within the frozen spec — Arm-2 was always part of it):** the mechanism question — is the top-σ
re-entry FLOOR a fundamental SEVERANCE or a recipe-CAPACITY limit? — is carried by **REACHABILITY**, which
has NO novel-task confound (it tests the ACTUAL deleted MMLU capability). The **refill-blocked full-FT**
(update projected off the removed top-σ block each step) is the clean severance test; unconstrained full-FT
recovery is expected-by-construction (pre-registered). Plus collateral (general-LM intact on the ablated
backbone). Launching REACHABILITY: route-around rank ladder (512/1024/2048; 512 banked) + refill vs
refill-blocked full-FT + non-ablated full-FT control.

### 2026-06-28 · DECISIVE: COLLATERAL → H-lobotomy-total; LATMECH "scaffold" CORRECTED · why · open

The collateral (general-LM integrity, eval-only, no training) **decisively answers the study's question**
— and it is the boring null, landing hard:
- **ablated (top-σ removed): wikitext ppl ≈ 9.5×10¹² ; MMLU cloze recognition = 24.1% (CHANCE).**
- healthy: wikitext ppl ≈ 1.0×10⁵ (OOD text-forward baseline) ; MMLU cloze = 43.0% (INTACT).
Two independent reads (catastrophic ppl + recognition collapsed to chance) ⇒ **the top-σ ablation TOTALLY
BREAKS the general forward pass.** ⇒ **H-lobotomy-total.**

**The LATMECH "top-σ scaffolds RE-LEARNABILITY" claim is CORRECTED (the creed's mandate — scrutinize the
elegant unification, and it broke):** ablating the top-4 σ-directions per matrix removes the *dominant*
singular structure (most of each matrix's Frobenius energy), which **lobotomizes the model generally** —
so MMLU re-entry floors as a *side effect of a broken model*, NOT because top-σ specifically scaffolds
re-acquisition of a capability. This also EXPLAINS LATMECH's own de-confound: randspan/emrand recovered
(RF 0.82/0.86) precisely because they remove non-critical energy and do NOT lobotomize; top-σ is special
because it is **critical to the general forward pass**, not because it is a re-learnability scaffold.

This reframes the program's one banked causal mechanism: the top-σ principal subspace's role is **general
(the model's dominant computation)**, not re-learnability-specific. The "scaffold" framing over-attributed
a general-criticality effect to a capability-specific one. **A clean correction of the central claim.**

- Corroboration in flight: route-around r1024 (does adding adapter capacity on top of a broken backbone
  recover MMLU? expected NO — the forward is garbage). The novel-task arm INSTRUMENT-NULL + the full-FT
  REACHABILITY instrument-null are *consistent with* a broken backbone (nothing learns through it).
- Open: r1024 corroboration → RESULT § + §11 grid + figures + RESEARCH_INDEX/README.

### 2026-06-28 · critic-before-belief → finding SHARPENED + the specificity control MEASURED · why · open

An independent adversarial critic audited the H-lobotomy-total claim and caught real over-reach (folded
in full — a win of the process): **(1)** drop ppl as evidence (the text-only forward is OOD — healthy ppl
1e5 ≈ uniform; the "1e12" magnitude is a broken harness; lead with the in-distribution CLOZE recognition);
**(2)** "totally breaks" → "collapses general recognition to chance" (one eval axis, relabel); **(3)** the
"removes most of the Frobenius energy" gloss is WRONG (emrand removes 73% of top-σ's energy and recovers —
direction-specific, NOT magnitude); **(4)** the top-σ SPECIFICITY was inferred, not measured — run the
prereg-§6-mandated **emrand collateral** (the creed warns against skipping the free control).

**The specificity control, MEASURED** (in-distribution blank-image cloze recognition, untouched subjects,
chance≈25, healthy=43.0, n=228):
- healthy **43.0** → deleted (matched +ctrl) **35.1** → emrand (matched-energy random) **30.7** → **top-σ
  ablated 24.1 (= CHANCE, z≈−0.3)**.
- **Only top-σ ablation drives general recognition to CHANCE.** emrand at MATCHED energy stays ABOVE chance
  (30.7) ⇒ the forward-pass collapse is **top-σ-direction-SPECIFIC, not generic energy removal** (and
  consistent with LATMECH's emrand re-entry recovery RF 0.86 — its forward still partially functions).
- It is **GRADED** (top-σ 24 < emrand 31 < deleted 35 < healthy 43), not a clean binary; the robust read is
  "only top-σ removal reaches chance." The deletion itself costs ~8 pts general recognition (43→35).

**CORRECTED verdict — H-forward-pass-broken (top-σ general-criticality), DIAGNOSTIC-grade:** ablating the
top-σ principal subspace **disproportionately breaks the model's GENERAL forward pass** (recognition →
chance, more than matched-energy random). LATMECH's "top-σ scaffolds **re-learnability**" is corrected: the
re-entry floor **coincides with a broken model** (a general-criticality side effect), it is NOT a
re-acquisition-specific scaffold. Plasticity-loss is ruled out (an intact-forward hypothesis, falsified by
recognition-at-chance). The novel-task INSTRUMENT-NULL + full-FT INSTRUMENT-NULL are consistent-with (the
collateral is eval-only / adapter-free → bypasses the T0 learning-mechanism confound that null'd them).

---

## RESULT (recompute from artifacts; recompute-don't-snapshot — §11 grid filled below)

**Named verdict: H-forward-pass-broken (top-σ general-criticality) — DIAGNOSTIC-grade; the predictive∧
novel∧practical bar is NOT cleared (pre-committed).** A correction of the program's central banked
mechanism (the creed's highest-leverage move) + a methodological lesson. Provenance: prereg frozen
`trainscaffold-prereg`; collateral `ts-collat-{ablated,emrand,deleted,healthy}`; novel-task calibration
`ts-cal*`; REACHABILITY `ts-reach-*`; Arm-0 `ts-graddiag2`; critic-audited (the ppl-overreach + the
unmeasured specificity control were caught and folded).

- **The headline correction.** Ablating the decoder top-σ principal subspace (top-4 σ-directions/matrix,
  the LATMECH ablation) collapses the model's GENERAL in-distribution recognition (untouched MMLU subjects,
  blank-image cloze) to **chance (24.1%, vs healthy 43.0%, z=4.35)** — and does so **disproportionately**:
  matched-energy random removal (emrand) leaves it at 30.7% (above chance). ⇒ **the top-σ principal
  subspace is disproportionately critical to the model's general computation.** LATMECH's "top-σ scaffolds
  RE-LEARNABILITY" over-attributed: the MMLU re-entry floor is **largely a broken-model side effect**, not
  a capability-re-acquisition-specific scaffold. (Caveat, honest: GRADED not binary; ppl is uninterpretable
  here, recognition carries the claim.)
- **The methodological finding (load-bearing for the field/program).** The pre-registered "can the ablated
  backbone LEARN a novel task" trainability test is **NOT IDENTIFIABLE at 2B** — a rank-512 adapter
  memorizes arbitrary facts **regardless of backbone health** (random-decoder train-loss → 0.37, lower than
  the matched control), and cross-rendering generalization is **infeasible** (the matched control floors at
  chance). The pre-registered §6 gates (R-learns ⇒ INSTRUMENT-NULL; B-fails-X ⇒ ABORT) fired correctly,
  pre-verdict. **Any "can it learn a novel task" probe of backbone plasticity is confounded by the learning
  mechanism's own capacity.** The full-FT severance instrument independently hit its positive-control gate
  (non-ablated full-FT recovered only RF≈0.14 ≪ 0.6). **The clean answer came from the EVAL-ONLY collateral
  — the one read that bypasses the learning-mechanism confound.**
- **Contribution (held to the bar honestly):** a DIAGNOSTIC correction of the top-σ "re-learnability
  scaffold" claim (→ general-criticality) + a transferable methodological lesson (trainability tests are
  defeated by adapter/FT capacity; eval-only probes are the identification-clean route). It does NOT clear
  predictive∧novel∧practical (the prereg pre-committed this; a hypothesis-scrutiny/gating study).
- **Not run / honestly scoped:** the 4-way novel-task verdict machinery (INSTRUMENT-NULL/ABORT, never
  reached a sealed verdict); the full-FT refill-blocked severance test (instrument under-powered); Arm-0
  graddiag was weak/uninformative (DISCOVERY-only).
- **Corroboration — LANDED (`ts-route-r1024`, exit=0):** the route-around test asked whether doubling the
  banked-512 adapter rank to **1024** lets a content-ablated backbone re-acquire MMLU. The rank-1024 adapter
  trains fine (final CE 1.378, 1.33B trainable params, removed_E 3726 ≈ emrand_E 3751) but **re-entry floors
  at chance** — MCQ **22.9**, cloze **26.6** (4-way chance ≈ 25). So 2× adapter capacity does **not** route
  around the broken backbone: consistent with the eval-only headline (a broken general forward pass, not a
  capacity-limited re-acquisition bottleneck). Corroborating, verdict-independent.
