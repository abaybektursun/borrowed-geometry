# TRAINSCAFFOLD — live research journal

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
