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
