# GATE-3 parallel-path — out-of-span adapter (RESEARCH_INDEX §5.4)

The program's remaining bar: a **measured practical win** from reuse. Cheap-backbone reuse is DEAD
(W13/GraftLM/W14/W15) and §5.2 reinforced it (the reuse-killing carrier structure is
generation-shared). The **one live route** (index §5.4): frozen-backbone + out-of-span side-adapter
vs a real baseline.

**The boundary theory makes a testable PRACTICAL prediction.** The install carrier is OUT-OF-SPAN
(W15 f_perp; §5.2 confirms it cross-gen). If true, a frozen-backbone adapter that adds capacity in the
backbone's **out-of-span** directions should install/recover a capability BETTER than one adding
capacity **in-span** — a predictive (theory-derived), novel, practical (better adapter design) win.

## 2026-06-18 — decisive controlled head-to-head (text-only, cheap)

Setting: delete MMLU from base **gemma-2-2b** (`reinit_lm_layer_` on mid layers 6–10), then RECOVER
via a frozen-backbone rank-r adapter whose FIXED projection directions A are:
- **in-span** = top-r left singular vectors of each (deleted) decoder weight `U[:, :r]`
- **out-span** = bottom-r `U[:, -r:]`
- **random** = random orthonormal (control)

Only **B (r×in) is trainable** in all three → MATCHED trainable capacity + budget + recipe; the ONLY
variable is which span the added capacity occupies. `make_adapter_projected` (A fixed buffer, B=0 init
→ zero delta at step 0) + the frozen `train_adapter_qa` trainer + `mmlu_accuracy` eval.

**Pre-stated verdict:** WIN iff out-span MMLU recovery > in-span AND > random (the theory's design
edge is practical). NO-WIN iff out-span ≤ in-span/random (the out-of-span structure, though real
diagnostically, does not yield a practical adapter advantage — an honest null that still completes the
"one live route" question). Either way held to the bar (predictive ∧ novel ∧ practical).

`gate3_outofspan.py` parses; refs resolve. Smoke launched. **Result: PENDING.**

### Smoke-1: flow works, but a DESIGN FLAW (caught)

intact 56.1 → deleted 19.3; inspan +0.191, outspan +0.095, random +0.095 → NO WIN. **Flaw:** I SVD'd
the *deleted* weights, but reinit layers 6–10 are **random** → their in/out-span is meaningless. The
theory's out-of-span is relative to the **pretrained** W_before. Fixed: `precompute_A` SVDs the INTACT
weights (cached, one SVD/layer) → in/out-span defined for all layers.

### Smoke-2 (fixed): clear ANTI-PREDICTION → NO WIN

intact 56.1 → deleted 19.3; recovery: **in-span +0.309 (BEST)**, random +0.167, **out-span +0.119
(WORST)**; out-span − in-span = **−7.0**. With the span correctly from the intact weights, **in-span
recovers best, out-of-span worst** — the *opposite* of the boundary-theory practical prediction.

**Interpretation (honest):** the install-*gradient* being out-of-span (W15 f_perp; §5.2) is a
**diagnostic** about where the install gradient points — it does **NOT** translate to a practical
adapter-design advantage for RECOVERY. Recovering a deleted capability wants capacity in the directions
where the computation lived (high-energy, **in-span**), not low-energy out-of-span ones. The "one live
route" (out-of-span side-adapter) **does not yield a measured win** — consistent with the program's
cheap-backbone-reuse-DEAD verdict, now tested directly with the theory-derived design. Full run (rank
64, budget 4000, full MMLU) launched to firm the verdict. **Result: PENDING.**

### Full (rank 64, budget 4000, FULL MMLU): UNINFORMATIVE — deletion too severe + auto-WIN spurious

intact 52.98 → deleted **25.80 (≈ chance)**; recovery: in-span 24.97 (−0.031), out-span 25.02
(−0.029), random 24.73 (−0.039) — **ALL at chance, recovery ≈ 0.** The job's auto-"WIN" (out-span
25.02 > in-span 24.97 by 0.05) is **SPURIOUS** — a comparison of chance-level NOISE; rejected. Honest
reads: (1) the 5-mid-layer reinit (6–10) deletes MMLU to chance and rank-64/budget-4000 adapters
recover **NOTHING** (the in/out-span comparison is moot at the floor) → the out-of-span side-adapter
yields **no measured win**; (2) the smoke's apparent in-span recovery (+0.309 on n=114) was **small-n
noise** (the full, n=14042, shows all arms at chance). For a *clean* in/out-span ranking I need a
**milder, recoverable** deletion → re-run with fewer reinit layers. **Launched.**

### Milder (reinit 8,9): also NO recovery → §5.4 VERDICT = NO WIN (robust)

intact 52.98 → deleted **24.84** (even 2 reinit'd layers → chance); recovery: in-span −0.004, out-span
+0.025, random +0.002 — **all at chance**, out−in +0.79 (< the 1pt margin) → **NO WIN**. Robust across
both deletion severities (5-layer and 2-layer): a full random reinit destroys the layer's computation,
and a cheap (rank-64 / 4k-example) low-rank adapter — in-span, out-of-span, OR random — recovers
**nothing**.

**§5.4 VERDICT — COMPLETE: NO WIN.** The "one live route" (frozen-backbone + out-of-span side-adapter)
does **not** yield a measured reuse advantage. Honest scope: (a) at cheap budget no adapter recovers a
reinit-deleted capability (the out-of-span design has no practical edge); (b) the in/out-span ranking
is moot at the floor — the test could not find a recoverable-by-cheap-adapter condition under full
random reinit; (c) larger W17-scale budgets (r512/16k) DO recover MCQ, but W17/REPRICE established that
is **re-pricing the head, not knowledge reuse** — so it is not a novel reuse win either. The boundary
theory's out-of-span *diagnostic* (W15 f_perp; §5.2) does **not** translate to a practical adapter
design. Reinforces cheap-backbone-reuse-DEAD with the theory's own design. GPU: 3 smokes + 2 full,
self-terminated, $0 idle.
