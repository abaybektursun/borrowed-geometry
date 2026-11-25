# Autonomous research queue — overnight window (human asleep)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Operator:** run autonomously until the user returns. **Never idle** (loop-persistence): work
the queue top-down; when an item finishes, take the next; if the whole queue empties, *generate
new aimed lineage-map questions* (within the mission) and keep going. Stop launching new work
**only** on: explicit user direction, the budget cap below, or a result that **contradicts the
A1 verdict** (then escalate + pause that line, continue the rest).

Mission frame (don't drift): understand *what is preserved vs changed* when SigLIP+Gemma2 →
PaliGemma 2, and *the mechanism* — generalising to reuse of pretrained models. Exploratory now;
A1 is spent and frozen.

---

## HARD GUARDRAILS (every item, non-negotiable)

1. **Critic before belief.** A critic subagent on a *different* base model reviews each result
   before it's trusted or written into the synthesis. No self-belief.
2. **Fail loud, never fabricate.** Blocked (API 500, missing data, OOM) → log it, skip to the
   next queued item. NEVER synthesise data, impute, or spin a weak number as signal. (These are
   the named agent-failure modes — shortcutting / p-hacking / naive acceptance.)
3. **Exploratory only — do not touch the freeze.** No edits to `prereg-v10`. No re-unblinding
   A1. Do **not** create a new *confirmatory* endpoint or freeze autonomously. Generalisations
   already pre-registered (10B, §2.5) are allowed; anything not pre-registered → escalate.
4. **Controls on every new instrument.** N3 random-weight, N4 shuffle, C4 width (≥3), ≥3 seeds —
   on every new SAE / crosscoder / probe / steer. A claim must beat the **null**, not just zero.
5. **Discovery/confirmation discipline.** Exploratory findings stay labelled exploratory.
   Held-out CONFIRMATION runs only for items on a **logged promotion list** — do not promote
   *after* seeing results (no HARKing). Log the ranked candidate list; the user adjudicates
   promotion on return.
6. **Budget: ≤ ~40 GPU-h for the window.** Log cumulative GPU-h per item in the journal. If
   exceeded → stop *launching* new runs, finish in-flight, escalate. (Keep doing free analysis/
   journaling/critic — the loop never dies, it only throttles expensive launches.)
7. **Provenance-first.** Every result → run ID + `pg-results` volume path + commit SHA, appended
   to the lineage journal. **No `*_result.md` snapshot files.** No `git add -A`; commit specific
   files to the worktree only; post-unblind code stays separate from the prereg tag; no push/PR.
8. **Escalation log (don't block on forks).** Decisions that change scope, or any result that
   contradicts A1, → write to the "FOR HUMAN" section of the journal and continue other items.
9. **Morning handoff.** Maintain a short "OVERNIGHT SUMMARY" block at the top of the journal:
   what landed, what each result said (established vs provisional), what's pending, what needs a
   human decision. The user reads this first on return.

---

## IMMEDIATE — the two armed triggers

- **T0a · Delta-Crosscoder lands (`ap-MklOmDa…`).** Adjudicate re-weighting-vs-new. Apply N4
  shuffle + N3 random + C4 width + ≥3 seeds *before* believing the emergent count. Cross-check
  any "after-only" feature by projecting its decoder direction onto *before* activations (§2.2
  shrinkage guard). Fold the signed/refuted verdict into the synthesis; lift the W4 "re-weighting"
  headline from provisional to established **only** if the crosscoder agrees.
- **T0b · W3 geometry lands (`buodrxf8g`).** Integrate decoder geometry/alignment/VISTA. Key
  question: does the geometry lens *see novel multimodal structure the text-SAE was blind to*
  (the Bhalla complement)? Reconcile with W4.
- **T0c · Reconcile W1↔W4 depth.** W1 ΔW says **uniform full-rank** LM change; W4 SAE suggested a
  depth gradient ("lower LM most rewritten"). ΔW is lens-free → trust it for depth; flag the SAE
  depth gradient as a likely early-layer lens artifact. Note the discrepancy explicitly.

---

## QUEUE (work down; never idle)

- **Q1 · Generalise the W5 causal finding.** The suppressed-cluster steering was on RefCOCO.
  Repeat across all 5 battery tasks (vs a random equal-size cluster; mean/resample + on-manifold
  steering). Is the suppression mechanism *general* or RefCOCO-specific?
- **Q2 · Localise the rewrite.** Image→answer activation patching across LM layers/heads on
  RefCOCO + VQAv2 (best-practice patching: vary corruption, metric, target token). Where does the
  rewrite act?
- **Q3 · Scaling check (pre-registered §2.5).** A1 transfer-necessity on **10B, VQAv2 only** (one
  task, budget-bounded): does "LM rewritten, vision translated" hold at scale? Full 10B battery is
  too much for the window → escalate.
- **Q4 · W6 PT→Mix.** Three-way drift (SigLIP→PT, Gemma→PT, PT→Mix) — what does task-tuning add on
  top of multimodal pretraining? Directly the "fine-tuning for other tasks" mission angle; reuses
  existing infra.
- **Q5 · Open discovery (discovery half only).** Mine the synthetic-manifold + natural lineage map
  broadly; populate lineage-map rows; rank candidate findings and **log a promotion list** for the
  user (do not self-confirm).

If Q1–Q5 all complete: generate new aimed lineage questions (preserve/warp/create + mechanism),
log them, pick the highest-value, continue — subject to the budget cap.

---

## STOP / ESCALATE
- Explicit user direction → stop.
- Budget cap hit → stop launching, finish in-flight, escalate, keep analysing.
- Any result contradicting the A1 verdict → escalate immediately, pause that line, continue others.
- A fork that needs a scope decision → escalate to "FOR HUMAN", continue other queued items.
