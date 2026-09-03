# MENDELEEV — research journal (live; append-only, never backfilled)

## 2026-09-02 · S0 — spec drafted, three audits requested before freeze
- Worktree `../ntm-frozen-gemma-mendeleev` @ origin/main b46fbe79 (post PR #131), branch science/mendeleev.
- Spec `2026-09-02_mendeleev_spec.md`: 14 sections; question register §4 maps every question asked
  in the 2026-09-02 planning conversation to a cell and a rule; rows 1a–7b + controls; 20 columns;
  frozen rules §6; confound register §7 (20 items); reuse ledger §10 (12 NEW items, each owed a
  dry-run); engineering §11 (AWS + Vast in parallel, 100 % utilisation probe, eleven zero-waste
  gates); ten chartered sessions §12; mistake ledger §13 (16 items).
- Binds B1–B6 NOT yet run (freeze gate). Dry-runs N1–N12 NOT yet written (freeze gate).
- Audits requested (independent agents, spec only): cold reader (five questions), completeness
  (question register vs the conversation's question list), engineering (paths, dry-runs, Vast gates,
  budget). Fold + journal before the freeze tag.
- Open: fold audits → write N1–N6 cores + dry-runs → binds → freeze → S1 (row-2 MDE, ≈ $12).

## 2026-09-02 · matrix_core dry-run — two catches before any spend
- Test-case error (mine, not the rule): 3 lost items of 300 give ~5 % degenerate bootstrap draws,
  under the 10 % VOID bar; the test expected VOID. Fixed the test (1 lost item → ~37 % → VOID).
- **Rule defect (the spec's):** §6.9 "Spearman p < 0.05" is unreachable with 4 scale rows (best
  p = 2/24 = 0.083) — a rule with no pass branch (instrument-design lesson 2). Amended: ≥ 5 rows →
  Spearman exact p; 3–4 rows → perfect monotonicity AND adjacent-difference CIs exclude 0. Spec §6.9
  and `matrix_core.scale_verdict` updated together; dry-run re-run.
