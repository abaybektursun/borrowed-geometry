# Dispositional-layer program journal (W16 · W17 · W18 · SAV-π) — append-only

Parent: `2026-06-09_dispositional_program_spec.md`. This journal records program-level gates,
re-scopes, and cross-workstream decisions only; per-workstream detail lives in each
`..._<ws>_journal.md`. Created early by operator directive (spec §3.2 said "at W16 freeze";
keeping it from day one instead — more provenance, not less).

## Gate ledger

| gate | rule (from spec §0/§4–§7) | status |
|---|---|---|
| W16 → W17/SAV | `metric-induced` ⇒ re-scope downstream estimands to the continuous readout BEFORE their freeze; `H_suppression` ⇒ W14 revision becomes priority | OPEN — W16 in build |
| W17 → W18/SAV-A | relearn harness validated (positive control fits; stability control holds) | blocked on W16 |
| SAV-A → SAV-B | arm-A curves exist | blocked |

## Entries

### 2026-06-09 — program started; W16 engineering + preflight in flight

- Operator set the execution goal: run the whole program spec through the house pipeline.
- W16 worktree/branch/engineering up; offline dry-run gate green; smoke preflight on AWS
  (details + artifacts: `2026-06-09_w16_journal.md`).
- Sequencing per spec §0 DAG: W16 first (cheapest, re-scopes everything downstream),
  W17 next, then W18 ∥ SAV-A, SAV-B last. N5a/Q5/P3 queue untouched.
