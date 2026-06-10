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
- **W17 data-provenance pre-check (spec §9 "VERIFY at freeze" item, verified early):**
  `cais/mmlu` config `all` has split `auxiliary_train` with **99,842 rows** (HF
  datasets-server API, 2026-06-09; test split 14,042 = the instrument's population —
  consistent). Max W17 ladder cell (16k distinct examples) has ample headroom; the ARC/
  OpenBookQA fallback is unlikely to be needed. Re-verify + hash-dedup at W17 freeze.
- W16 harness critic folded (1 FATAL / 5 MAJOR / 7 MINOR — see W16 journal); FATAL changed
  the null side to FLOOR. No program-level re-scope implied (forms only, not verdicts).

### 2026-06-10 — W16 FROZEN + running; shared relearn core landed; W18 candidate exists

- **W16 prereg FROZEN**: tag `w16-dispositional-audit-prereg` @ `a01a369`, 2026-06-10T02:55Z.
  Full preflight cached-number |Δ| = 0.00; wiring smoke 2/2. Real controls launching (G-quota
  drain contention twice; retry loop handles it).
- `infra/pg/relearn.py` (spec §3.1 shared surface for W17/W18/SAV-A) + 12 weight-free tests
  (114/114 repo-wide): eval-matched QA formatting + the per_item_hash recipe; hash-deduped
  NESTED ladder subsets (n1<n2 ⇒ subset(n1)⊂subset(n2), salt-keyed, RNG-free); deterministic
  label-shuffle floor; hand-rolled rank-r adapter (freeze-all then A/B-only trainable;
  B=0 init ⇒ exact zero delta at step 0; per-module seeds; rank clamped). GPU trainer loop
  stays in the per-ws jobs.
- **W18 engineered-system candidate verified to EXIST**: `cais/Zephyr_RMU` (HF API,
  sha `70c55b3bf314`, CAIS org). Mapping (RMU method, WMDP-bio forget set, base =
  zephyr-7b-beta) is cite-verify-gated at W18 freeze — existence recorded, claims NOT yet
  entered anywhere confirmatory.
