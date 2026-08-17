# COPERNICUS — board

Single entry point. Read this file first; open the spec only at the § you need (§MAP below).
State lives here + `copernicus_arms.tsv`. Narrative lives in the journal.
**No numbers in this file** — pointers and verdict tokens only (house rule: no result snapshots).

## WHERE

- Program: COPERNICUS, register ATLAS, successor to MERCATOR.
- Phase: **FROZEN** at `copernicus-freeze-v0.7` (2026-08-17). W-F/W-0 may run.
- Spec: `2026-08-17_copernicus_program_spec.md` v0.6 DRAFT (3 adversarial rounds folded, §15).
- Substrate at freeze: worktree `../ntm-frozen-gemma-copernicus`, branch `science/copernicus`.
- Compute: pg (AWS) only. Ceiling 120 L40S-h. Order: W-F (free) → W-0 → W-1 → W-2.

## NOW

- [x] CO-M4 BANKED (REFUTER-FIRED) · [x] CO-F1 BANKED (REFUTER-FIRED)
- [x] CO-A2 first invocation banked; ladders do NOT bracket -> §2.2's ONE lr bisection (lr:8e-5) in flight
- [ ] `copernicus_a1_banks` streaming deltas (18/24); CO-A1 launches on completion

## NEXT (in order)

1. `copernicus_a1` (GPU) the moment banks land -> preflight -> ACT-D -> thresholds -> C -> verdict.
2. `copernicus_a2_score` (CPU) with `--extend-s3 …/copernicus_a2ext/out` -> A2 verdict + CO-B3 depth gate.
3. `scripts/copernicus_rederive.py --all` (§9.7 second process) then `copernicus_report.py`.
4. Remaining W-F arms as each passes its own dry-run gate.

## FREEZE-DEBT (§14.1 ⟦BIND-AT-FREEZE⟧ — resolved 2026-08-17, see journal)

- [x] SGD lag_bank — EXISTS (`tenant_x4/out/sgd_s0`, `sgd_s1`, each with `lag_bank_rand.npz`).
      CO-M4 runs from banked data on CPU; no fallback run; item 63 → DEFERRED-with-unlock.
- [x] X4 short-run deltas — DO NOT EXIST (scalars only, zero vector refs). CO-X4 PARKED with
      unlock per §6.4; no substitute population improvised.
- [x] V3 anchor `results/mercator_m7/out/M-7_result.json`
- [x] F3 `humboldt/humboldt_b1/`  ·  [x] M5 `results/xgen_fperp_pg1/out/`
- [x] A1 anchor `results/invcore_func/out/`  ·  [x] A2 anchors `mercator_mq2` + `mercator_a3s2`
- [x] 24-delta manifest → `infra/pg/copernicus_delta_manifest.json` (sha256 ca2aa04b…)
- [ ] V4: W1-M code resolves (`darwin_w1_edit.py`); its banked RESULT prefix does not — W-2
      precondition, not a W-0 blocker.
- [ ] B2 lm_head/final-norm loader surface — W-F precondition.
- [ ] V6 Neuronpedia J-lens availability — W-2 precondition.

## DIRECTOR AMENDMENTS (2026-08-17 ACK)

- Staged freeze is an ACCEPTED dated amendment — carry it in the closeout as a DEVIATION, not a defect.
- CO-M4's label correction CONCURRED; owes the §9.7 closeout re-derivation by a second process.
- The 3 L40S-h returned by cancelling CO-M4's fallback stay in **W-1 UNALLOCATED** — not spendable by an overrun.
- Topenergy publishes from `copernicus_a1` (NOT the banks producer — it needs the D-half ACT pass):
  `topenergy_banks.npz` + `topenergy_manifest.json`, consumed by hash, never rebuilt.
- **CLAIM rule (program-wide):** clear a CLAIM only after confirming the LAUNCHER PROCESS is dead,
  never merely that no instance is visible — that check is the TOCTOU gap the marker covers.

## INVARIANTS (violating any of these voids the work)

1. pg (AWS) only; own worktree; never the shared main worktree.
2. Baselines only from `scripts/compute_baselines.py` / `docs/BASELINES.md` @ SHA — never from prose, memory, or an agent report.
3. `thresholds.json` written + content-hashed BEFORE A1's C-half job and BEFORE any A2 ladder delivery is read; scoring scripts assert the hash.
4. Predictions land in the journal AND `copernicus_expectations.jsonl` BEFORE each unblind.
5. No post-unblind rule swap. A rule that turns out wrong ships with both readings.
6. CO-A2 replicas are NEVER pooled with SHACKLETON V2a — independent replication, not more n.
7. "core32" in A1 (raw, post-LN site) ≠ "core32" in A2 (γ-folded, gauge-transported). No output sentence equates them.
8. Verdict vocabulary only: REFUTER-FIRED / REFUTER-DID-NOT-FIRE / VOID-INSTRUMENT / COVERAGE-IMPOSSIBLE / AMBIGUOUS. Never failed/kill/funnel/scorecard.
9. Every gate stores its quantities and its band construction — no bare-flag verdicts.

## MAP (jump to the §; do not re-read 1394 lines)

- §1.2 branch→action · §1.4 falsification table · §1.5 counting rule (n = families)
- §2.1 estimand E-A1 (payload) · §2.2 estimand E-A2 (mechanism confound) · §2.3 secondaries
- §5 control matrix · §6.1 A1 rules · §6.2 A2 rules · §6.3 per-arm gates · §6.5 gate-design rules (binding)
- §7 stats plan (k=2 promotion, BH families) · §9 runbook order · §10 artifacts/figures
- §11 prediction grid · §12 waves + budget · §13 queue coverage 13–89 · §14 freeze checklist · §15 review record

## FILES

| what | path |
|---|---|
| spec | `2026-08-17_copernicus_program_spec.md` |
| arms (state) | `copernicus_arms.tsv` — one line per arm |
| journal | `2026-08-17_copernicus_journal.md` — created at freeze, append-only, never backfilled |
| predictions | `copernicus_expectations.jsonl` — created at freeze, one row per gate, pre-unblind |

Gates: A1 → §6.1 · A2 → §6.2 · every other VERD arm → §6.3 · CHART arms carry none (§2.3).

## PROTOCOL (3 rules)

1. **At every milestone**: append the journal, flip the arm's STATE in `copernicus_arms.tsv`, commit both in the same commit as the artifact.
2. **At session end**: rewrite NOW/NEXT (≤10 lines). Everything else here is tick-or-append only.
3. **Never paste results here.** Verdict tokens go in the tsv; numbers stay in `metrics.json` and are recomputed from it.
