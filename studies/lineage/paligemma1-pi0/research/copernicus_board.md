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

- [x] **W-0 COMPLETE.** CO-A1 BANKED (VOID-INSTRUMENT) · CO-A2 BANKED (MECHANISM-CLEAN) · CO-B3 (REFUTER-FIRED)
- [x] W-F so far: CO-M4 (REFUTER-FIRED) · CO-F1 (REFUTER-FIRED)
- [ ] Remaining W-F/W-1/W-2 arms unrun — see the completion report for the exact ledger
- [!] **Two banked-artifact defects, 2026-08-18 (journal D99/D100).** CO-F9 v1 banked a census that
  was a truncated name search; CO-X1a v1 could not have validated a shape. Both re-run under new
  prefixes; the v1 artifacts are retained and must not be read. Guard now in both test files: an
  enumeration must record whether it was bounded.

## NEXT (in order)

1. Director decision on CO-A1: the arm VOIDED on two frozen instrument gates while its measurement
   is intact and both §11 directional predictions landed. Re-specifying either gate (twin band from
   more draws; a cap_sat defined on ΔNLL rather than ppl) is a SPEC change, not an executor call.
2. Remaining arms, each gated by its own dry-run at launch.
3. Program closeout: different-model critic packet before any propagation (§9.7).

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
