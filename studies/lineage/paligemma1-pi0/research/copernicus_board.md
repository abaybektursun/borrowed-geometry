# COPERNICUS — board

Single entry point. Read this file first; open the spec only at the § you need (§MAP below).
State lives here + `copernicus_arms.tsv`. Narrative lives in the journal.
**No numbers in this file** — pointers and verdict tokens only (house rule: no result snapshots).

## WHERE

- Program: COPERNICUS, register ATLAS, successor to MERCATOR.
- Phase: **PRE-FREEZE — no arm may run.**
- Spec: `2026-08-17_copernicus_program_spec.md` v0.6 DRAFT (3 adversarial rounds folded, §15).
- Substrate at freeze: worktree `../ntm-frozen-gemma-copernicus`, branch `science/copernicus`.
- Compute: pg (AWS) only. Ceiling 120 L40S-h. Order: W-F (free) → W-0 → W-1 → W-2.

## NOW

- [ ] User's read of the v0.6 draft — the last gate before §14.

## NEXT (in order)

1. §14 freeze checklist: resolve FREEZE-DEBT below; re-verify every §14.1 binding at the freeze SHA (grep/open, never memory).
2. §14.2 reuse ledger: weight-free dry-runs (planted-effect + null, tiny tensors) for NEW-code groups (a)–(h).
3. Freeze: tag + SHA + UTC into §0; create worktree/branch; open journal + `copernicus_expectations.jsonl`; register in `studies/lineage/RESEARCH_INDEX.md` + README ledger.
4. Launch W-F (0 GPU). No GPU cell before CO-A1/CO-A2; no Tier-V cell before both primary verdicts bank.

## FREEZE-DEBT (§14.1 ⟦BIND-AT-FREEZE⟧ — each resolves to a path or a named fallback)

- [ ] SGD-arm `lag_bank` under any `tenant_x` prefix — decides whether M4 needs its ≤1 fallback run
- [ ] X4 short-run delta S3 prefixes (W1-U / W2-A / W1-S)
- [ ] V3 anchor: banked PG1 INT4 protection result
- [ ] V4 anchor: banked W1-M highway-removal result + the W1-M projection code
- [ ] B2 loader surface: lm_head + final-RMSNorm gains
- [ ] V6 J-lens availability on Neuronpedia (hosted readouts ⇒ skip the compute)
- [ ] F3 32-dim projection refs (else e_U-only, disclosed)
- [ ] M5 coupling-statistic identity from the XGEN-FPERP artifacts
- [ ] the frozen 24-delta (repo, sha) manifest
- [ ] S3 URIs for every anchor — nothing is assumed local (the mercator report cache is gitignored)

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
