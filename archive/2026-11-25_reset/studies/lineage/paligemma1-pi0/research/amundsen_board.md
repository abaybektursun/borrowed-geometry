# AMUNDSEN — board

Single entry point. Read this file first; open the spec only at the § you need.
State lives here + `amundsen_arms.tsv`. Narrative lives in `2026-08-18_amundsen_journal.md`.
**No numbers in this file** — pointers and verdict tokens only (house rule: no result snapshots).

## WHERE

- Program: AMUNDSEN, the vast.ai adjudication batch. Successor batch to SHACKLETON, riding its harness.
- Spec: `2026-08-18_amundsen_program_spec.md` v0.1 → **frozen at tag `amundsen-freeze-v1.0`
  (`f07c63a0`, 2026-08-19T05:35:45Z)**, before any billed rental.
- Substrate: worktree `../ntm-frozen-gemma-amundsen`, branch `science/amundsen`.
- Compute: vast.ai only. Ceiling **$20** (`infra/vast/budget.json`, this program's ledger only).
- Namespace: `infra/vast/program.json` = `amundsen` → S3 `results/amundsen_<rental>`, instance label
  `amundsen_<rental>`, ledger `amundsen_spend.json`. The Lambda reaper accepts both prefixes.
- Reference numbers recomputed from artifacts at freeze: `amundsen_reference.json` (orientation only).

## NOW

- [x] Instruments implemented + offline gate green (`infra/vast/dryrun_amundsen.py`); ship gate on
      EC2 GPU (tiers 1–3) re-run before every rent.
- [x] **Wave 0:** AM-1 VOID-INSTRUMENT (its planted-control clause fired).
- [x] **Wave 1:** AM-2 INTRINSIC-COST · AM-3 AMBIGUOUS (the pre-registered magnitude reading
      carries it) · AM-4 AMBIGUOUS (replicates in kind, one layer outside the frozen window).
- [x] **Wave 2:** AM-5 AMBIGUOUS-EXTEND → AM-5b (extension consumed) · AM-6 REAL.
- [x] **Riders:** AM-6 pre-gate NO-FIT · AM-1b FINDING-SURVIVES · two free curiosity analyses
      (core32↔top-energy overlap; the reader-gain mechanism).
- [x] **AM-7 TRANSIENT-ONLY.** All seven chartered arms and all three riders are BANKED.
- [x] Closeout: §11 grid filled 1:1, spend reconciled to vast invoices, artifact registry emitted
      (`amundsen_registry.json` / `_metrics` / `_controls`), result doc written
      (`2026-08-19_amundsen_result.md`).
- [x] Result-review pass: `2026-08-19_amundsen_review.md` (11/11 numbers re-derived, cannot-fail
      battery, 384 unopened atlas rows mined → the sink's suppression is lr-invariant over 33×).
- [ ] **Different-model critic pass — OPEN.** No AMUNDSEN claim propagates beyond this worktree
      until it runs; a self-audit is not a critic pass.
- [ ] Propagate: `2026-08-19_amundsen_queue_returns.md` (the dated addendum) into the director's
      queue, and the AMUNDSEN line into the programs registry.

## THE SEVEN ARMS (one line each; ledger in `amundsen_arms.tsv`)

| arm | question | manifest |
|---|---|---|
| AM-1 | is "band LIVE at 14B" a core statement or an activation-energy statement? | `am1_abl14b` |
| AM-2 | is the rotated arm's wikitext-ppl cost intrinsic or untuned hyperparameters? | `am2_lrsweep` |
| AM-3 | does the model READ the sink coordinates at inference? | `am3_softread` |
| AM-4 | does the 72B first-token relocation replicate off the Qwen family? | `am4_llama70b` |
| AM-5 | scar or slow re-formation at ≥3000 steps? | `am5_cont3000` |
| AM-6 | is V3's wrong-signed noise trend real? | `am6_v3seeds` (gated by `sinkform_retrodict.py`) |
| AM-7 | does de-sinking buy any actual task capability? | `am7_evals` |

## RUNBOOK (strict order, per spec §9)

```bash
cd ../ntm-frozen-gemma-amundsen/infra/vast
PYTHONPATH=../.. python3 dryrun_amundsen.py         # offline gate (also runs in preflight T2)
bash launch_preflight.sh                            # EC2 GPU ship gate → .preflight_pass
python3 controller.py plan  manifests/<arm>.json
python3 controller.py rent  manifests/<arm>.json OFFER_ID
python3 -u watchdog.py                              # the ONLY liveness authority
python3 controller.py ledger                        # realized $ → amundsen_spend.json
```

`bash ../../scripts/amundsen_check.sh` asserts handoff freshness + a clean gate before any launch.

## DEVIATIONS FROM THE SPEC (each one journalled with its reason)

1. **Preflight runs on EC2, not the house Ubuntu box** — the box (192.168.1.95) is off-network; the
   ship gate keeps its real base image + real GPU rather than being downgraded to static checks.
2. **Program namespacing added to the harness** (`program.json`) — §10/§12 require `amundsen_*`
   artifacts and an `amundsen_spend.json` ledger, which the SHACKLETON-hardcoded strings could not
   express. Four files, one constant each; the reaper accepts both prefixes.
3. **§6.3's ROUTED-AROUND / GENERIC branches disambiguated** (they overlap as written) and a
   magnitude reading added beside the signed Spearman — both frozen pre-launch, no data seen.
4. **§6.1's E/C ratio registered as a secondary reading** — the frozen three-way rule can return
   CORE-EXCEEDS even when energy explains nearly all of the cost.
5. **§6.6's "5 of 6 cells" read as FRACTIONS** over the 4 structured banks × 2 seeds it actually has.
6. **AM-5 takes its pre-specified pivot** — the banked V2b run kept no optimizer state, so the
   continuation is a fresh 0→3000 with identical configs.
