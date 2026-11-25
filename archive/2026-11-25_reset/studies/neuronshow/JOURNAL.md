# NEURONSHOW — journal

Science record of this study. Infrastructure (launch path, instances, cost lifecycle) goes under `infra/**/operations/`.

## 2026-10-26 — pre-registration and offline gate (no GPU)

- Read: repo `CLAUDE.md`, `studies/neuronshow/HANDOFF.md`, NEURONRW `SPEC.md` (§2, §5, §9.4, §13, §14.2), `CLOSEOUT.md`
  §3, `SHOWCASE.md`, the two miner files in `studies/neuronshow/miner/`, `PAGE_v4_published.html`, REALPROMPT `PREREG.md`
  and `REPORT.md` (branch `neurons/realprompt`), AxBench arXiv 2501.17148 v3 §3.3 and §4.1 (HTML).
- Director's corrections applied (SPEC §12): dose rule = largest grid dose with ≥ 15 of 20 non-repetitive P1 samples for
  every target pole; miner files at `studies/neuronshow/miner/`; no API judge (M1 and M2 by the director's subagents on
  batch files); banned words not used; rule-based gate; norm-matched random control; 80 tokens.
- Coordinator's change (same day): GPU cells run on vast.ai through another agent's launch path; no AWS instance from this
  stage. The job became a plain command (`--weights` local snapshot or HF cache root, else Hub download; `--out`;
  metrics.json and STATUS in the output directory).
- Poles: all 14 handoff neurons found with signs (both poles of G4 L07N10202; 15 poles). G4 L27N10083- has no banked Arm 0
  projection (UNK-role Arm 2 pole): its M3 list is computed by the job from the weights. G4 L07N10202- had no Arm 2 triple:
  decoys drawn by NEURONRW's rule with purpose 20 (L00N3150+, L10N1890+). Diagnostic pole O7 L13N2306- not pushed in this
  stage.
- Already-done audit (SPEC §3) found that NEURONRW's α = 0 judge calls already pick the true label for several of these
  triples (G4 L18N3736- 3 of 3, G4 L27N10083- 2 of 2): the decoys can be easy. Added the unsteered ceiling (unsteered M1 ≤
  0.70) to the room check before any data.
- Power of the frozen H-register rule (simulation, SPEC §8): under the global null REFUTED fires with probability 0.087 at
  6 kept prompts; a null result will mostly read NOT DECIDED. The rule is the handoff's; the weakness is stated, not fixed.
- Offline gate: `python -m infra.aws_pg.jobs.neuronshow_dryrun` green (`NEURONSHOW_DRYRUN_OK`; SPEC §11). Bugs found by
  it and fixed before the freeze: `W_down` norms read without `detach` (raised); a numpy bool in the judge gate (raised on
  JSON); verdict neurons keyed by pole id alone, so poles with the same id in two models overwrote each other (planted
  SUPPORTED read NOT DECIDED until keyed by model and pole).
- Freeze commit: 6c8c8add (SPEC §13). Stopped before launch, as the coordinator asked; waiting for the vast.ai launch
  command from the launch-path agent. Order when it comes: Q4B first (known number), then G4 and O7, at most two at once.

## 2026-10-26 — batch design shelved before launch

- The owner shelved the batch run and the judge batches before any launch, in favour of manual probing; SPEC.md stays
  committed (6c8c8add) as the record of the design. No sample, bank or judge item of the batch design exists. Probing
  runs through `infra/pg/probe_server.py` (operations in `infra/pg/PROBES.md`).
