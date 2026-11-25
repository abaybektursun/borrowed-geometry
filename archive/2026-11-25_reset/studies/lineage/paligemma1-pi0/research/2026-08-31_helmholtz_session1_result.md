# HELMHOLTZ — Session 1 result (offline, EXPLORATORY re-analysis of banked artifacts)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Roster status (full program):** 1 arm run (offline MDE) · 0 confirmatory arms run · 3 corroboration
arms parked (population-24, transcoder, reader-localization) · 1 confirmatory arm chartered for GPU
Session 2. This session = the offline gate before any GPU (research-spec #12/#11; VESALIUS $0 precedent).

**Label:** EXPLORATORY. The data (TESSERA Arm-X crosscoder metrics) predates this spec, so this is a
re-analysis, NOT a blind confirmation. The confirmatory arm (MMLU, skill-loss vs knowledge-loss) is
pre-registered in `2026-08-31_helmholtz_spec.md` and has not been run.

**Provenance:** every number below recomputed this session from
`studies/lineage/paligemma1-pi0/research/artifacts/tessera_x_merged_metrics.json` (read locally,
`Aug 19 11:53` bank). Behavior anchor cited from the LACUNA verdict [flagged: verify π0 S=0.000 at
the LACUNA artifact before external use]. Generation: PG1 (gemma-2b). Firewall: not compared to any
PG2 number.

---

## Result 1 (exploratory). A crosscoder model-diff is essentially blind to a genuinely destroyed capability.

The PG1→π0 crosscoder pair — where π0's multimodal capability is at the floor (LACUNA S=0.000 on all
four tasks) — reports, at both banked sites:

| site | mean_survival | mean_emergent | mean_lost | identity-band(lost) |
|---|---|---|---|---|
| L9  | 1.0 | 0.0 (INSIDE identity band) | 0.02168 (ABOVE band) | 0.0 |
| L14 | 1.0 | 0.0 (INSIDE identity band) | 0.07453 (ABOVE band) | 0.0 |

So the diff registers **0% new features and ≤7.5% lost features for a capability that fell to zero.**
Feature survival is 100%. A safety auditor running this diff would read "essentially unchanged."
This is the H_coarse / blunt-headline outcome the spec pre-mortem anticipated: crosscoder diffing can
miss capability destruction. It is the safety-relevant claim, and it holds on banked data.

**What it does NOT establish (scope, stated plainly):**
- It cannot separate skill from knowledge. π0 is a *genuine* capability loss, not a readout/skill
  loss; there is no in-generation skill-loss model to contrast, so H_skill vs H_coarse is undecided.
  The blunt claim ("blind to capability loss") is supported; the elegant claim ("captures knowledge,
  misses skill") is not tested here.
- It is the **multimodal** capability, not MMLU.
- Generation PG1 only.

## Result 2 (instrument caveat — load-bearing). The "no new features" leg is instrument-void; only the "lost" leg carries signal, and its null is weak.

- `emergent` for π0 is 0.0 at both sites, verdict **INSIDE-IDENTITY-BAND** — the artifact's own words:
  "indistinguishable from what the instrument manufactures on two copies of the same model." So the
  "zero new features" reading is void (consistent with TESSERA Result 10, W4 "no new features"
  INSTRUMENT-VOID). Do not claim "no new features."
- The `lost` leg is the one non-degenerate quantity (π0 is ABOVE the identity band while pi05/ft-max/
  ft-min sit INSIDE it). But its null is `lost_vs_shuffle` = **"DESCRIPTIVE — repairs a banked-null
  gap, not a frozen gate"**: the frozen shuffle gate was banked for `emergent` only. So π0's "lost"
  is beyond the identity pair but was **not** cleared against a frozen shuffle null.
- Consequence for the program: the banked crosscoder feature-counter is too degenerate to carry the
  confirmatory claim. The confirmatory arm must use a **validated** instrument (planted-feature
  positive control that the crosscoder MUST detect; report FVU) and preferably a
  reconstruction-patch-back readout (the `tessera_c2` idea, with its `[flat,flat]` no-op bug fixed).

## Prediction grid (filled where this session's data speaks; rest pending Session 2)
| readout / metric | H_skill | H_lost | H_coarse | H_artifact | OBSERVED (Session 1) |
|---|---|---|---|---|---|
| crosscoder survival, capability-destroyed model | (n/a: skill) | — | ~1.0 | — | **1.0 (π0, multimodal)** ✓ H_coarse-consistent |
| crosscoder emergent, same | — | — | ~0 | — | **0.0 but INSTRUMENT-VOID** |
| crosscoder lost, same | — | — | small | — | **0.022 / 0.075, weak null** |
| MCQ acc at chance ckpt | ≈chance | ≈chance | — | ≈chance | pending GPU |
| cloze/probe/reasoning, same items | ≫chance | ≈chance | — | mixed | pending GPU |
| crosscoder preserved: skill-loss vs knowledge-loss | high vs low | — | high vs high | — | pending GPU (the decisive contrast) |

## Verdict
The core, safety-relevant claim — **crosscoder model-diffing can report a model's features preserved
while a capability is destroyed** — is supported on banked PG1/multimodal data (Result 1), with the
instrument caveats of Result 2. The novel, publishable distinction (does it miss *skill* specifically
while capturing *knowledge*) is **undecided** and is exactly what the confirmatory MMLU arm tests.
This is a clean offline gate outcome: it green-lights the GPU arm and tells it which instrument
weakness to fix first.
