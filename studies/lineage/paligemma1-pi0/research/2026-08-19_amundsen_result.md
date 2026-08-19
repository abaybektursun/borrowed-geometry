# AMUNDSEN — result

Closeout of `2026-08-18_amundsen_program_spec.md`. Journal (append-only, predictions before
unblinding): `2026-08-18_amundsen_journal.md`. Board: `amundsen_board.md`. Arm ledger:
`amundsen_arms.tsv`. Spend: `amundsen_spend.json`, reconciled to vast invoices.

**Every number below is recomputed by the scripts and artifacts it names. Do not quote from this
prose** — `infra/vast/analysis_amundsen.py <arm> --dir <collected>` regenerates every verdict, and
`infra/vast/collect_amundsen.py` pulls the inputs from the S3 prefix of record.

---

## Ledger — run / unrun / parked over the full roster

*(filled at closeout — see `amundsen_arms.tsv` for the machine-readable version)*

## The one-sentence result

*(filled at closeout)*

---

## Per-arm verdicts

### AM-1 — is "band LIVE at 14B" a core statement or an activation-energy statement?

**Frozen token: VOID-INSTRUMENT** (the §6.1 planted-control clause fired). **Substance: neither
registered hypothesis survived.** At matched removed activation energy (verified by measurement:
core32 0.0904 vs energy-matched 0.0902 median share; +0.5–0.6% total excess across 48 layers),
deleting core32 costs **+0.1525** wikitext ppl [0.1318, 0.1736] against the energy-matched twin's
**+0.7570** [0.6310, 0.8878] — **E/C = 4.96× [4.11, 5.94]**, with core cheaper in 91 of 98 paired
windows. The magnitude-matched planted arm costs +2.3102, which is what fired the validity clause.
Positive control reproduced its banked cost (+103.58 vs +103.62 banked).

Artifacts: `amundsen_am1_verdict.json` · `amundsen_am1_arm_shares.json` ·
`amundsen_am1_exploratory.json` · `figures/amundsen/am1_per_window_contrast.png` ·
`results/amundsen_am1_abl14b/`.

### AM-3 — does the model READ the sink coordinates at inference?

**Frozen token: AMBIGUOUS** (signed Spearman ρ = 0.000 on a symmetric U-shaped response — a test
the arm's own positive control also fails, ρ = −0.50 while moving ppl four orders of magnitude).
**Pre-registered magnitude reading: the model reads them** (Spearman against |log s|: ρ = 0.937,
exact p = 0.0048). At matched realized ‖Δh‖ (verified to ~3% per rung) core32 sits **below** the
twin band at all six non-identity rungs. Identity control exact.

Artifacts: `amundsen_am3_verdict.json` (+ `_nominal`) · `amundsen_am3_config.json` ·
`figures/amundsen/am3_dose_ladder.png` · `results/amundsen_am3_softread/`.

### AM-4 — does the 72B first-token relocation replicate off the Qwen family?

**Frozen token: AMBIGUOUS** (7.61× uniform in the rule's L ≤ 2 window against a 20× bar).
**In kind it replicates**: Llama-3.1-70B puts a single **43.4×** first-token spike at **L3** of 80
at `gate_proj_in`, where Qwen2.5-72B puts a single **108×** spike at **L1** of 80 at the same site;
both decay to ≈1× by the last three layers (1.47 vs 1.41) with layer-medians 0.28 vs 0.18. The
frozen early window misses the Llama spike by one layer. Magnitudes do not cross families; the
verdict does. Scorer positive-controlled on the banked Qwen npz before use.

Artifacts: `amundsen_am4_verdict.json` · `amundsen_am4_depth_profiles.json` ·
`amundsen_am4_scorer_validation.json` · `figures/amundsen/am4_depth_profile.png` ·
`results/amundsen_am4_llama70b/`.

### AM-5 — scar or slow re-formation at ≥3000 steps?

**Frozen token: AMBIGUOUS-EXTEND.** Ratio (hadamard ÷ unrotated fresh-bottom-32 motion share) fell
8.963 → 1.341 over 120 → 3000 steps and is still falling (|log-log slope| 0.219 > the 0.15 plateau
bar), so neither RE-FORMATION (≤1.25) nor SCAR (≥2.0 at a plateau) applies. Both instrument fixes
verified at the artifact; the fresh run reproduces the banked V2b trajectory to 0.00e+00 at every
matched checkpoint. The §6.5 pre-authorised 5000-step continuation ran as AM-5b.

Artifacts: `amundsen_am5_verdict.json` · `figures/amundsen/am5_trajectory.png` ·
`results/amundsen_am5_cont3000/`.

### AM-6 — is V3's wrong-signed noise trend real?

**REAL.** 7 of 8 (structured bank × new seed) cells keep the banked slope's sign (bar: ⌈5/6·8⌉ = 7)
with the haar band flat. delivery(core32) across the batch ladder: −17.1% (banked seed), −15.6%
(3001), −20.4% (3002), monotone in all three, while σ²/μ² falls ~8.5×. Its $0 pre-gate had already
returned NO-FIT for the SINKFORM retrodiction, with the reason banked.

Artifacts: `amundsen_am6_verdict.json` · `amundsen_am6_pregate.json` ·
`figures/amundsen/am6_batch_dial.png` · `results/amundsen_am6_v3seeds/`.

### AM-2 — is the rotated arm's wikitext-ppl cost intrinsic or untuned hyperparameters?

*(filled at closeout)*

### AM-7 — does de-sinking buy any actual task capability?

*(filled at closeout)*

---

## What the program changes about the world-model

*(filled at closeout)*

## Limitations, stated not smoothed

*(filled at closeout)*

## Forward items

*(filled at closeout)*
