# CARREL — research journal (live; append-only, never backfilled)

## 2026-09-02 · S1 open — pack authored, dry-run green, predictions logged before launch
- Question inherited from BROCA's Arm 4 (gated off there because the activation-level Arm 2
  found no single-module carrier): is the localized late lesion a localized WEIGHT lesion? Run as a
  standalone program because the band-level weight transplant was never gated on Arm 2 — the band
  (7 layers), not one module, is the object.
- Worktree `../ntm-frozen-gemma-carrel`, branch science/carrel from science/noether @ 9637f472
  (carries the BROCA artifact copy). `.pgvenv` symlinked.
- Substrate: `carrel_core.py` (key partition for both transformers layouts, frozen roster of 21
  configs, paired bootstrap, null band / T, verdict with a non-vacuous control clause, carriers,
  best-band selector, retention, replication gate) — dry-run PASS locally (pure numpy).
  `carrel_transplant.py` — one server-side runbook; py_compile OK.
- Spec defect caught while freezing: the instruction's control clause "all three controls ≤ T"
  cannot fail because T is defined from those controls. Frozen fix in §6: band ≤ 0.30 ceiling +
  R(band_16_22) ≥ T; the literal reading is still reported.
- Exact identity noticed while freezing: healthy [0,L] inside the broken model IS BROCA's
  prefix-graft at L. So `ctrl_0_15` is a replication of the artifact (91/285, R = 0.2037), which
  also means the null band will likely sit at ≈ 0.20 ⇒ T ≈ 0.41 (conservative carrier bar; kept).

### Predictions logged BEFORE launch (blind-discipline record)
1. Sanity: `none` = 80/285 and `all` = 134/285 exactly (P 0.95).
2. `ctrl_0_15` = 91/285 exactly, R = 0.204 (P 0.85 — same forward by a different mechanism).
3. `ctrl_2_8`, `ctrl_6_12`: |R| ≤ 0.10 (P 0.7). Null band ≈ 0.20, T ≈ 0.41.
4. **`band_16_22`: R < 0.3 (P 0.65); 0.3–0.6 (P 0.25); ≥ 0.6 (P 0.10).** Reason: BROCA's converse
   grafts D(14) = D(16) = 1.02 — the broken prefix state at L15 fully poisons a healthy suffix, and
   healthy layers 16–22 inside the broken model receive exactly that state.
5. `band_16_25`: R ≈ 0 ± 0.1 (P 0.75) — it is 1 − D(15) up to the final norm; `tail_norm_16_25`
   ≈ −0.02 (P 0.8).
6. `band_19_23`, `band_14_24`: both < 0.3 (P 0.7).
7. Solos 16–23: no carriers at T ≈ 0.41 (P 0.85); at most one at 0.10 (P 0.5).
8. `attn_16_22`, `mlp_16_22`: both ≤ T (P 0.9). `head` (final norm): |R| ≤ 0.05 (P 0.9).
9. Verdict: distributed (P 0.75); band-plus-tail (0.10); nailed (0.10); VOID (0.05).
10. Cloze at the best band: hybrid between after (0.368) and before (0.442); R_cloze < 0.5 (P 0.7).
11. Vision (RefCOCO acc@0.5, n = 200): AFTER 0.25–0.35, BEFORE ≈ 0.00; hybrid at the best band
    retention F < 0.3 (P 0.4), 0.3–0.8 (P 0.4), ≥ 0.8 (P 0.2) — swapping 7 mid-late decoder layers
    to base weights should hurt `<loc>` production even if MMLU does not return.
- Compute: ≈ 1 GPU-h L40S ≈ $2; cap $8. Next: commit (freeze) → `pg run` → watch via reconcile.

## 2026-09-03 · S2 — roster complete + verdict banked; job exit=1 in the cloze CI; tail re-run
- Job `results/carrel_transplant` on one g6e.2xlarge (i-0e7f17199739d55e7): pair built, anatomy
  bound (289 LM keys = 26×11 + embed + lm_head + final norm; `lm_head` tied to `embed_tokens`,
  storage-shared, pair-identical), baselines reproduce BROCA exactly (134/285, 80/285), all 21
  configs ran with every restore wiring gate TRUE, sanity identities exact, verdict computed by the
  frozen rule. Roster artifact copied to `results/carrel_metrics.json` (unblinded once; grid filled
  in the result doc).
- Exit=1 AFTER the roster: `carrel_core.boot_R` asserted on bootstrap draw 292 of the CLOZE
  contrast (resampled lost margin exactly 0 — cloze loses only ~21 items, so a few resamples have
  before == after). Instrument-resolution issue, not wiring. The three cloze point values were not
  yet banked (bootstrap ran before the write) — lost with the crash.
- Fix (core): degenerate draws (lost ≤ 1e-9) are dropped and counted; CI VOID when > 10 % of draws
  are degenerate (frozen `CI_MAX_DEGENERATE`); the point estimate keeps its assert. Dry-run gained
  the 21-item, 1-item and 0-item cases. Job: point values are written BEFORE any bootstrap; new
  `--tail-only --best-band` mode (pair + baselines + MCQ re-check of the best-band hybrid, which
  must reproduce the roster's 81/285, + 3 cloze + 3 vision), roster untouched.
- Tail job launched as `results/carrel_tail` (budget 60 min). Predictions for it stand as logged in
  S1 (items 10–11); the roster outcome (distributed) does not change them.

## 2026-09-03 · S3 — tail unblinded once; program closed
- `results/carrel_tail` exit=0 (643 s job time on i-0261123f004a3018d, g6e.2xlarge). Baselines
  134/80 again; the band_16_22 hybrid re-measured 81/285 = the roster value (jobs bound).
- Cloze @band_16_22: after 105, before 126, hybrid 116 of 285 → R_cloze = 0.524 [0.000, 1.333]
  (0.15 % degenerate draws; CI valid under the S2 rule). Prediction 10 (R_cloze < 0.5) missed by one
  item — recorded, not rationalized. The letter axis (R = 0.019) and the content axis (0.52)
  dissociate under the same weight edit.
- RefCOCO acc@0.5 (n = 200): after 0.310 [0.245, 0.380], before 0.000, hybrid 0.000 → retention
  F = 0.00 [0, 0]; dynamic range 0.31 (valid). Prediction 11 (F < 0.3) landed: the transplant erases
  the installed skill while restoring none of the deleted one.
- Verdict unchanged: distributed. Grid filled 1:1 in the result doc; post-hoc seam/gauge reading
  labelled hypothesis-to-kill and handed to NOETHER. Artifacts copied into the repo; both jobs acked.
