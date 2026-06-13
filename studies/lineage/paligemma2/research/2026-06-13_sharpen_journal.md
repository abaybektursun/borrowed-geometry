# SHARP journal — post-program sharpeners (rank gate + π0 asymptote)

### 2026-06-12 — prereg + freeze + launch (same evening as program close)

- Operator directive: two claim-protecting extensions — (1) close the W17 rank-gate
  bracket (64,512] with r ∈ {128,256} confirmation cells; (2) pressure-test SAV-A
  consumed-to-floor at n=64k (π0 + random arms, 3 seeds).
- Frozen rules in `2026-06-13_sharpen_prereg.md` (tag `sharpen-prereg` @ 4a56e28):
  SHARP-1 m=2 BH (S≥0.5 per rank) → mechanical bracket incl. MONOTONICITY HALT;
  SHARP-2 m=2 BH (T_sav64, T_trend) → 5-way verdict map (SLOWER-NOT-TERMINAL /
  LEAK-ONLY / STATIC-SAVINGS / TERMINAL-CONFIRMED / INDETERMINATE).
- Harness: `infra/pg/sharpen.py` pure core (items+seeds via `_boot_draws`, W18
  cross_test pattern) + `sharp_unblind.py` (ONE read, both blocks); 5/5 weight-free
  tests; offline dry-run on real controls + synthetic cells exercised both paths.
  Cells run UNMODIFIED frozen instruments (`w17_cell` recipe B / `sav_cell` recipe E).
- Gotcha logged: zsh 1-indexed arrays silently fed P1 the wrong `--budget-min`
  (420 for a ~600-min pair) — killed at ~2 min, relaunched at 760. P0 capacity
  drought: 9 dry attempts across two loops before landing.
- In flight: P0 = 6 rank cells (i-02c085c3ebca093f6, 420 min); P1/P2/P3 = one
  {pi0, random} 64k pair per seed (i-0d95293becb41ff68 / i-0a141f4ad6cba6682 /
  i-034a93d366f318fd9, 760 min each). Est. ≈ 29 GPU-h.

### 2026-06-13 — both pipelines green → UNBLIND (one read) → critic fold: SEALED

- All 12 cells landed (P0 6 rank @ 2.9h; P1–P3 6 asymptote @ ~7.6h each). One read via
  `sharp_unblind`; both verdict paths reproduced bit-identically in the critic pass.
- **SHARP-1: gate ∈ (64,128] — W17 "only r512" OVERTURNED.** r128 S=0.627, r256 S=0.618
  (both BH-sig, confirmation half); flat to r512 (0.646); dead at r64. Storage constant
  ~128, not ~512. Fit CE 0.92–0.96 (>0.8 line, ≪1.38 no-prior) — recovery without full
  fit; lower edge cross-half (r64 bucket) disclosed.
- **SHARP-2: SLOWER-NOT-TERMINAL — SAV-A "consumed-to-floor" RE-SCOPED.** π0 64k S=0.360,
  +0.238 vs random@64k (paired, BH-sig) and +0.211 vs π0@16k (BH-sig). Train-CE crossover
  1.229→0.913 (vs random pinned 1.38) independently confirms: π0 becomes a capability-
  present fit past a 16k–64k data threshold. Descriptive n_half ≈ 160k (~55× PG1); the
  confirmation-grade claim is "n_half > 64k, finite."
- Both sharpeners corrected a prior claim — the point of running them. SAV-A 16k verdict
  stands as frozen; the cross-radius reading flips destroyed→re-priced. W18 untouched.
- Result `2026-06-13_sharpen_result.md`; metrics sha 853f9358; figures `sharpen_figures/`.
  SHARP ≈ 26 GPU-h. Fleet empty.
