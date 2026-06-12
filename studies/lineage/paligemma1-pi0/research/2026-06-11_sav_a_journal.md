# SAV-A lineage savings — journal (append-only)

Parent: program spec §7 + `2026-06-11_sav_a_prereg.md`. Worktree `../ntm-frozen-gemma-sav`,
branch `sav/lineage-savings` (base `w17/recovery-surface @ f5e48d6`). Firewall: Gemma-1
only; W17 contributes process + code, never numbers.

## Runbook DAG + live status

| # | stage | artifact | status |
|---|---|---|---|
| 0 | dry-runs (sav_verdict truth table + reuse suites) | `tests/test_sav_verdict.py` | pending |
| 1 | jobs written (preflight/controls/cell/unblind) | `jobs/sav_*.py` | pending |
| 2 | GPU preflight + wiring smoke | `results/sav_preflight_*` | pending |
| 3 | prereg → harness critic → freeze `sav-a-lineage-savings-prereg` | critic md + tag | prereg v1 drafted |
| 4 | controls (recipe on BASE; floors; δ bands) | `results/sav/controls.json` | pending |
| 5 | discovery pass (bucket, single seed) | S3 rows | pending |
| 6 | confirmation cells (48) → aggregator ONCE | `results/sav/metrics.json` | pending |
| 7 | figures + result + result critic + fold → program grid + SAV-B gate | result md | pending |

## Entries

### 2026-06-11 — SAV-A opened; prereg v1 drafted

- Worktree + venv created off sealed W17 head. Reuse surfaces verified by reading (not
  transcribed): `vlat_retention._extract_decoder` covers all four checkpoints incl. the
  sealed π0.5 S3 decoder path; `vlat_swapback.load_swapback_model` is the shell;
  `relearn`/`w16_probes`/`w17_verdict` cores carry over with their test suites.
- Prereg v1: m=6 ordering family (3 level + 3 drop tests) for the conserved/consumed/
  collapsed three-way; savings(c) = confirmation-half curve-AUC vs the shared random
  ladder; 48 pre-named confirmation cells ({PG1, π0, π0.5, random} × 4-point ladder × 3
  seeds); recipe re-validated on SAV's OWN positive control (W17 winner = candidate only);
  W16 re-scope + every W17 critic lesson pre-folded (scope sentence, n_half dual-space CIs,
  APPROXIMATE n=0 gate, committed finalizer, documented max-statistic δ, realized-length
  OOM smoke).
- Next: `sav_verdict.py` + truth-table tests, jobs, offline gate, harness critic, GPU
  preflight, freeze.

### 2026-06-11 — verdict module + 4 jobs + aggregator e2e; critic + preflight launched

- `sav_verdict.py` (savings-AUC bootstrap engine, m=6 family, precedence mapping) + 9
  truth-table tests — suite 139/139. Aggregator e2e on planted consumed-pattern rows:
  all 6 tests + precedence + instability override fired correctly.
- Jobs written: `sav_cell` (checkpoint extraction → swap-back shell → frozen-recipe adapter
  training → logit eval), `sav_controls` (scale arrays, recipe freeze on BASE, δ via the
  documented delta_eq construction), `sav_preflight` (VLAT cached-number reproduction,
  4-checkpoint extraction gates, realized-length r=512 memory smoke — the W17 OOM lesson),
  `sav_unblind` (committed aggregator; n_half dual-space; AUC secondaries labeled).
- π0.5 sealed decoder pinned: `s3://…/results/vlat_pi05_gate2/out/pi05_backbone_lm_sd.
  safetensors` (7.9 GB, 2026-06-08).
- LAUNCHED in parallel: GPU preflight (`results/sav_preflight_a1`, g6e) + SAV harness-critic
  agent + the W18 cite-verify agent (Zephyr_RMU claim-level mapping — the §3.7 gate item).

### 2026-06-11 — preflight a2 GREEN (exact cross-study reproduction); critic fold complete

- **Preflight a2 GREEN** (`results/sav_preflight_a2`, 1,426 s): BASE-shell full-split MMLU
  **40.97 vs VLAT-cached 40.97 → |Δ| = 0.00** (pinned key `checkpoints.base.mmlu_acc_pct`);
  extractions PG1/π0/π0.5 all strict-clean + finite (SHAs 35e4f46 / 25c379b / 7de6639,
  π0.5 from the sealed S3 decoder); zero-delta exact; realized-length r=512 smoke peak
  30.7 GiB; trainer loss 1.443→0.965. (Note: a1 failed fast on the unpackaged `results/`
  path — S3 support added; the successful a2 attempt packaged the already-folded worktree.)
- **Harness critic: 1 FATAL / 3 MAJOR / 11 MINOR — all folded** (suite 141/141):
  FATAL = inverted "pg1" case (every PG1 cell would crash; fixed + smoke below exercises
  PG1); M1 δ-units → δ_AUC = ‖w‖₂·δ_S for CI legs (raw δ_S for spread guard); M2 →
  items+seeds bootstrap (spec §7 contract; W17-M5 gap closed IN the engine); M3 →
  per-test voiding implemented (global non-result only when all six void); minors:
  ppl@16k, hash/correct_idx banking + asserts, recipe/sha constancy, n_half side labels +
  denominator fix, pinned VLAT key, named n0 comparators, checkpoint-grouped manifests,
  eager-cost honesty (envelope 20–28 GPU-h), strict hop-1 restored.
- Wiring smoke launched (`results/sav_smoke_a1`: controls --smoke → PG1 cell smoke).
  On green → freeze tag `sav-a-lineage-savings-prereg` → full controls.

### 2026-06-11 — wiring smoke GREEN → FREEZE; controls launched; manifests staged

- Wiring smoke 2/2 (1,001 s): controls --smoke → PG1 cell (the ex-FATAL path) clean;
  decoder sha matches preflight (35e4f46…).
- **PREREG FROZEN: tag `sav-a-lineage-savings-prereg` @ `61dc325`, 2026-06-11T18:55Z**
  (141/141 dry-runs; ledger verified; preflight |Δ|=0.00; smoke 2/2).
- Full controls launched (`results/sav_controls_a1`, budget 420): scale arrays, recipe
  freeze on BASE (W17-winner candidate), 6 random δ-source trainings, δ band.
- Cell manifests staged GROUPED BY CHECKPOINT (`sav_cells_{PG1,pi0,pi05,random}`,
  17/16/16/17 steps: discovery bucket + 3-seed confirmation ladders + n=0 rows) — fire on
  CONTROLS_OK across parallel g6e instances.

### 2026-06-11 — controls a1: RECIPE HALT by 0.03 nats; pre-stated ladder launched

- Controls a1 (launched attempt 3 after a genuine g6e capacity drought; 5,222 s): scale
  arrays GREEN (BASE 40.97 / FLOOR 24.45; denom 0.156/0.158 both halves — half the W17
  scale, as expected for the weaker Gemma-1 base), no-degradation floor 0.3873. **Recipe
  candidate B (W17 winner) FAILED the fit gate by 0.032–0.043 nats** (last-epoch CE
  0.832/0.843/0.834 vs ≤ 0.8) while no-degradation PASSED with +8.7 pts headroom
  (bucket 48.95–49.63 vs unprobed 40.97 — gentle QA training improves Gemma-1's intact
  side even more than Gemma-2's). Final-batch losses 0.42–0.74: still descending at 1
  epoch — the fit shortfall is a training-duration/LR effect at the weaker base, not a
  ceiling.
- Frozen HALT branch: `sav_recipe_search` launched (`results/sav_recipe_search_a1`) — the
  PRE-STATED remaining W17 ladder {A: 1e-5/1ep/α=r, C: 1e-5/1ep/α=2r, D: 2e-5/1ep/α=r,
  E: 1e-5/3ep/α=r}, BASE-shell only, same gates + selection rule. Controls a2 will re-run
  with the winner via the existing CLI overrides. Zero π-side exposure throughout.

### 2026-06-11 — recipe search: WINNER = E (1e-5 × 3 ep × α=r); controls a2 launching

- Ladder results (BASE-shell, bucket): A 0.866/49.21 (fit ✗); C 0.949/33.04 (✗✗ — α=2r
  harms Gemma-1 too); D 0.950/45.22 (✗); **E 0.075/48.48 (fit ✓, nodeg ✓ +7.5 pts)**.
  Winner by the frozen rule = E. Cross-architecture datum: on Gemma-2 (W17) E degraded
  (−3 pts) and B won; on Gemma-1 E preserves WHILE fitting — the intact-side dose-response
  is architecture-dependent. (1-epoch candidates are also penalized by the last-epoch-mean
  fit metric — their "last epoch" includes the warmup ramp; disclosed interpretation note.)
- Controls a2 launching with `--lr 1e-5 --epochs 3 --alpha-mult 1.0`; cell manifests will
  be REGENERATED at the E recipe before any cell fires.

### 2026-06-12 (UTC) — controls a2 GREEN (recipe E frozen); δ-width observation; cells firing

- Controls a2 (22,636 s): CONTROLS_OK. Recipe FROZEN: lr 1e-5, 3 ep, α=r. Scale arrays:
  BASE 40.97 / FLOOR 24.45 (ctx 24.63/25.37); denom 0.1555 bucket / 0.1578 confirmation.
  Positive control: 3/3 pass — but seed 1339 is an intact-side OUTLIER (bucket 39.44 vs
  48.48/49.95; CE 0.22 vs 0.075/0.079; nodeg margin only +0.7 pt). Random δ sources:
  23.6–27.4 (chance-band; 16k losses ~1.27 ≥ ln4 — the no-prior arm again never enters the
  label-fitting regime: the W17 recipe-conditionality scope sentence carries verbatim).
- **Pre-π-side observation (control data only; NO rule touched):** δ_S = 0.8496 — driven by
  the pos-1339 seed outlier through the frozen pooled-max construction (random-cell pairs
  alone are ≈0.08–0.17). Direction stated NOW: with δ_AUC = ‖w‖₂·δ_S ≈ 0.45, the
  equivalence-supported branches (H_conserved equality legs, H_collapsed level legs) are
  EASY to satisfy and carry their pre-registered "qualified bounded-difference" weight at
  full discount; the per-cell instability guard (spread > 0.85 S) is effectively toothless
  — both disclosed before any π-side number exists. Rejection legs (all six BH tests) do
  not use δ and are unaffected. Also a result-doc datum: recipe E on Gemma-1 has
  fat-tailed intact-side seed risk.
- Slim controls banked; 66 cells firing from the staged recipe-E manifests
  (`sav_cellsE_{PG1,pi0,pi05,random}`), checkpoint-grouped.

### 2026-06-12 — 66 cells executing (4 parallel pipelines, recipe E, 840-min budgets)

- First wave launched at 480-min budgets — recipe E's 3-epoch trainings triple the cell
  time (≈10 h/pipeline needed); killed at ~7 min in and relaunched at 840 (stale kill-trap
  STATUS markers rm'd per gotcha 7; fresh instances i-073bf…/i-0b0cd…/i-0380c…/i-0532c…,
  4 × g6e.2xlarge = full G quota). Blip-tolerant watchers armed on all four prefixes;
  reconciler heartbeat as backstop.
- On 4× green: sync 66 rows → `sav_unblind` aggregator (frozen m=6 + precedence; δ-width
  disclosure already on record) → result doc → result critic → fold → program §1 grid row
  + SAV-B gate decision.

### 2026-06-12 — retro entries (marked as such, per critic m5) + UNBLIND + fold: SAV-A SEALED

- RETRO: π0.5 pipeline died at step 16/16 (root-disk exhaustion — 15 × 7.4 GB sealed-decoder
  copies accumulated; `sav_cell` now unlinks after build); the s1339 cell re-ran whole under
  `sav_cellsE_pi05_fix` (intercurrent rule). RETRO: the second capacity drought delayed the
  840-min relaunch; first wave (480-min budgets) was killed at ~7 min — recipe E tripled
  cell time past the original budget.
- **UNBLIND (66 rows, frozen m=6 + precedence): H_collapsed (consumed-to-floor qualifier)**
  — savings PG1 +0.399 [0.293, 0.507] p_adj 0.002; π0 +0.047 ns; π0.5 +0.009 ns; drops
  PG1−π0 +0.352 and PG1−π0.5 +0.390 both sig; π0−π0.5 ns. PG1 n_half 2,891 lin / 2,397 log₂.
- **Result critic: 0F/4M/8m — folded** (`2026-06-12_sav_a_result_critic.md`): δ-guard
  counterfactual tabled (qualifier survives only under the inflated frozen δ); per-arm
  train-CE check decisive (π0 trains like random); n0 gates pass; headline re-scoped to the
  16k budget radius.
- Realized SAV-A compute ≈ 40 GPU-h; program cumulative ≈ 67 of 75–110.

## SAV-B (repr-predicts-latent, DISCOVERY) — opened 2026-06-12

### 2026-06-12 — prereg + harness + freeze + launch (same day)

- Units pinned: chain {PG1, π0, π0.5} (outcomes = SAV-A frozen confirmation cells,
  seed-mean, {1k, 16k}) + stratified N5C 10 (every-2nd of 24 by cached `frob_dW_total`,
  minus 2 mid-rank for budget): rsvqa-lr, okvqa, stvqa, science-qa, nlvr2, tallyqa,
  cococap, gqa, coco35l, refcoco-seg. Grid {1k, 16k} replaces spec's {1k, 8k}
  (frozen-artifact reuse; disclosed).
- Predictors frozen pre-outcome: L2-to-base, LMC barrier (grid bucket; base arm from
  frozen controls per-item), layer-9 top-16 wikitext subspace overlap (NEW); cached
  a64/rhoL as descriptive family (PG1/π0.5 median-imputed). Rule: SUPPORTED iff
  ΔLOO-R²(+overlap over L2+LMC) > 0 AND perm p < 0.10 on S(16k). n = 13 — DISCOVERY.
- Harness: `infra/pg/savb.py` (pure core) + savb_unit / savb_chain_predictors /
  savb_analyze. 8/8 weight-free tests; offline wiring gate green (controls keys, 48
  conf cells, 24 cloud members); analyzer end-to-end dry-run on synthetic rows → KILLED
  path executes correctly. Single-pass critic (DISCOVERY-disclosed), 10 findings
  folded/verified. Freeze `sav-b-pred-prereg` @ 2aa27a3.
- Launched 2 pipelines (exact G-quota fit): savb_exec_a = 5 units + chain_predictors
  (i-0cc1ce757b0a960ef, g6e.2xlarge, 900 min), savb_exec_b = 5 units
  (i-00d75548c2eca0045, g6e.2xlarge after one capacity retry, 820 min). Est. ~25 GPU-h.

### 2026-06-12 — SAV-B executed end-to-end + UNBLIND + critic fold: SEALED

- First wave FATAL at step 1 (bare `wikitext` repo-id rejected by hub URI parser) →
  `TE.WIKITEXT_REPO` fix (`49e440d`, mechanical, pre-science), fresh prefixes
  savb_exec_{a2,b2}; both pipelines green (6/6, 5/5; 12.8 GPU-h realized vs 24–28 est).
- **UNBLIND (frozen rule): H_repr-predicts-latent SUPPORTED (DISCOVERY)** —
  ΔLOO-R²(+overlap over L2+LMC) = +0.808 (base −0.303 → +0.505), perm p = 0.012 on
  S(16k); secondary S(1k) Δ = +3.43, p = 0.002; ρ(overlap) = +0.61 strongest single
  predictor both outcomes.
- **Critic fold (same-pass, pre-belief): scope cut to BETWEEN-REGIME.** Verdict path
  reproduced bit-identically; drop-{π0,π0.5} → Δ = −0.66 p = 0.17; drop-refcoco-seg →
  Δ = −1.01 p = 0.85; N5C-only ρ CI [−0.35, +0.96]. All gain lives in the 3 low-overlap
  units. Headline texture: L2 SATURATES within-family (340.0–341.2 across all 10 N5C +
  PG1) while overlap orders the three regimes with zero inversions (0.82–0.84
  recoverable / 0.61 floor-at-1k / 0.49–0.51 consumed).
- Result `2026-06-12_sav_b_result.md`; metrics `results/savb/savb_metrics.json`
  (sha 9ec02834); figures `savb_figures/` (post-fold). Program cumulative ≈ 85 GPU-h.
