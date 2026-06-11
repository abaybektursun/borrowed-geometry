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
