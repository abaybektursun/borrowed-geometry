# CTRLIFACE — result (OUTCOME-BLIND TEMPLATE — filled once, at unblind)

**Status:** TEMPLATE. Every cell below is filled 1:1 from the sealed-confirmation artifacts at unblind,
*whatever* the result (principle #2/#10 — nulls and uninterpretables reported, not buried). Numbers come
ONLY from `results/<ws>/metrics.json` + `controls.json` at the freeze SHA (principle #6 — recompute, never
transcribe). The headline is the **confirmation-half** estimate (principle #5). No number is quoted from
this doc's prose elsewhere; other docs recompute from the artifacts.

Prereg (frozen): `2026-07-01_control_interface_spec.md` · Journal: `2026-07-01_control_interface_journal.md`
Lineage firewall: PaliGemma-1 → π0.5 (Gemma-1, 18L). No numbers/axes shared with the PG2 study.

---

## Headline (filled at unblind)
_(one paragraph: the Axis-1 verdict H_interface/H_distributed with k* + depth, and the Axis-2 verdict
H_disjoint/H_shared, each with its confirmation-half RF/overlap + cluster-bootstrap CI + the null it beat.
Then the IFF-bar read: does it clear predictive ∧ novel ∧ practical, or is it diagnostic-only — stated
plainly.)_

## §11 prediction grid — filled 1:1 at unblind
| # | Hypothesis / quantity | Pre-registered prediction | Sealed result (value ± CI, null) | Verdict |
|---|---|---|---|---|
| 1 | H_interface vs H_distributed | `S_action` ablation craters control beyond energy-matched random (gap CI-lo > δ) at small `k*` | — | — |
| 2 | Dimensionality `k*` | measurement — report the value | — | — |
| 3 | Depth profile `RF(L)` | measurement — localized vs uniform | — | — |
| 4 | H_disjoint vs H_shared (overlap) | `o(S_action,S_text)` < matched-random overlap CI | — | — |
| 5 | H_disjoint causal cross-check | `RF_control(S_text)` high (ablating text dirs preserves control) | — | — |
| 6 | Shuffle control | structure collapses to random floor under basis-shuffle | — | — |
| 7 | Arm C (if reached) | freeze-`S_action` ≥ freeze-random on task success at lower cost | — | — |

## Controls ledger (filled at unblind — each gates a claim; §5)
| Control | Expected | Observed | Gate passed? |
|---|---|---|---|
| Positive (full-read ablation → control floors) | RF ≈ 0 | — | — |
| Positive (vision-stream ablation → control breaks) | control breaks | — | — |
| Null — equal-`k` random | RF high (artifact gate) | — | — |
| Null — equal-**energy** random (decisive) | RF high; gap = the headline | — | — |
| Shuffle (basis rolled across layers) | collapses to random floor | — | — |
| Identity (`k=0`) | RF ≈ 1 (harness inert) | — | — |
| Dynamic range (intact ≫ floor; P7) | intact success ≫ random-action floor | — | — |

## Frozen thresholds (set on control/discovery data BEFORE sealed unblind — record values + the calibration run)
`τ_low = —` · `τ_high = —` · `δ = —` · `k*-grid = {1,2,4,8,16,32,64,128}` · `floor = —` (measured random-action success)
Calibration run id + SHA: `—`

## Figure registry (§10; each figure = a number + CI + null; DISCOVERY/CONFIRMATORY tag)
| Fig | Claim it backs | Script | Inputs (hash) | Tag |
|---|---|---|---|---|
| F1 `RF_control(k)`: S_action vs equal-energy random vs identity (headline) | Axis-1 crater beats energy-null | `infra/aws_pg/jobs/ctrliface_figs.py` | metrics.json | — |
| F2 per-layer `RF_control(L)` depth profile | localized vs uniform | ″ | metrics.json | — |
| F3 `o(S_action,S_text)` vs matched-random null | Axis-2 overlap | ″ | metrics.json | — |
| F4 Arm-B 2×2 (ablate {S_action,S_text} × measure {control,text}) | disjointness mechanism | ″ | metrics.json | — |
| F5 proxy-vs-success validity scatter (ρ) | proxy-validity gate | ″ | metrics.json | — |

## Threats realised / scope (filled at unblind)
_(which pre-mortem branches fired (P1 dynamic-range, P3 proxy, P4 hook, P7 headroom, …), what re-scoping the
frozen rule triggered, and the honest external-validity scope — π0.5-only unless the π0 replication cleared
Gate-0 headroom; T-parity disclosure.)_
