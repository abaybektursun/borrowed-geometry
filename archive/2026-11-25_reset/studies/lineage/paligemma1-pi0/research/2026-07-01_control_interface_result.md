# CTRLIFACE — result (FILLED at unblind 2026-07-02)

**Verdict:** Axis-1 **H_distributed** (direction-specific but no low-rank interface); Axis-2 **H_shared**
(knife-edge; near-orthogonal + text read causally non-critical). **IFF-bar NOT cleared → DIAGNOSTIC.**
Artifacts: `results/ctrliface_{discovery,controls,confirm,stext,confirm_b,figs}` · freeze tag
`ctrliface-freeze-2026-07-01`. All numbers recomputed from `metrics.json`/`controls.json`.

**Status:** FILLED. Every cell below is filled 1:1 from the sealed-confirmation artifacts at unblind,
*whatever* the result (principle #2/#10 — nulls and uninterpretables reported, not buried). Numbers come
ONLY from `results/<ws>/metrics.json` + `controls.json` at the freeze SHA (principle #6 — recompute, never
transcribe). The headline is the **confirmation-half** estimate (principle #5). No number is quoted from
this doc's prose elsewhere; other docs recompute from the artifacts.

Prereg (frozen): `2026-07-01_control_interface_spec.md` · Journal: `2026-07-01_control_interface_journal.md`
Lineage firewall: PaliGemma-1 → π0.5 (Gemma-1, 18L). No numbers/axes shared with the PG2 study.

---

## Headline
**Axis-1 (the MDE) — `H_distributed`, but the read is direction-specific, not random.** On the SEALED
suites (goal + libero_10), ablating the rank-`k` action-sensitivity subspace `S_action` of the π0.5
Gemma-1 backbone (entering layer 14) craters robot control **monotonically** — RF 0.95→0.85→0.65→0.40→0.30
as k=1→4→16→64→128 — while an **energy-matched random** subspace of the same rank leaves control intact
(RF ≈ 1.0 throughout). The S_action−random gap at k\*=16 is **0.40 [0.095, 0.667]** (cluster-bootstrap over
tasks; ci-lo > 0 ⇒ S_action beats the decisive null), and shuffle collapses to the random level (1.09).
So the controller's backbone read is genuinely **direction-specific and action-load-bearing** — not a random
or energy artifact. **But it is NOT a low-rank "control interface":** no small `k` floors control (the frozen
crater bar τ_low=0.163 is not met even at k=128, RF 0.30; gap ci-lo 0.095 < δ 0.312 at k\*), and the depth
profile is diffuse (early L0 + mid L9–14 matter; L3/L15 do not). By the frozen rule this is **H_distributed**:
the low-rank-interface hypothesis is falsified.

**Axis-2 (disjointness from the text pathway) — `H_shared` by the strict rule, but near-orthogonal.**
`o(S_action,S_text)` @ L14/k16 = **0.011**, a hair above the matched-random null (mean 0.008, p95 0.0089) —
so NOT below-chance-separated ⇒ H_shared. Yet the subspaces are near-orthogonal in absolute terms (principal
cosines 0.19→0.002) and the causal cross-check PASSES: ablating `S_text` leaves control intact (RF **1.22**
[1.05,1.5], success 0.92 ≥ intact 0.75). So the text-sensitivity read is causally non-critical to control
(matching N5a/PCR/RFP: text deleted while control survives), and geometrically almost-but-not-quite disjoint
from S_action (the 0.002 margin above the null is within the n=4-task noise). Reported per the frozen rule;
qualification disclosed, no post-unblind reinterpretation.

**IFF-bar read (predictive ∧ novel ∧ practical):** the practical leg — "freeze a small backbone subspace and
adapt the rest" — **does not open** (there is no low-rank handle; only the full/high-dim read is load-bearing).
The finding is **exploratory-strong / diagnostic**: it NAMES a real structure — a *direction-specific but
distributed* backbone read the controller depends on, cleanly separable from a matched-random subspace — but
does not clear the practical bar. Reported per the frozen rules (no post-unblind reinterpretation).

## §11 prediction grid — filled 1:1 at unblind
| # | Hypothesis / quantity | Pre-registered prediction | Sealed result (value ± CI, null) | Verdict |
|---|---|---|---|---|
| 1 | H_interface vs H_distributed | `S_action` ablation craters control beyond energy-matched random (gap CI-lo > δ) at small `k*` | at k\*=16,L14: RF_saction **0.65** [0.38,0.91], RF_random_energy **1.05**; gap **0.40** [0.095,0.667] (ci-lo>0 ⇒ beats null) — BUT RF_saction 0.65 > τ_low 0.163 (no crater) & gap ci-lo 0.095 < δ 0.312 | **H_distributed** (direction-specific, not low-rank) |
| 2 | Dimensionality `k*` | measurement — report the value | RF_saction(k) monotone: **0.95/0.85/0.65/0.40/0.30** at k=1/4/16/64/128 — NO k reaches τ_low (even k=128→0.30); random_energy ~1.0 throughout | high-dim / no low-rank `k*` |
| 3 | Depth profile `RF(L)` | measurement — localized vs uniform | at k=16: L0 **0.50**, L9 0.80, L12 0.75, L14 **0.65**; L3 1.15, L15 1.00 (some layers unaffected) | diffuse, NOT localized |
| 4 | H_disjoint vs H_shared (overlap) | `o(S_action,S_text)` < matched-random overlap CI | overlap **0.011** vs matched-random null mean 0.008 / p95 **0.0089** — a hair ABOVE the null (cosines 0.19→0.002, near-orthogonal) | **H_shared** (knife-edge; overlap ≥ null by 0.002) |
| 5 | H_disjoint causal cross-check | `RF_control(S_text)` high (ablating text dirs preserves control) | RF_control(S_text) **1.22** [1.05,1.5] (succ 0.92 ≥ intact 0.75) | ✅ text ablation preserves control |
| 6 | Shuffle control | structure collapses to random floor under basis-shuffle | RF_shuffle **1.09** ≈ RF_random_k 1.0 (both preserve control) | consistent (≈ random) |
| 7 | Arm C (if reached) | freeze-`S_action` ≥ freeze-random on task success at lower cost | NOT REACHED (gated on H_interface; the low-rank interface is falsified) | n/a |

## Controls ledger (filled at unblind — each gates a claim; §5)
| Control | Expected | Observed (`results/ctrliface_controls`, discovery suites, L14/k16) | Gate passed? |
|---|---|---|---|
| Positive (full-read mean-replace @L14 → control floors) | RF ≈ 0 | RF **0.062** [0.0,0.2] (succ 0.056) | ✅ teeth |
| Positive (vision-stream ablation → control breaks) | control breaks | NOT RUN (backbone-residual harness only) | disclosed limitation |
| Null — equal-`k` random | RF high (artifact gate) | RF **1.00** [0.91,1.10] | ✅ |
| Null — equal-**energy** random (decisive) | RF high; gap = the headline | RF **1.03** [0.91,1.17] (confirm ~1.05) | ✅ (the crater is NOT an energy artifact) |
| Shuffle (S_action basis rolled across layers) | collapses to random floor | RF **1.09** [1.03,1.18] ≈ random | ✅ |
| Identity (`k=0`) | RF ≈ 1 (harness inert) | RF **1.00** [1.0,1.0] | ✅ |
| Dynamic range (intact ≫ floor; P7) | intact success ≫ floor | intact **0.833** (confirm) / 0.889 (controls) ≫ floor **0.0** | ✅ P7 ok |

## Frozen thresholds (set on control data BEFORE sealed unblind)
`τ_low = 0.163` · `τ_high = 0.9` · `δ = 0.312` · `k-grid = {1,4,16,64,128}` (feasible sealed subset) ·
`floor = 0.0` (dead-backbone: mean-replace ALL 18 layers → no-backbone-info; measured, not assumed) ·
provisional `L*=14, k*=16` (discovery proxy). Calibrated from the control curve: `null_rf=1.0` → τ_high=0.9,
`pos_rf=0.0625` → τ_low=0.163, δ=(null−pos)/3=0.312. Calibration run: `results/ctrliface_controls` @ tag
`ctrliface-freeze-2026-07-01` (frozen instrument; recompute from `controls.json`).

## Figure registry (§10; each figure = a number + CI + null; DISCOVERY/CONFIRMATORY tag)
All at `s3://pg-lineage-769063704696/results/ctrliface_figs/out/` (PNG+PDF; merged-metrics sha `7cc8fac5`).
| Fig | Claim it backs | Script | Inputs | Tag |
|---|---|---|---|---|
| F1 `RF_control(k)`: S_action vs energy-matched random vs identity (headline) | Axis-1: S_action craters (0.95→0.30) beating the energy-null (~1.0) | `infra/aws_pg/jobs/ctrliface_figs.py` | confirm/metrics.json | CONFIRMATORY |
| F2 per-layer `RF_control(L)` depth profile at k=16 | diffuse, not localized | ″ | confirm/metrics.json | CONFIRMATORY |
| F3 `o(S_action,S_text)` vs matched-random null | Axis-2: overlap 0.011 vs null p95 0.0089 | ″ | confirm_b/metrics.json | CONFIRMATORY |
| F4 Arm-B 2×2 (RF: {S_action,S_text}×control; text cells N/A per P6) | disjointness (S_action craters, S_text does not) | ″ | confirm_b/metrics.json | CONFIRMATORY |
| F5 proxy-vs-success validity scatter | — | ″ | — | SKIPPED (minimal proxy: no paired proxy↔success set) |

## Threats realised / scope
- **P4 (hook point) — fired hard, resolved.** π0.5's `PaliGemmaWithExpert` runs a custom fused forward
  (`compute_layer_complete`, submodule calls) at TRAINING and a *different* standard `language_model.forward`
  at INFERENCE. Layer-module forward hooks never fire → the Gram uses a monkeypatch on `compute_layer_complete`
  (Path-3) and the rollout uses `forward_pre_hook`s on `layers[L]` (Path-1); the positive control (RF 0.06) +
  the proxy `D_saction≫D_random` verify both fire on the right residual (entering layer L).
- **P7 (dynamic range) — passed.** intact 0.83 ≫ dead-backbone floor 0.0.
- **P3 (proxy) — re-scoped as pre-registered.** The full K_GRID×18L rollout proxy was ~2300
  `predict_action_chunk` calls (infeasible); replaced by a single-k L-selection proxy + the sealed rollout
  k-sweep as the direct headline (the P3 fallback). Proxy was diagnostic-only (validated the ablation reaches
  inference); no proxy-validity ρ scatter (F5 skipped).
- **Firewall re-scoped (data reality, disclosed).** `HuggingFaceVLA/libero` is combined with no per-episode
  suite tag → S_action estimated on ALL demos (Gram sees demo actions, not rollout success → no leakage); the
  discovery/confirmation firewall is at the ROLLOUT-suite level (controls calibrate on spatial+object; sealed
  confirmation on goal+libero_10). Frozen decision rules unchanged.
- **Power / external validity.** Sealed confirmation n=4 tasks/suite × 6 episodes (goal+libero_10); wide CIs
  (e.g. gap [0.095,0.667]). Coarse k-grid {1,4,16,64,128} + depth-stride 3 (compute-bound). **π0.5-only** —
  π0_base replication not run (zero-shot LIBERO headroom unproven; contingent, per freeze). T-parity: S_action
  = obs-forward, S_text = text-forward (swapback), both ⊂ the same R^2048 at L (overlap well-defined). Verdict
  robustness (H_distributed direction, RF(k) monotone crater beating the energy-null; H_shared knife-edge) is
  qualitative and would benefit from more tasks/episodes + a finer k-grid — a scale-up, not a re-freeze.
