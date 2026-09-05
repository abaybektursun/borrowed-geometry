# Destroy-Direction Diagnostic — REPORT

**Spec:** `research/2026-05-27_destroy_direction_diagnostic_spec.md`
**Run:** B200 (sm_100), torch 2.12.0/cu130. Code branch `exp/destroy-direction` (parent d858d05).
**B = 1024, N_BATCHES = 100, d = 5376.** Artifacts: `result.json`, `raw.npz`, `figures/`.

## Verdict (pre-registered §1 rule, applied without reinterpretation)

**decision_df = 5.55 ⇒ ABANDON** the manifold-preservation branch.
(df ≥ 0.80 ⇒ ABANDON: the converged control objective destroys the borrowed
geometry ~as much as / more than a random direction.)

Per-task split — both agree, no straddle:
- cube-double-task1 (optimal heads): **df = 6.29**
- scene-play-task1  (optimal heads): **df = 4.80**

## All 6 configs

| # | task | substrate | heads | df = mean(R_real)/mean(R_rand) | per-head v/q/π |
|---|------|-----------|-------|------|------|
| 0 | cube  | pretrained | optimal | **6.29** | 6.14 / 6.55 / 6.19 |
| 1 | scene | pretrained | optimal | **4.80** | 4.90 / 5.82 / 3.69 |
| 2 | cube  | pretrained | random  | 0.35 | 0.15 / 0.12 / 0.77 |
| 3 | scene | pretrained | random  | 0.26 | 0.06 / 0.27 / 0.44 |
| 4 | cube  | shuffled   | random  | 0.37 | 0.18 / 0.16 / 0.77 |
| 5 | scene | shuffled   | random  | 0.25 | 0.04 / 0.25 / 0.48 |

## Key finding — the destruction is TRAINING-INDUCED, not intrinsic

- **Optimal (trained) heads:** df ≈ 5–6 ≫ 1 — the control gradient destroys the
  Gram far more than a random step.
- **Random (untrained) heads:** df ≈ 0.26–0.35 (< 1, and below the 0.40
  GREENLIGHT line) — the gradient is geometry-*preserving*.

So the control↔geometry conflict is **not inherent to the IQL objective**; it
**emerges as the readout specializes**. Preservation methods would fight the
*converged* solution, which predicts/explains the MPS null result. (Implication
worth following: preservation may be viable early in training, not late.)

- **Gemma-specificity (random-head regime):** shuffled ≈ pretrained
  (cube 0.37 ≈ 0.35; scene 0.25 ≈ 0.26) ⇒ in the random-head regime the
  (non-)destruction is generic, not Gemma-specific. The optimal-head case has no
  matched shuffled control (heads are trained on the pretrained slice), so
  Gemma-specificity of the *destruction* is not isolated here.
- **π vs v/q:** under random heads π destroys most (df ≈ 0.44–0.77); under
  optimal heads the value/critic taps dominate (df up to 6.5).

## Gate / calibration status

- **GATE S2 (shuffled control):** PASS — per-matrix mean/std preserved (exact permute).
- **GATE S3 (R_iso ≈ 0):** PASS on all 6 configs after computing the destruction
  math in fp64 (see deviations). R_iso ≈ 5e-5–2e-4, ≪ 0.10·R_rand.
- **eps-stability:** R_real agrees within ±10% across eps ∈ {1e-2,1e-3,1e-4} (F4).
- All R_iso self-checks pass per config.

## Deviations from spec (documented; none change the df/verdict)

1. **Head tap.** Spec assumes one H; the architecture has three (enc_v/enc_q/enc_pi)
   and `total = v+c+a` sends gradient into each independently (cross-terms no_grad).
   df = mean over the three taps; per-head reported. Statistic (`destruction_ratio`,
   `df`) unchanged — applied to the 3 real taps.
2. **fp64 destruction math.** Spec said fp32 (to avoid bf16 corrupting the Gram).
   The fp32 `H@Q` matmul roundoff floored R_iso at ~1.7e-3 and failed GATE S3 by a
   hair. fp64 (uniform higher precision, not mixed) drops R_iso to ~5e-5. R_real/
   R_rand are dominated by real signal (≫ floor) so **df is unchanged** (verified
   locally and on B200). User-approved (principled, result-neutral).
3. **Exact-rotation R_iso anchor.** `H @ matrix_exp(−ε·A)` (exact isometry) instead
   of the linear `H − ε·H@A` step. R_iso is the calibration anchor only — never
   enters df. User-approved.

## Caveats

- **bf16 cross-run nondeterminism.** Sanity losses / df vary slightly across B200
  container instances (config-0 df ranged 6.25–6.68 at N=3; 6.29 at N=100). Verdict
  is robust: df ≈ 5–6 ≫ the 0.80 threshold, and within a run all configs share the
  same forward so relative comparisons are exact.
- `result.json:"commit"` = "unknown" (the launcher's GIT_SHA env did not cross into
  the Modal container). Authoritative code = branch `exp/destroy-direction`.

## Cost

Six short B200 jobs (preflight + smokes + full), each ~2–4 min including one-time
image build + a one-time OGBench download cached to the volume. Well under the
$10 ceiling; the full decision run is a single load-once container.
