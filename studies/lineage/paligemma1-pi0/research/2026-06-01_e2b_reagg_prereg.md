# E2b re-aggregation PRE-REGISTRATION (the decisive L17 check)

**Frozen BEFORE the number is seen.** This is a re-touch of a frozen result
([`2026-06-01_e2b_reuse_result.md`](2026-06-01_e2b_reuse_result.md)); per the follow-up task's hard gate,
the estimand + decision rule are committed + tagged (`pi-e2-reagg-prereg`) before `e2_reagg` is executed.
The author of these lines has **not** computed `a_pooled_exL17`. Geometry-only; no cross-generation numeric
comparison; no function claim.

## Frozen inputs (read-only, bit-identical to v2)
- `results/e2_lm_geometry/out/e2_geometry.json` (frozen extraction `pi-e1-instrument-freeze-v2` / git
  `0ca8dc16`; `reuse_estimators.py` sha256 `693a7d04…`). Its `per_tensor` list IS the frozen per-tensor
  table (no separate `e2_per_tensor.parquet` was emitted by the E2b run; the JSON `per_tensor` is the
  canonical frozen artifact). `e2_reagg` asserts the JSON's `summary.instrument_sha256 == 693a7d04…`
  prefix before re-aggregating — **no ΔW re-extraction, no model, no GPU, no hub.**
- Per tensor: `key`, `layer`, `type`, `frob_dW2`, and per-r `a`, `rho_L`, `a_band=[p2.5,p97.5]`,
  `haar_rho_L` — all frozen.

## Estimand (Deliverable A)
`a_pooled_exL17(r)` = energy-weighted mean of per-tensor `a` over the **126 tensors EXCLUDING the three
L17 MLP tensors** (`layer==17 ∧ type∈{down,gate,up}_proj`), weights = `frob_dW2²`, at **r=32 and r=64**.
Scored against `a_ub_exL17(r)` = the energy-weighted mean (same exL17 weights) of the frozen per-tensor
N1 a-band upper edge (`a_band[1]`, p97.5) — i.e. the SAME null, pooled over the same set.

Also (same pass, diagnostics): (1) graded exclusion `a_pooled` dropping the top-k `frob_dW2²` tensors for
k∈{0,1,2,3,5,10}; (2) MLP `a`-per-layer = energy-weighted `a` of {down,gate,up} at each layer 0..17 (r=32);
(3) all-of-L17 exclusion (drop L17 q/k/v/o too) as a sensitivity bound.

## Pre-registered decision rule (geometry-only) — frozen waterfall
Let `surv(r)` ≜ `a_pooled_exL17(r) > a_ub_exL17(r)`. Let `early_pos` ≜ (# of layers **0..16** whose
MLP-`a`-per-layer > 0) ≥ **13 of 17** (i.e. the MLP positive-sign is broad, not confined to near L17).

1. **`L17_readout_artifact`** if **¬surv(32) ∨ ¬surv(64)** (the signed-extend collapses INTO the N1 band
   at either resolvable r once L17-MLP is removed). → The result headline downgrades to **"non-rotation-
   random, mechanism unresolved"**; §1/§3 "MLP extends" is retracted to **"L17-MLP only, plausibly readout
   adaptation for the net-new action expert."**
2. **elif `backbone_wide_MLP_extend`** if **surv(32) ∧ surv(64) ∧ early_pos** → the MLP-extend survives the
   readout confound **as a geometric statement** (still N5-pending for task-specificity); §1/§3 framing stands.
3. **else `intermediate`** (survives the band at both r but the per-layer profile is not broadly positive,
   or surv at only one r) → report the curve; no strong claim; headline reads "extend-dominant but
   readout-vs-backbone-wide unresolved at Tier-1."

The verdict is computed by `infra/pg/e2_aggregate.py::decide()` (encoded here, frozen at this tag) and
emitted into `e2_reagg.json`; the result doc fold reports whichever branch fires verbatim.

## Deliverable B (also frozen here)
`by_type_a` = `diff_metrics.bootstrap_ci` over the **18 per-layer `a` values** per type (n=18, the SAME
resampling unit as the existing `by_type_rho_L`), seed 1337, at r=32 and r=64 — emitted into the re-frozen
aggregation so the result table's per-type signed-`a` CIs are no longer post-hoc. Re-tag the aggregation
code `pi-e2-reagg-v3`.

*Tagged `pi-e2-reagg-prereg`. Execute only after this commit is tagged.*
