# E2b follow-up task — the decisive L17 check, the `by_type_a` re-freeze, and figure regen

**For the executing agent. 2026-06-01. Derived from the 4-lens verification of
[`2026-06-01_e2b_reuse_result.md`](2026-06-01_e2b_reuse_result.md).** Three deliverables, **all pure
re-aggregation over the already-frozen per-tensor output + plotting — NO ΔW re-extraction, NO model load,
NO GPU, NO hub.** The expensive extraction stays frozen at `pi-e1-instrument-freeze-v2` / git `0ca8dc16`;
this task adds *aggregate* fields and figures and re-tags only the aggregation code.

> **FIREWALL (unchanged).** Everything below is geometry-only. The L17 check decides *readout-artifact vs
> backbone-wide* **within geometry** — it does **not** touch function. Stamp every new number/figure
> "geometry only — computation untested." Do not compare across the Gemma-1/Gemma-2 boundary.

## Inputs (read from S3; do not recompute)
- `s3://pg-lineage-769063704696/results/e2_lm_geometry/e2_per_tensor.parquet` — the frozen per-tensor table.
  Required columns (verify present; fail-loud if absent): `key`, `layer_idx` (0..17), `matrix_type`
  (q/k/v/o/gate/up/down_proj), per-`r` `a` and `rho_L`, and the energy weight (`frob_dW2` or `frob_dW2_sq`).
- `s3://…/results/e2_lm_geometry/e2_geometry.json` and `e2_nulls.json` — for the frozen per-`r` N1 `a`-band
  (`a_ub`, `a_lb`) and the pooled Haar-p95, so the new pooled-`a`-sans-L17 is scored against the SAME null.
- The frozen instrument: `infra/pg/reuse_estimators.py` (sha256 `693a7d04…`), `infra/pg/gain_routing.py`
  (`c7389652…`), `infra/pg/e2_lm_geometry.py` @ `0ca8dc16`; `infra/pg/diff_metrics.py::bootstrap_ci`.

## DELIVERABLE A — pooled signed-`a` with L17-MLP excluded (the decisive, free check)

**Pre-register this analysis + the decision rule BEFORE running** (commit the analysis script + this rule,
tag it, THEN execute — do not tune after seeing the number).

**Estimand.** `a_pooled_exL17(r)` = energy-weighted mean of per-tensor `a` over **all 126 tensors EXCLUDING
the three L17 MLP tensors** (`layer_idx==17 ∧ matrix_type∈{down,gate,up}_proj`), weights = `frob_dW2²`,
at **r=32 and r=64** (the power-resolvable r). Report alongside the full `a_pooled` (+0.72 / +0.71) and the
frozen N1 `a`-band (`a_ub`) at each r.

**Also compute (cheap, same pass), to distinguish "L17-specific" from "high-energy-specific" from
"backbone-wide":**
1. **Graded exclusion:** `a_pooled` excluding the top-k highest-`frob_dW2²` tensors for k = 0,1,2,3,5,10.
   (If the signal dies after dropping a handful of high-energy tensors → energy-artifact, not backbone-wide.)
2. **MLP `a`-per-layer profile:** the energy-weighted `a` of {down,gate,up}_proj at **each** layer 0..17,
   at r=32. (Positive across all 18 layers → backbone-wide MLP-extend; positive only near L17 → readout.)
3. **All-of-last-layer exclusion:** also report `a_pooled` excluding all of L17 (q/k/v/o too), as a
   sensitivity bound.

**Pre-registered decision rule (geometry-only):**
- If `a_pooled_exL17(r) > a_ub(r)` at **both** r=32 and r=64 **and** the MLP-`a`-per-layer profile is
  positive across most layers → **MLP-extend is backbone-wide** (survives the readout confound *as a
  geometric statement*; still N5-pending for task-specificity).
- If `a_pooled_exL17` collapses **into** the N1 band at r=32/64 → **the signed-extend is an L17(-readout)
  artifact**; the result headline downgrades to **"non-rotation-random, mechanism unresolved"** and the
  §1/§3 "MLP extends" framing is retracted to "L17-MLP only, plausibly readout adaptation."
- Intermediate (survives at one r, or weak) → report the curve; no strong claim.

**Fold the verdict back into `2026-06-01_e2b_reuse_result.md`** (§1 headline qualifier, §3 N5-independent
bullet, §4 Step-0) — replacing the current "not yet computed" placeholders with the actual number + rule
outcome.

## DELIVERABLE B — `by_type_a` bootstrap CIs, inside a re-frozen instrument

The per-type signed-`a` CIs in the result table are currently **post-hoc** (the frozen
`e2_lm_geometry.py` emits only `by_type_rho_L` CIs + one pooled-over-126 `a` CI). Make them provenance-clean:
- Add a `by_type_a` aggregation to `e2_lm_geometry.py`: for each `matrix_type`, `bootstrap_ci` over the
  **18 per-layer `a` values** (n=18 — the SAME resampling unit already used for `by_type_rho_L`), seed
  pinned, at r=32 (and r=64 for completeness). Emit `summary.aggregation['32'].by_type_a = {type:{point,lo,hi}}`.
- **Re-run the aggregation step ONLY** on the existing `e2_per_tensor.parquet` (NOT the SVD/extraction —
  the per-tensor `a` values are already frozen). Re-tag the aggregation code as
  **`pi-e2-reagg-v3`** with its new git SHA; the extraction provenance remains `…-v2 / 0ca8dc16`.
- Confirm the re-frozen `by_type_a` CIs **reproduce** the table values (up `[+0.90,+0.99]`, gate
  `[+0.54,+0.94]`, o `[+0.49,+0.88]`, down `[+0.33,+0.71]`, v `[+0.06,+0.56]`, q `[−0.49,+0.07]`, k
  `[−0.43,+0.06]`). If any shifts enough to move a CI across 0 (esp. q/k), update the result table + the
  sign-ambiguity reading. Drop the "post-hoc" caveat from §1 once the field exists in the re-frozen JSON.

## DELIVERABLE C — regenerate the three stale figures (+ one new)

Figures currently predate the post-critic fold. Rebuild from the corrected map / re-frozen JSON:
- **fig5** — read verdict strings from the CORRECTED per-`r` map, not the stale `headline_bin_per_r` dict:
  **r8 = "ρ_L-only / signed INCONCLUSIVE (G-power)"** (hatched, *not* a named waterfall bin), **r16 =
  "extend (borderline, a-hw=0.500)"**, r32/r64 = "extend". Title must not print `r8:partial_reuse`.
- **fig4** — add on-panel caveat: *"FT#1 in Gemma-1-2B basis, FT#2 in PaliGemma-1 basis; each z-scored vs
  its OWN N1 null — NOT numerically comparable across hops; no declining-gain trend implied,"* or split into
  two separate-axis panels.
- **fig2** — add a **per-type signed-`a` panel** (the new `by_type_a` CIs) so the load-bearing sign claim is
  figure-backed; annotate that k/v have `d_out=256` (null ≈ 0.125) so their tall ρ_L is **near-null, not
  high enrichment** (show enrichment = ρ_L/null alongside absolute ρ_L).
- **fig6 (new)** — Deliverable-A visuals: MLP `a`-per-layer profile (0..17, the L17-vs-backbone-wide story)
  + `a_pooled` vs `a_pooled_exL17` vs the N1 band, at r=32/64.

Every panel: provenance footer (run-id · re-agg SHA `pi-e2-reagg-v3` · GEOMETRY-ONLY).

## Runnable contract
AWS `pg`, CPU r-family (Modal unavailable — no credits):
```
pg run infra.aws_pg.jobs.e2_reagg --type r7i.2xlarge --no-weights --args "--seed 1337" --budget-min 30
```
Pure CPU: reads the parquet/JSON from S3 (instance profile grants bucket access), pandas/numpy/matplotlib,
no model, no hub (no `hf_online_setup` needed). `--out` is the wrapper-appended local dir; write
`e2_reagg.json` + the rebuilt figures to it (harness syncs to `results/e2_reagg/`). Fail-loud, no try/except.

## Discipline gates
1. **Pre-register A's decision rule before executing** (commit + tag the analysis script first). This is a
   re-touch of a frozen result — the rule must be frozen before the number is seen.
2. **Re-aggregation only** — assert the per-tensor `a`/`rho_L` values read from the parquet are bit-identical
   to the v2 freeze (no silent re-extraction). Extraction provenance stays `…-v2 / 0ca8dc16`.
3. **Firewall** — geometry-only stamp on every new number/figure; no cross-generation numeric comparison.
4. **Regenerate ALL figures from the corrected map; every reported CI must live in the re-frozen JSON**
   (no post-hoc CIs) — the two traps this whole follow-up exists to fix.
5. **Fold A's outcome + B's confirmed CIs back into `2026-06-01_e2b_reuse_result.md`**, then drop the
   "post-verification status" banner's pending items as they close.
6. After this closes: Tier-2 routing is **N5 first** (architecture-intrinsic matched-FT null) → N6 → function
   arm / function-ranked PRIMARY. The L17 check gates whether the MLP-extend prediction is even worth
   carrying into N5.
