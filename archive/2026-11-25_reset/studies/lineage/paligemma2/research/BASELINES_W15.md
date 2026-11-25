# BASELINES_W15 — recomputed comparators for the W15 carrier gate (§9.0 provenance)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **Provenance rule (prereg §0, CLAUDE.md baseline discipline).** Every comparator used
> in a W15 kill-threshold is RECOMPUTED here from its canonical artifact — never quoted
> from prose, memory, or a rendered figure-data summary (`figures/blog_data/*.json` is
> DERIVED, not canonical). Each row cites the source run-id + S3 path + the field key.
>
> - **Recomputed at:** worktree `w15/carrier-gate`, repo commit `1badf85` (2026-06-04).
> - **S3 account/profile:** `pg-lineage-769063704696` via `aws --profile fuelos` (read-only).
> - **Freeze SHA (§9.3):** filled when this file + the prereg are committed — see bottom.
> - **fp64 mandate:** every cited R_cap / R_eff was produced by the frozen fp64 SVD +
>   graft + bootstrap rig (e4_capability / w14_arm1); no recompute introduced new math.

---

## The five comparators (prereg §9.0 (a)–(e))

| # | comparator | recomputed value | canonical artifact (S3 path → field) |
|---|---|---|---|
| **a** | energy-order graft `R_cap` @ r*=512 (no-retrain, RefCOCO `<loc>`) | **0.0** | `results/e4_capreadout_sweep/out/e4_capability_sweep.json` → `tasks.refcoco.configs.rank512.R_cap` |
| | — corroborating second artifact | **0.0** | `results/eq1_r512_topk_s0/out/eq1_trained_adapter.json` → `init_eval.refcoco.R_cap` (label `no_retrain_rank_k`) |
| **b** | full-rank install ceiling (no-retrain rank-1024 `R_cap`; abs acc; PG2-pt CEILING acc) | **0.7974** (abs **0.2790**; CEILING acc **0.3499**) | `e4_capreadout_sweep` → `tasks.refcoco.configs.{rank1024.R_cap, rank1024.metric, CEILING.metric}` |
| **c** | cliff rank r* | **512** (R_cap = 0 at ranks {8,32,128,512}; 0.797 at 1024) | `e4_capreadout_sweep` → `tasks.refcoco.configs.{rank8,rank32,rank128,rank512,rank1024}.R_cap` |
| **d** | W14 R_eff range over the 182 base→pt decoder matrices | **min 713, max 2214** | `results/w14_arm1_q2_topk_r512_s0/out/construction_audit.json` → `per_matrix[*].R_eff` (n=182) |
| **e** | W11-A free-standing MMLU floor / ceiling (text-only) | FLOOR **24.68%** (0.2468) / BEFORE-ceiling **51.67%** (0.5167); base 52.89%; frozen denom **0.2700** | `results/w11_legA_controls/out/legA_controls.json` → `mmlu.{FLOOR,BEFORE,base}.acc`, `frozen_denominator_mmlu_acc` |
| | — blank-image MMLU (the in-distribution G_forget reference, prereg §4) | AFTER **23.86%** / BEFORE **48.83%** / FLOOR **27.08%**; `S_text_blankimg` **−0.148** | `results/w11_legA_diagnostic_v3/out/legA_diagnostic.json` → `blank_image_mmlu.{AFTER,BEFORE,FLOOR}` |

---

## Gate verdict (prereg §9.0)

**PASS.** The §9.0 premise — *"recomputed energy@r* must reproduce the cliff"* — **holds**:
energy-ordered no-retrain RefCOCO `R_cap` @ r*=512 = **0.0**, reproduced independently in
two canonical artifacts (the E4 capability sweep and the E-Q1 r512 init-eval). The matched
null anchors are also at the floor: `E_scale` (norm-only) `R_cap` = 0.0 and `N3_rank{8,128}`
(random matched-‖·‖_F) `R_cap` = 0.0. The capability is genuinely RefCOCO-`<loc>`-specific:
TextVQA energy-order installs normally (rank512 `R_cap` = 1.42), so the cliff is not a
generic no-retrain artifact. The W15 INSTALL question — *can a non-energy ordering install
where energy installs 0 at r*=512?* — is therefore well-posed against a real, reproduced 0.

**Feasibility note (load-bearing for the INSTALL null).** Every one of the 182 matrices has
R_eff ≥ 713 > 512 = r* (comparator d). The matched-norm random-rotation null is the W14
`inspan` construction (a rotation *inside* ΔW's top-R_eff span), which requires r ≤ R_eff —
**feasible for all 182 matrices at r*=512** (unlike W14's `oospan`, which was infeasible at
high R_eff). The null can be built at r*=512 with no matrix dropped.

---

## Frozen thresholds set from these anchors (prereg §6 / §9.0)

These are SET here from the recomputed anchors and become immutable at the §9.3 freeze.
Items marked `[PROPOSED → confirm at freeze]` are grounded in the anchors above but are the
user's to ratify before the freeze commit (they carry confirmatory weight).

- **δ_install** `[PROPOSED → confirm at freeze]` = **0.05 R_cap**. Rationale: the energy
  anchor and all matched nulls (E_scale, N3-random) sit at exactly 0.0, so any margin is a
  pure SESOI on RefCOCO `R_cap`. 0.05 R_cap ≈ 0.0175 absolute acc ≈ the smallest install
  resolvable above 0 at eval n=1975 (paired-bootstrap B=2000), and is below the emit-flip
  scale (a non-emitting → emitting policy change moves `R_cap` by ≫ 0.05). The INSTALL
  random-rotation null band (p95) is recomputed live at r*=512 in the §9.4 job; δ_install is
  applied ON TOP of that band, not on the point-0 anchor.
- **k (RETENTION top-edge fraction)** = **#largest-|M| edges capturing 50% of ‖M‖²_F per
  matrix** (headline; robustness 25%/75%). This is a frozen *definition*, not a recomputed
  number — implemented as `w15_carrier.energy_topk_count(M, frac=0.50)`. No anchor needed.
- **δ_retain** = **none as a fixed scalar**; the rule is `O < null_perm p5` with the paired
  cluster-bootstrap CI on `O` excluding `null_perm p5` AND `O < O(forget,|M|) p5` AND
  `O < O(install,|M|) p5` (prereg §6). The permuted-null band and the magnitude-overlap
  bands are computed live in §9.5; the threshold is the band, not a transcribed constant.
- **bootstrap / multiplicity** (inherited frozen, not recomputed): B=2000 paired bootstrap,
  seed=1337; ≥3 seeds with a seed-flip ⇒ `SEED-UNSTABLE = non-result`; non-waivable BH-FDR
  q=0.05 per declared family. (E-Q1 anti-pattern: the r*=512 trained graft was seed-unstable,
  `R_cap` 0.347 s0 vs 0.151 s1 — `eq1_r512_topk_s0` vs `_s1`; W15 carries the same gate.)

---

## Source-artifact registry (run-id → S3 → what it anchors)

| run-id (S3 `results/…`) | canonical file | anchors |
|---|---|---|
| `e4_capreadout_sweep` | `out/e4_capability_sweep.json` | a, b, c (no-retrain energy R_cap ladder + matched nulls) |
| `eq1_r512_topk_s0` | `out/eq1_trained_adapter.json` | a (corroboration: init_eval no_retrain), CEILING/FLOOR anchors, split_audit overlap=0 |
| `eq1_r512_topk_s1` | `out/eq1_trained_adapter.json` | seed-instability evidence (trained graft) |
| `e4_basept_v2` | `out/e4_compress_curve.json` | R_KL ladder (KL-closure ≠ capability; context, not a kill-threshold) |
| `w14_arm1_q2_topk_r512_s0` | `out/construction_audit.json` | d (per-matrix R_eff over the 182) |
| `w11_legA_controls` | `out/legA_controls.json` | e (text-only MMLU floor/ceiling + frozen denom) |
| `w11_legA_diagnostic_v3` | `out/legA_diagnostic.json` | e (blank-image MMLU = in-distribution G_forget reference) |

All S3 paths are under `s3://pg-lineage-769063704696/`.

---

## Cite-verify ledger (prereg §12, §9.0 — `feedback_cite_verify_gate`)

The §12 prior-art claims (LoRA-GA / EVA / Task Singular Vectors / Movement Pruning / Optimal
Brain Damage / Small-Singular-Values-Matter / intruder-dimensions, etc.) are tagged
`[ASSERTED → VERIFY]` in the prereg and are **NOT yet claim-level verified**. They are not
load-bearing for any §6 kill-threshold (only the recomputed numbers above are), so the §9.0
GPU-free gate does not block on them — but no §12 claim may enter the W15 **result doc**
until its arXiv-ID + claim mapping is verified (the GraftLM over-claim fixed a fabrication +
an inversion; same gate applies here). **Status: PENDING — to verify before result write-up.**

---

*Freeze SHA (§9.3): **`ae158c4`** (ae158c4bd3fdf01ff51f3a84054d900db5e0447d, 2026-06-04
16:33:48 -0500) — the commit freezing the prereg + this file + the W15 code, after §9.0–9.2
passed. The comparators above were recomputed at the pre-freeze worktree state (1badf85) and
carried into this freeze unchanged.*
