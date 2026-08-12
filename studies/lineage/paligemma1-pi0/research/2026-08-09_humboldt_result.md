# HUMBOLDT — executor completion report

> **Status: IN PROGRESS.** Sections marked `[CLOSEOUT]` are filled from artifacts when the last arm
> lands and the critic pass has folded. Everything else is final as of the freeze.
>
> **Zero interpretation** (§0.1, §6). This report contains gate outcomes, a coverage table, the
> anomaly log, and pointers. It contains no claim about what any number means. HUMBOLDT has no
> hypotheses and produces no verdicts; the atlas is DISCOVERY-grade by construction (§7), and every
> pattern found in it is a hypothesis-to-kill requiring a successor confirmatory spec on fresh data.

- Spec: `2026-08-09_humboldt_program_spec.md`
- Frozen catalog: `2026-08-09_humboldt_catalog.md`
- Execution journal (append-only, from day one): `2026-08-09_humboldt_journal.md`
- Realised runbook: `2026-08-09_humboldt_runbook.md`
- Critic brief (validity only): `2026-08-09_humboldt_critic_brief.md`
- Freeze: tag `humboldt-freeze` @ `8baef9a827ee55eb2a40d53e2f2447a6df947808`, 2026-08-12T04:37:41Z
- Worktree/branch: `../ntm-frozen-gemma-humboldt` / `science/humboldt`
- Artifacts: `s3://pg-lineage-769063704696/humboldt/`

## 1. What was frozen

The RECORDING PLAN (§6): the statistic catalog, the objects, the twin battery, the corpus manifest,
the G-gate tolerances, and the B4 ε-calibration rule. No hypotheses — there are none.

## 2. Deviations from the literal spec text

Every one was decided BEFORE the freeze, on evidence, and is journaled with the evidence that forced
it. None is a post-hoc reinterpretation.

| # | Deviation | Why |
|---|---|---|
| C1 | Cross-type principal angles cover **15** type-pairs, not 21 | `down_proj`'s input space is ℝ^16384; the other six are ℝ^2048. Angles across different ambient dimensions are undefined. Same-ambient pairs that read DIFFERENT activation tensors carry `cross_space=true`. |
| C2 | Phase-B e_U is read at each bank's **native site**, not one site for all | A `gate_proj` bank lives in the post-post-attn-LN residual and an `o_proj` bank in the attention output; reading them at the pre-q/k tensor measures a space mismatch. q/k/v banks still read at the FUNC site, so G3 is unchanged. Every row carries `site`. |
| C3 | The consensus Gram is **fp64 from the fp32 checkpoints**, never from the cached fp16 ΔW scratch | fp16 quantisation perturbs an eigenvalue by ~1e-5 — the same order as the bottom-k eigenvalues themselves. G2b quantifies the actual difference. |
| C4 | G2 splits into **G2a** (pipeline fidelity vs the cached artifact) and **G2b** (the fp16-vs-fp64 precision audit, evidence only) | With C3 a fp64 recompute is not bit-identical to a fp16-derived artifact, so the literal gate would fail for the wrong reason. |
| C5 | `bottomσ32` uses the **economy** right-singular basis for rank-deficient types | `k_proj`/`v_proj` (256×2048) and `down_proj` (2048×16384) have exact kernels of 1792/1792/14336 dims; the literal bottom-32 would be an arbitrary kernel basis — a zero-weights column, not a small-weights column. `mqa_kernel_caveat` extended from k_proj to v_proj; `rank_deficient` on down_proj. |
| L1 | `mean_ci` implemented locally instead of reusing `battery_tasks.bootstrap_S_ci` | Verified at freeze: that function estimates a three-arm normalised S with floor/ceiling arms HUMBOLDT does not have. Forcing it would be a wrong-instrument bug. |
| L2 | B3's task list comes from `text_eval.py`, not `battery_tasks.py` | Verified at freeze: `battery_tasks.TASKS` are all multimodal. Frozen list: MMLU, WMDP-bio, WMDP-cyber, all sharing `text_eval._q_block`. |
| P1 | Parallel corpus is **`facebook/xnli`** (en, zh, ar, sw, ru), not FLORES-200 | Both FLORES Hub homes are GATED to this account and the one ungated mirror is script-based (datasets 4.x dropped script datasets). The DESIGN is preserved — five languages, row-aligned by sentence id, identical content across languages. Every row carries `source_dataset`; the corpus is named `parallel`, not `flores`. |
| P2 | A2's ERLANGEN gradient sub-arm **skipped**, not substituted | Reach test: the only array artifacts under any `erlangen_*` prefix are `erlangen_{core,top}_basis.npz`, whose own manifest states the estimand as "bottom-k eigvecs of Σ ΔWᵀΔW/‖ΔW‖²_F" — a ΔW-consensus eigenbasis, not a gradient bank. Recording a different object under the sub-arm's name would be worse than a hole. |
| G2a | PASS-B judged against an **accumulation-order noise floor measured in the same job**, not a fixed tolerance | The bottom-k mean is ~2.6e6 times smaller than ‖G‖, so reordering moves it ~1e-8 relative; the original 1e-12 branch would have failed for a non-pipeline reason. Corrected blind, before the gate produced any number. |
| B4 | ε=0 judged against the readout's **own rerun-to-rerun floor** | GPU kernels carry no bit-determinism contract, so "bit-identical" could fail for a reason unrelated to the instrument. The gate still catches a projector that does nothing. |

## 3. Instrument gates

Definitions and failure conditions are in the catalog. `[CLOSEOUT]` fills the realised values.

## 4. Coverage table

`[CLOSEOUT]` — from `humboldt/humboldt_figs/coverage.md`: every arm × cell, recorded /
skipped-with-pivot-reason / VOID.

## 5. Anomaly log

`[CLOSEOUT]` — from `humboldt/humboldt_figs/anomaly_log.parquet`. Mechanical schema only (§11):
atlas row ref, real value, twin min/max, twin spread, deviation multiple. Filled by code, not
judgement. One row per (statistic, cell) where a real bank sits outside its twins' [min, max] by
more than 2× the twin spread.

## 6. Validity self-audit

`[CLOSEOUT]` — `scripts/humboldt_verify.py` output: schema completeness, value-xor-vector_ref,
provenance non-null, every `vector_ref` resolving to a file of the recorded shape, twin completeness
per (statistic, cell), caveat flags, and every gate's verdict.

## 7. Compute

`[CLOSEOUT]` — realised GPU-h and CPU-h against §12's cap of 16 GPU-h + 1 CPU-day.

## 8. Defects found and fixed during execution

`[CLOSEOUT]` — consolidated from the journal. The count and character of these is the executor's
own quality record and is reported in full, including the ones that were the executor's fault.

## 9. Critic fold

`[CLOSEOUT]` — the different-model validity audit's findings and what changed because of them.
