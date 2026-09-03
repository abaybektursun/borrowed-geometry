# infra/ — code for the lineage program (one shared analysis library)

> **Instrument note (2026-09-03).** Blank-image MMLU numbers: the readout scores an off-format token
> surface in the VLM shell, but re-measurement on both surfaces gives identical accuracies, so nothing is
> retracted; the shell itself costs the healthy model ~0.16 accuracy vs text-only, which is the caveat that
> matters for interpretation. Crosscoder "features preserved" statements on the gemma-2→PaliGemma-2 pair
> are VOID (C6, FVU 8.6). See `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md` and
> `studies/lineage/CLAIMS_LEDGER.md`.

`infra/pg/` is a **single shared library**, not a per-study package. Both lineage studies —
[`paligemma2/`](../studies/lineage/paligemma2/) (Gemma-2, 26L) and
[`paligemma1-pi0/`](../studies/lineage/paligemma1-pi0/) (Gemma-1, 18L) — import from it.

> A module docstring's `W#`/`E#` tag is the **first author's workstream**, **not the owner.** Read a
> module's lineage from the job that imports it, not from its docstring. (e.g. `gain_routing.py` says
> "W12" but the entire π reuse stack imports it.)

> ⚠️ The two studies use different Gemma generations (`gemma-2-2b`/26L vs `gemma-2b`/18L). **Never diff
> weights/features across them.** The model registry lives in `pg/entities.py`.

## Shared kernels — imported by BOTH studies
| module | what | note |
|---|---|---|
| `pg/gain_routing.py` | the one fp64 SVD source (`_svd_fp64`) | docstring "W12"; whole π reuse stack imports it |
| `pg/reuse_estimators.py` | signed reuse estimator (ρ_L, signed-a) | the π-trajectory frozen instrument |
| `pg/weight_diff.py` | per-param ΔW + N1/N3/P2 controls + eff-rank | π E0a init-family gate imports it |
| `pg/diff_metrics.py` | `bootstrap_ci` | π `e2_*` import it (rest of file is W9/PG2) |
| `pg/diff_harvest.py` | `hf_online_setup` | imported by nearly every job |
| `pg/w5_verdict.py` | `_bh_fdr` (Benjamini-Hochberg) | "W5" name; π `e2_lm_geometry` imports it |
| `pg/w8_weight_activation.py` | `subspace_overlap`, `delta_energy_in_base_subspace` | "W8" name; π `e2`+`calibration_e1` import it |
| `pg/entities.py` | model registry (both studies' HF ids) | the `gemma-2-2b` vs `gemma-2b` ids live here |

## PaliGemma-2 study (`studies/lineage/paligemma2/`) — Gemma-2, 26L
- `pg/`: `contrast_a1`, `transfer_a1`, `battery_tasks`, `decoder_alignment`, `lm_feature_drift`,
  `delta_crosscoder`, `diff_sae`, `lm_patching`, `lm_steering`, `gemma_scope`, `eval_p1`,
  `q1_verdict`, `p2_verdict`, `p3_scaling_fig`, `w8_figures`, `w8_figures_extra`, `w8_analysis_figures`,
  `text_eval` (W11 MMLU/wikitext), `vision_harvest` (W10), `projector_ablation` (W11 Leg-B).
- `../modal_pg_*.py`: Modal driver apps for W1/W3/W4/W5/W8/A1/Q1/C5/P1/P2/P3 — **LEGACY** (pre-2026-05-29;
  Modal credits exhausted; W10+ run on AWS only).
- `aws_pg/jobs/` (active): `w9_*`, `w10_*`, `w11_{legA,legB}_*`, `w12_*` (behavioural + causal closure);
  `e4_*` (GraftLM no-retrain SVD graft), `eq1_trained_adapter`, `eq2_continuous_rescore`.
  ⚠️ **W11/W12 preregs + the whole W13 arm are on branches `vla-plan` / `w13/apd-spd`, not `main`.**

## PaliGemma-1 → π0 study (`studies/lineage/paligemma1-pi0/`) — Gemma-1, 18L
- `pg/`: `pi0_port`, `calibration_e1`, `e2_aggregate`, `e2_figures`.
- `aws_pg/jobs/`: `merge0_smoke`, `e0a_initfamily_gate`, `e0b_discover`, `e0b_load_gate`, `e1_5_port`,
  `e1_calibration`, `e2_lm_geometry` (**PRIMARY verdict**), `e2_pt_vs_task`, `e2_reagg`, `e2_figures`.
  See [`../studies/lineage/paligemma1-pi0/README.md`](../studies/lineage/paligemma1-pi0/README.md) §8
  for the E0a/E0b/E1/E2b gates and their verification status. (N5 matched-FT null is on branch `pi/n5c`.)

## The `pg` launcher (`infra/aws_pg/`)
The `pg` CLI (`run|map|ps|kill|logs|collect`) launches ephemeral, self-terminating EC2 GPU jobs; shared
by both studies (`jobs/smoke.py` = generic infra proof). Here `pg` = the launcher; elsewhere `pg`/`PG`
= PaliGemma — context disambiguates.
