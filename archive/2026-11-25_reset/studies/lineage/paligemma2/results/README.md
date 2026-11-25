# results/ — Modal `pg-results` volume snapshot (early-era workstreams)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Full mirror of the Modal volume `pg-results` (182 files, 8.2 MiB: analysis JSON +
figures, no tensors/weights). These are the **early** PaliGemma-2 workstreams that
ran on Modal before compute moved to AWS; the **later** workstreams (E0–E4, EQ1/EQ2,
W6, W9–W13, graft) live in S3 `pg-lineage-769063704696` and were already partly
extracted to `../figures/blog_data/`. An audit of "what we ran" needs both stores.

Pulled with `modal volume get pg-results / results --force`. Model checkpoints
(provenance) are pinned in `manifest/g0_entities.json` — PG=`google/paligemma2-3b-pt-224`
@96eeb17, PG_mix=`…-3b-mix-224`@8e40ab4, PG_10b=`…-10b-pt-224`@86f23f0.

Headlines below are the values verified against these files; statuses as adjudicated
in the lab journal. `../figures/w8_figures/` holds a curated subset of these for the
blog — this dir is the raw archive.

| Dir | Question | Key file | Headline (grounded) | Status |
|-----|----------|----------|---------------------|--------|
| `a1_battery/` | Is each tower's change necessary? Swap tower→base, re-run recipe, per task×config (CEILING/FLOOR/PRIMARY_A=vision/PRIMARY_B=lm) | `aggregate.json` | reuse S̄_A=0.93 vision / S̄_B=0.16 lm; split holds on all 5 tasks | confirmatory |
| `a1_10b/` | Does the split survive at 10B? | `aggregate.json` | S_A=0.92 [0.90,0.93] H_translate; S_B=0.15 [0.07,0.22] H_repurpose | confirmatory |
| `a1_contrast/` | The 3 swapped configs (PRIMARY_A/B/FLOOR) | `aggregate.json` | VERDICT: H_repurpose for LM (PRIMARY-B) | confirmatory |
| `a1_budget_sweep/` | Is the low LM score a budget artifact? sweep steps/rank | `sweep_curves.json` | S_B stays <0.22 across budget | control |
| `a1_pilot/` | Transfer-seed noise floor σ_seed | `sigma_seed.json` | sets SESOI | control |
| `w1_real_dw/` | Is ΔW low-rank? per-layer eff-rank + rel-Frob | `w1_real_dw_summary.json` | LM eff-rank ≈1440/2304, rel-Frob 0.24; vision 677/0.04 | discovery |
| `w1_controls/` | ΔW nulls (N1 identity, N3 random, P2 projector) | `w1_controls_summary.json` | N3 null eff-rank 1618; projector 735 | calibration |
| `w3_alignment/` | Platonic cross-modal convergence? Procrustes vs independent floor | `w3_geometry_alignment.json` | after-align ≤ floor 0.17 → NOT supported | null |
| `w4_crosscoder/` | New features? delta-crosscoder (BatchTopK), before+after | `delta_crosscoder.json` | RE_WEIGHTING; novel frac ≈0 all layers | discovery |
| `w4_crosscoder_widths/` | Width-robust? 32k/65k dicts | `delta_crosscoder_d*.json` | novel frac 0 at tested widths | discovery |
| `w4_lm_drift/` | How many existing features shift? | `lm_feature_drift.json` | ~11–21 drifted per layer/width | descriptive |
| `w5_causal/` | Where does image info enter / answer form? patch + steer | `patch_PG_mix.json`, `steer_PG_mix_resample.json` | depth-ordered handoff; steer ρ=−0.77 (single-seed) | discovery·partial |
| `p2_seed_replicate/` | Does the W5 effect seed-replicate? 3 seeds | `p2_verdict_3seed.json` | COCO-Cap firm; RefCOCO NOT replicated (fragile) | robustness |
| `q1_steer_battery/` | Steering dose-response battery | `steer_battery_PG_mix_resample.json` | monotone dose curves (W5 control) | control |
| `c5/` | Do Gemma-2 pretrained SAE features fit PG2's LM? GemmaScope spliced | `gemma_scope_applicability.json` | var-unexplained 0.39 PG2 vs 0.23 native | descriptive |
| `p1/` | AI2D control eval | `p1_ai2d_n500_s0.json` | control | descriptive |
| `w8_analysis/` | Weight + activation subspace overlap (the geometry instrument) | `w8_combined.json` | text-token overlap 10–18× chance floor; AFTER spans same subspace | discovery |
| `w8_figures/` | Figure suite (per-tower split, depth profile, etc.) | `figure_index.json` | each figure backs a journal-adjudicated number | — |
| `w8_figures_extra/` | Extra figures (scaling, seed-replication, C5, P1) | PNG/PDF | — | — |
| `manifest/` | Resolved model checkpoints (provenance) | `g0_entities.json` | the exact SHAs above | — |

Not committed (Modal cache volumes, not artifacts): `pg-activations` (raw activations),
`pg-jit` (compiled), `pg-hf-cache` (model weights). Pi-trajectory study is separate
and firewalled (see repo `CLAUDE.md`).
