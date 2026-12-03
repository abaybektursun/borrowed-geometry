# interp_research

Mechanistic interpretability & representation-geometry research on open language models.

- **Agent guide:** [`AGENTS.md`](AGENTS.md) *(ignore legacy `CLAUDE.md`)*

## Studies

- **CellGemma Chemistry Benchmark (`CB1`)** ([`studies/cellgemma_chembench/`](studies/cellgemma_chembench/)) : Zero-shot primary human PBMC benchmark across `146` OpenProblems 2023 small molecules (`GSE279945`, 6 PBMC cell types, 5-fold InChIKey CV), `Morgan-ECFP4` Ridge and Tanimoto k-NN baselines, official Stage-1 AR validation, SMILES canonicalization re-traversal analysis, and causally faithful `PLE-RelP` pharmacophore attribution (`4.27e-07` `fp32` Euler error, `1.98x` transcriptome ablation shift, `p = 0.0020`).
  - Start here: [`RESULTS.md`](studies/cellgemma_chembench/RESULTS.md) · [`CLAIMS.md`](studies/cellgemma_chembench/CLAIMS.md) · [`SPEC.md`](studies/cellgemma_chembench/SPEC.md) · [`figures/chembench_hero_pbmc_sar.png`](studies/cellgemma_chembench/figures/chembench_hero_pbmc_sar.png)
- **CellGemma Forced Workspace (`CW1`)** ([`studies/cellgemma_workspace/`](studies/cellgemma_workspace/)) : Forced-system interpretability, PLE-RelP Euler conservation, two-branch zero-AR decoding (`16,787x` decoder speedup via official readout), LoRA `J-MRS` reliance shaping (`L4-PLE` post-erasure bypass discovery), and primary-PBMC / 29-compound audits on `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `42` layers, `3.035B` PLE, `18` KV-shared layers).
  - Start here: [`RESULTS.md`](studies/cellgemma_workspace/RESULTS.md) · [`CLAIMS.md`](studies/cellgemma_workspace/CLAIMS.md) · [`THEORY_SYNTHESIS.md`](studies/cellgemma_workspace/THEORY_SYNTHESIS.md) · [`TADALAFIL_BRIEF.md`](studies/cellgemma_workspace/TADALAFIL_BRIEF.md) · [`figures/`](studies/cellgemma_workspace/figures/)
- **SCALEREGIME** ([`studies/scaleregime/`](studies/scaleregime/)) — Separates parameter scale from MoE routing across 15 models (`Qwen3` `0.6B–35B`, `OLMoE-1B-7B`, blind-evaluated `Gemma 4` `E2B–31B`) on basis privilege, linear probe readout, write-space effective rank, angular vs. radial pruning geometry, and causal off-target spillover.
  - Start here: [`RESULTS.md`](studies/scaleregime/RESULTS.md) · [`THEORY_SYNTHESIS.md`](studies/scaleregime/THEORY_SYNTHESIS.md) · [`TOOLING_WISHLIST.md`](studies/scaleregime/TOOLING_WISHLIST.md) · [`figures/`](studies/scaleregime/figures/)
- **KEYGRAFT** ([`studies/keygraft/`](studies/keygraft/)) — Cross-family orthogonal Procrustes residual-to-SwiGLU/MoE interface anatomy (`Llama-3.1-8B`, `Qwen2.5-7B`, `Qwen3-8B`, `Mistral-7B-v0.1`, `OLMoE-1B-7B`, `Qwen3-30B-A3B`): `W_gate` vs. write-norm-matched `W_up` causal dominance, blind forward-deficit vs. supervised `J-Lens` basis privilege, `blend`-vs-`add` shrinkage double-reversal, and negative-`ΔLogP_0` zero-donor weight-grafting wall.
  - Start here: [`CLAIMS.md`](studies/keygraft/CLAIMS.md) · [`THEORY_SYNTHESIS.md`](studies/keygraft/THEORY_SYNTHESIS.md) · [`PAPER_MASTER_TABLES.md`](studies/keygraft/PAPER_MASTER_TABLES.md) · [`LITERATURE.md`](studies/keygraft/LITERATURE.md)
- **Plato-XRay** ([`studies/plato_xray/`](studies/plato_xray/)) — Zero-`M_orig`, zero-gradient cross-family activation auditing of LLM unlearning (`RMU`, `CB`, `NPO-KL`, `GradDiff-KL`, `IDK-KL`) across `Llama-3.1-8B`, `Qwen2.5-7B`, and `Mistral-7B-v0.1`, with literal pre-registered `v1.0` (`0/6`) and `v1.1` (`0/5`) grading and full errata.
  - Start here: [`CLAIMS.md`](studies/plato_xray/CLAIMS.md) · [`RESULTS_SUMMARY.md`](studies/plato_xray/RESULTS_SUMMARY.md) · [`LITERATURE.md`](studies/plato_xray/LITERATURE.md) · [`THEORY_AND_SPEC_V11.md`](studies/plato_xray/THEORY_AND_SPEC_V11.md) · [`THEORY_AND_SPEC_V10.md`](studies/plato_xray/THEORY_AND_SPEC_V10.md)

## Infrastructure

- **Colab Ultra (free CU credits, priority #1):** [`infra/colab/`](infra/colab/) (`./infra/colab/cb session up|exec|ssh|stop|audit`)
- **AWS ephemeral GPUs:** [`infra/aws_pg/`](infra/aws_pg/) (`./infra/aws_pg/pg`, profile `fuelos`, `us-east-1`, bucket `s3://pg-lineage-769063704696/`)
- **Reusable core utilities:** [`infra/pg/`](infra/pg/) and [`studies/scaleregime/lib/`](studies/scaleregime/lib/)

## Archive

- [`archive/2026-11-25_reset/`](archive/2026-11-25_reset/) — Pre-reset legacy studies, `meta/META.md`, `meta/FAILURES.md`, legacy `README_legacy.md`, and `SCALEREGIME` process boilerplate (`SPEC.md`, `CLAIMS_LEDGER.md`, `META_LOG.md`).
- [`archive/2026-09-04/`](archive/2026-09-04/) & [`archive/borrowed-geometry/`](archive/borrowed-geometry/) — Earlier archived projects.
