# CellGemma Forced Workspace (`CW1`)

Mechanistic interpretability, Jacobian reliance shaping, and primary-PBMC perturbation modeling on `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `7.73B` stored / `3.97B` active compute backbone, `42` layers, `3.035B` Per-Layer Embeddings, 5:1 `sliding_window = 512`, `18` KV-shared layers `L24..L41`, `19,881` atomic HGNC gene tokens). All four experimental stages (Stages 0 to 3) are completed and disk-audited (`2026-12-03`).

## Documents

- [`RESULTS.md`](RESULTS.md) : Gate-4 disk-provenance audited results across Stages 0 to 3, literal grading of `H_CW1` to `H_CW6`, major empirical discoveries, full Mode A/B tables, and `256` inline `tools/check_results.py` references (`0` disagreements).
- [`SPEC.md`](SPEC.md) : Frozen pre-registered project plan (`v1.1`), PASS/KILL bars, baselines, Mode A/B design, and compute budget.
- [`THEORY_SYNTHESIS.md`](THEORY_SYNTHESIS.md) : Mathematical framework (`v2.0`: PLE-RelP Euler conservation, disjoint two-branch readout, `CovariancePooledJDecode`, `J-MRS`, counterfactual epistasis), graded hypothesis registry, and empirical theory revisions.
- [`CLAIMS.md`](CLAIMS.md) : Disk-verified claims ledger (`v2.0`), audited empirical discoveries (`CW-E1` to `CW-E5`), and explicit scope boundaries.
- [`TADALAFIL_BRIEF.md`](TADALAFIL_BRIEF.md) : Personal PDE5i pharmacogenomics, steady-state human PK mapped to Tahoe concentration rungs, human RCT evidence, and live Stage-0 / Stage-2 Mode B disk audit (`Tadalafil`, `Sildenafil`, `Mirodenafil`).

## Modules and Scripts

- [`schema.py`](schema.py) : Frozen dataclass output contracts (`cw1_v1.1`), `allow_nan=False` atomic JSON writes, and strict `\n`-only JSONL helpers.
- [`ple_relp.py`](ple_relp.py) : Gemma 4 E4B PLE-RelP autograd context, `logits_to_keep=1` low-VRAM Euler verifier, KV-sharing boundary auditor, global-funnel path decomposition (`audit_global_funnel_share`), and synthetic mini-`Gemma4ForCausalLM` builder.
- [`forced_jlens.py`](forced_jlens.py) : `sdpa_math_context()`, NaN-free exact `engine.py` positivity bound, Tikhonov/norm-preserving `oblique_jspace_patch`, multi-positive J++ condensation, `CovariancePooledJDecode`, `jmrs_jacobian_reliance_loss`, `anti_product_code_cov_loss`, `rbf_hsic_loss`, `compute_counterfactual_epistasis`, and `ostrow_coherence_factors`.
- [`personal_profile.py`](personal_profile.py) : Read-only personal health bridge loading 23andMe immune variants, timezone-aware labs, and dose history from `/Users/abaybektursun/projects/fitness`, plus verified `TAHOE_VERIFIED_DRUGS` and `MODE_A_PARSE_LIGANDS`.
- [`run_stage0_diagnostic.py`](run_stage0_diagnostic.py) : Stage-0 physics, `fp32` PLE-RelP Euler anchor, KV-sharing wall, 5-way Name-vs-SMILES counterfactuals, and two-branch sign-slot verification.
- [`run_stage1_forced_jlens.py`](run_stage1_forced_jlens.py) : Stage-1 4-fold OOF `Forced-J++` lenses across 7 global layers, Ostrow `(a, rho_tau, rho_c)` coherence, PLE-vs-residual dose manifolds, and MLP sparsity sweep.
- [`run_stage2_jdecode_bio.py`](run_stage2_jdecode_bio.py) : Stage-2 `CovariancePooledJDecode` vs `MeanPooledJDecode` vs `l41_two_branch_official_decoder`, Mode A primary PBMC epistasis and stress reversal, and Mode B 29-compound honesty and conformal OOD auditor.
- [`run_stage3_jmrs_shaping.py`](run_stage3_jmrs_shaping.py) : Stage-3 4-arm LoRA `J-MRS` vs `LEACE` vs `scalar_reliance_only` vs `unshaped_base` with `L1` through `L4-PLE` circumvention probes.
- [`plot_cw_figures.py`](plot_cw_figures.py) : 300-DPI figure generator rendering `figures/fig1` through `figures/fig4` strictly from disk JSON/JSONL artifacts.
- [`report_cw.py`](report_cw.py) : Zero-KeyError CLI report inspector for Stage-0 artifacts.
- [`run_stage0_colab.sh`](run_stage0_colab.sh), [`run_stage12_colab.sh`](run_stage12_colab.sh), [`run_stage3_colab.sh`](run_stage3_colab.sh) : Cloud GPU stage launchers with preflight checks and idempotent resume.
- `tests/`: [`test_cw_gate2.py`](tests/test_cw_gate2.py), [`test_cw_stage12.py`](tests/test_cw_stage12.py), [`test_cw_stage3.py`](tests/test_cw_stage3.py).

## Publication Figures (`figures/`)

- [`figures/fig1_stage0_architecture_physics.png`](figures/fig1_stage0_architecture_physics.png) : Stage-0 Euler parity, KV-sharing cliff, global funnel, and 16-drug Name-vs-SMILES audit.
- [`figures/fig2_stage1_forced_jlens_lyapunov.png`](figures/fig2_stage1_forced_jlens_lyapunov.png) : Stage-1 `Forced-J++` OOF curves, Ostrow cross-window transition, dose curvature, and MLP sparsity.
- [`figures/fig3_stage2_jdecode_and_bio.png`](figures/fig3_stage2_jdecode_and_bio.png) : Stage-2 `JDecode` benchmark, Mode A PBMC epistasis clamping, and Mode B compound audit.
- [`figures/fig4_stage3_jmrs_circumvention.png`](figures/fig4_stage3_jmrs_circumvention.png) : Stage-3 `L1` through `L4-PLE` circumvention probe AUROCs and utility retention.

## Verification Commands (Laptop Control Plane)

```bash
# Mechanical disk-provenance check on RESULTS.md (256 references, 0 disagreements)
.venv/bin/python tools/check_results.py studies/cellgemma_workspace/RESULTS.md

# Local CPU synthetic-tensor unit test suites (Stages 0, 1-2, and 3)
.venv/bin/python -m pytest -v \
    studies/cellgemma_workspace/tests/test_cw_gate2.py \
    studies/cellgemma_workspace/tests/test_cw_stage12.py \
    studies/cellgemma_workspace/tests/test_cw_stage3.py

# Re-render all 4 publication figures strictly from disk artifacts
.venv/bin/python -m studies.cellgemma_workspace.plot_cw_figures \
    --results-root results/cellgemma_workspace \
    --out-dir studies/cellgemma_workspace/figures
```

## Completed Cloud GPU Runs

Weights (`15.46 GB`) and scRNA-seq corpora remained strictly on ephemeral cloud GPUs (`0` leaked GPUs):
- **Stage 0 (`results/cellgemma_workspace/stage0_v1/`):** Colab Ultra `RTX PRO 6000 Blackwell` (`94.97 GB`), `166.5 s` + `19.1 s` IFNG check, `2.01 CU`.
- **Stages 1 and 2 (`results/cellgemma_workspace/stage12_v1/`):** Vast.ai `A100-SXM4-80GB`, `3,666.2 s` combined (`2,955.9 s` Stage 1 + `649.2 s` Stage 2).
- **Stage 3 (`results/cellgemma_workspace/stage3_v1/`):** Vast.ai `A100-SXM4-80GB`, `3,750.4 s` (`~$2.30` combined Vast cost across Stages 1 to 3).
