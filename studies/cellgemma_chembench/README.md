# CellGemma Chemistry Benchmark (`CB1`)

Zero-shot primary human PBMC chemistry benchmark and exact `PLE-RelP` substructure attribution study on `google/cellgemma-e4b`, evaluated across all `146` non-DMSO small-molecule compounds (`144` test + `2` positive controls) and `6` PBMC cell types in the OpenProblems 2023 NeurIPS Single-Cell Perturbations dataset (`GSE279945`, absent from CellGemma's 10 training datasets).

Run on Colab Ultra (`NVIDIA A100-SXM4-80GB`, `2,146.93 s`, `9.48 CU`, `$0` cash, `0` live GPUs after teardown).

## Documents

- [`SPEC.md`](SPEC.md) : Frozen pre-registered hypotheses (`H_CB1` to `H_CB5`), exact PASS/FAIL bars, verified public data URLs, and leak-free 5-fold InChIKey CV protocol.
- [`RESULTS.md`](RESULTS.md) : Full disk-provenance audited results with inline `tools/check_results.py` references (`0` disagreements).
- [`CLAIMS.md`](CLAIMS.md) : Literal hypothesis grades (`H_CB4 = PASS`, `H_CB1`/`H_CB2`/`H_CB3`/`H_CB5 = FAIL`), empirical discoveries (`CB-E1` to `CB-E5`), SMILES re-traversal audit, and scope boundaries.

## Modules and Scripts

- [`data_openproblems.py`](data_openproblems.py) : Downloads and aligns OpenProblems 2023 PBMC DE matrices (`clipped_sign_log10_pval` and `logFC`), DMSO baseline pseudobulks, Tahoe-100M / SciPlex3 / L1000 14-char InChIKey overlap stratification, leak-free 5-fold CV, SVD Ridge / Tanimoto k-NN / nested-CV hybrid baselines, real MMP extraction, and RDKit 2D coordinate export.
- [`smiles_substructure_map.py`](smiles_substructure_map.py) : Exact Gemma-4 BPE token-to-RDKit atom alignment (preserving multi-atom BPE spans), medicinal-chemistry SMARTS grouping, canonical RDKit warhead knockouts, `@`/`@@` chiral inversions, and token-length-matched causal `PLE-RelP` substructure ablation pairs.
- [`run_chembench_colab.py`](run_chembench_colab.py) and [`run_chembench_colab.sh`](run_chembench_colab.sh) : Idempotent resumable GPU pipeline supporting `--dryrun-synthetic` and full live `--fp32-euler-anchor --resume` execution on Colab Ultra.
- [`plot_chembench_figures.py`](plot_chembench_figures.py) : Renders 300-DPI dark optical figures and vector RDKit 2D glowing pharmacophores strictly from disk JSONs with zero local RDKit dependency.
- [`tests/test_chembench_gate2.py`](tests/test_chembench_gate2.py) : Gate-2 CPU and RDKit unit test suite.

## Figures (`figures/`)

- [`figures/chembench_hero_pbmc_sar.png`](figures/chembench_hero_pbmc_sar.png) : 16:9 hero graphic summarizing the 146-compound PBMC benchmark, activity cliffs and stereoisomers, and glowing RDKit 2D causal `PLE-RelP` pharmacophores.
- [`figures/fig1_benchmark_and_memorization.png`](figures/fig1_benchmark_and_memorization.png) : Per-cell-type breakdown, 14-char InChIKey overlap stratification, 4-way Name-vs-SMILES counterfactuals (`H_CB2`), and primary-PBMC OOD falsification (`H_CB5`).
- [`figures/fig2_ple_relp_pharmacophores_and_cliffs.png`](figures/fig2_ple_relp_pharmacophores_and_cliffs.png) : 42-layer `v_proj` SMILES binding profile (`L22`/`L23` peak and `L24..L41` zero wall), paired causal ablation slopegraph, SMARTS enrichment, and 2x2 glowing pharmacophore gallery.

## Verification Commands

```bash
# 1. Mechanical disk-provenance check on RESULTS.md (0 disagreements)
.venv/bin/python tools/check_results.py studies/cellgemma_chembench/RESULTS.md

# 2. Local CPU unit tests and lint
ruff check studies/cellgemma_chembench/
.venv/bin/python -m pytest -v studies/cellgemma_chembench/tests/test_chembench_gate2.py

# 3. Re-render all three 300-DPI figures from disk artifacts
.venv/bin/python -m studies.cellgemma_chembench.plot_chembench_figures \
    --run-dir results/cellgemma_chembench/run_v1 \
    --out-dir studies/cellgemma_chembench/figures
```
