# CellGemma Forced Workspace (`CW1`)

Mechanistic interpretability, Jacobian reliance shaping, and primary-PBMC perturbation modeling on `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `7.73B` stored / `3.97B` active compute backbone, `42` layers, `3.035B` Per-Layer Embeddings, 5:1 `sliding_window = 512`, `18` KV-shared layers, `19,881` atomic HGNC gene tokens).

## Documents

- [`SPEC.md`](SPEC.md) : Pre-registered & triple-audit-hardened project plan (`v1.1`), Stage-0 killer diagnostics, PASS/KILL bars, baselines, Mode A/B biohacking design, and Colab Ultra CU budget.
- [`THEORY_SYNTHESIS.md`](THEORY_SYNTHESIS.md) : First-principles math (`v1.1`: PLE-RelP joint Euler conservation, two-branch sign-conditioned `Forced-J++`, scale-normalized `CovariancePooledJDecode`, `J-MRS` + `anti_product_code_cov_loss` + `rbf_hsic_loss`, exact 4-prompt counterfactual `E_cross + E_gate` epistasis) and `H_CW1`–`H_CW6` registry.
- [`CLAIMS.md`](CLAIMS.md) : Disk-verified claims ledger and explicit scope boundaries.

## Modules

- [`schema.py`](schema.py) : Frozen dataclass output contracts (`cw1_v1.1`), `allow_nan=False` atomic JSON writes, and strict `\n`-only JSONL helpers.
- [`ple_relp.py`](ple_relp.py) : Gemma 4 E4B PLE-RelP autograd context (extends `studies/attribution_leakage/relp_autograd.py`), `logits_to_keep=1` low-VRAM Euler verifier, KV-sharing boundary auditor, global-funnel path decomposition (`audit_global_funnel_share`), and mini-`Gemma4ForCausalLM` synthetic builder.
- [`forced_jlens.py`](forced_jlens.py) : `sdpa_math_context()`, NaN-free exact `engine.py` positivity bound, Tikhonov/norm-preserving `oblique_jspace_patch`, multi-positive J++ condensation, `CovariancePooledJDecode`, `jmrs_jacobian_reliance_loss`, `anti_product_code_cov_loss`, `rbf_hsic_loss`, `compute_counterfactual_epistasis`, and `ostrow_coherence_factors`.
- [`personal_profile.py`](personal_profile.py) : Read-only personal health bridge loading 23andMe immune variants, timezone-aware blood labs, and dose history from `/Users/abaybektursun/projects/fitness`, plus verified `TAHOE_VERIFIED_DRUGS` and `MODE_A_PARSE_LIGANDS` (`HGNC` mapped).
- [`run_stage0_diagnostic.py`](run_stage0_diagnostic.py) : Official-prompt-parity Stage-0 diagnostic runner (`--dryrun-synthetic` for Gate 2/2.5; live `google/cellgemma-e4b` with `--fp32-euler-anchor` and `--resume`).
- [`report_cw.py`](report_cw.py) : Unified zero-KeyError CLI report inspector.
- [`run_stage0_colab.sh`](run_stage0_colab.sh) : Warm Colab Ultra launcher (`transformers >= 5.18` check, Gate 2.5 `tokenizer.json` ingress preflight, Stage 0, report render).

## Quickstart (Laptop Control Plane Only)

```bash
# Gate 2: Full local CPU synthetic-tensor test suite on real mini Gemma4ForCausalLM
.venv/bin/python -m pytest -v studies/cellgemma_workspace/tests/test_cw_gate2.py

# Gate 2: Local synthetic end-to-end smoke run + report inspection (fp32 and bf16)
.venv/bin/python -m studies.cellgemma_workspace.run_stage0_diagnostic \
    --dryrun-synthetic --device cpu --dtype float32 \
    --out-dir results/cellgemma_workspace/dryrun_cpu
.venv/bin/python -m studies.cellgemma_workspace.report_cw \
    results/cellgemma_workspace/dryrun_cpu/stage0_summary.json

# Inspect read-only personal biohacking manifest (no model weights loaded)
.venv/bin/python -m studies.cellgemma_workspace.personal_profile --summary
```

## Cloud GPU Execution (Colab Ultra First, Zero-Leak Teardown)

Never download `google/cellgemma-e4b` weights (`15.46 GB`) or scRNA-seq corpora onto the laptop. Run all real-weight stages on Colab Ultra (`./infra/colab/cb session up cw_s0 --min-vram 80 --idle-min 25`), execute `bash studies/cellgemma_workspace/run_stage0_colab.sh results/cellgemma_workspace/stage0_v1`, pull compact JSON/JSONL summaries over SSH (`tar | base64`), then run `./infra/colab/cb session stop cw_s0 && ./infra/colab/cb audit --json`.
