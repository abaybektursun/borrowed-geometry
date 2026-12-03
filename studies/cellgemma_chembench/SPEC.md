# Specification: CellGemma Chemistry Benchmark (`CB1`, `v1.0`)

**Status:** Frozen pre-registered specification (`2026-12-03`)
**Target Model:** `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `7.73B` stored parameters, `3.97B` active compute backbone, `42` layers, `19,881` atomic HGNC gene tokens)
**Compute Policy:** Colab Ultra prepaid credits only (`./infra/colab/cb`, budget cap `<= 40 CU`, `$0` cash). Laptop is control plane only.

---

## 1. Objective and Verified Public Data Sources

This study evaluates whether `google/cellgemma-e4b` transfers chemical structure representations zero-shot from cancer cell-line drug screens into primary healthy human peripheral blood mononuclear cells (PBMCs), and whether exact `PLE-RelP` substructure attribution identifies causally active pharmacophores.

All public source URLs were verified live (`HTTP 200`, no authentication) before freezing this specification:

1. **OpenProblems 2023 NeurIPS Single-Cell Perturbations (OP3, `GSE279945`, 144 small molecules in primary human PBMCs, 3 healthy donors, 24h treatment):**
   - `https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/workflow-resources/neurips-2023-kaggle/de_train.h5ad` (`391.1 MB`, contains `logFC`, `sign_log10_pval`, `clipped_sign_log10_pval`, `P.Value`, `adj.P.Value`)
   - `https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/workflow-resources/neurips-2023-kaggle/de_test.h5ad` (`181.7 MB`)
   - `https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/workflow-resources/neurips-2023-data/pseudobulk.h5ad` (`141.4 MB`, DMSO baseline pseudobulks per PBMC cell type)
   - `https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/moa_annotations.csv` (`23.8 KB`, mechanism-of-action and SMILES table)
   - Fallback data split: `workflow-resources/neurips-2023-data/de_train.h5ad` (`183.2 MB`) and `de_test.h5ad` (`109.1 MB`).
2. **Training-Corpus Small-Molecule Overlap Tables (RDKit 14-char InChIKey Connectivity Audit):**
   - **Tahoe-100M:** `https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/metadata/drug_metadata.parquet` (`40.5 KB`)
   - **SciPlex3:** `https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz` (`64.7 KB`)
   - **LINCS L1000 Phase I + II (`trt_cp`):**
     - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_pert_info.txt.gz` (`1.14 MB`)
     - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz`

OP3 is absent from CellGemma's 10 training datasets (`tahoe`, `l1000`, `emeraldbay`, `sciplex`, `nadig/replogle`, `vcc`, `norman`, `parse`, `dong`, `tisch`). Because OP3 drew compounds from the LINCS CMap library, every compound is stratified by exact RDKit 14-char InChIKey connectivity block against all three checked drug tables:

- `unseen_all_checked`: absent from `Tahoe-100M`, `SciPlex3`, and `L1000` (`GSE92742` + `GSE70138`).
- `l1000_only_to_pbmc`: present in bulk cancer-line `L1000`, absent from single-cell `Tahoe-100M` and `SciPlex3`, tested zero-shot in primary human PBMCs.
- `scrna_cancer_seen_to_pbmc`: present in single-cell cancer `Tahoe-100M` or `SciPlex3`, tested zero-shot in primary human PBMCs.

---

## 2. Prompt Construction, Readouts, and Zero-Leakage Protocol

1. **Exact CellGemma Prompt Format:** Uses verbatim `OFFICIAL_CELLGEMMA_PREAMBLE`, `\n\n` delimiters, `"Target: "` trailing space, and `<bos><|turn>user\n...<turn|>\n<|turn>model\n` with `add_special_tokens=False`.
2. **Primary PBMC Control Source:** Real DMSO pseudobulk expression per PBMC cell type (`NK cells`, `Myeloid cells`, `T cells CD4+`, `T cells CD8+`, plus `B cells` and `T regulatory cells` when present) from OP3 `pseudobulk.h5ad`, library-size normalized to `Parse` scale (`S = 52,998`, `log1p`), restricted to CellGemma's `19,881` HGNC gene vocabulary (`19,721` added + `160` base-vocab genes). `Mean Global prediction:` uses `max(0, ctrl_expr + decoders/parse/mean_delta_global.json)` so zero OP3 target DE labels enter CellGemma's prompt.
3. **Neutral-ID Control (`BRD-K0000000`) + Canonical SMILES:** All primary benchmark (`H_CB1`), SAR/cliff (`H_CB3`), and attribution (`H_CB4`) prompts use `Drug name: BRD-K0000000` and RDKit canonical isomeric SMILES (`Concentration: 1.0 uM` matching OP3 24h dosing unless explicit per-compound dose appears in `.obs`).
4. **Two-Branch Signed Gene Readout:** Computes separate `+` and `-` branch logits (`logits_to_keep=1`), removing the slot-0 `+28.75 nat` offset via `compute_centered_signed_gene_scores(up_logits, dn_logits)` and disjoint `+`/`-` gene selection.
5. **Strict 5-Fold Compound-Grouped CV:** All supervised baselines (`Mean-Shift`, `Morgan-ECFP4 Ridge`, `Morgan-ECFP4 Tanimoto k-NN`) and CellGemma calibrated readouts use identical 5-fold splits grouped strictly by 14-char InChIKey connectivity block so identical scaffolds, salts, or stereoisomers never cross folds. Ridge regularization `alpha` is chosen strictly inside training folds.
6. **Target Layers and Metrics:** Every continuous model is evaluated on both:
   - `clipped_sign_log10_pval` (official OpenProblems NeurIPS 2023 competition target, clipped to `[-4, 4]`), and
   - `logFC` (direct continuous log-fold change matching CellGemma's native biological scale).
   Metrics: `Pearson Delta`, `Spearman`, `Top-50 DEG Recall` (by `|target|`), `Sign Accuracy` (on top-100 true DEGs by `|target|`), and official OpenProblems `MRRMSE` (`mean_i sqrt(mean_g (y_ig - yhat_ig)^2)`).

---

## 3. Pre-Registered Hypotheses and Exact PASS / FAIL Bars

Thresholds below are frozen before any live GPU execution and will not be moved after inspecting results.

| ID | Hypothesis Statement | Evaluation Set and Matched Baselines | Pre-Registered PASS Bar | FAIL / VOID Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`H_CB1`** | **Zero-Shot Cross-Context Transfer vs Chemistry Baselines:** CellGemma (`Neutral-ID + Canonical SMILES`) achieves positive zero-shot transcriptional ranking on OP3 primary PBMCs, beats `Mean-Shift` across cell types, and compares competitively against 5-fold OOF `Morgan-ECFP4` Ridge and Tanimoto k-NN; single-pass two-branch `L41` agrees with official Stage-1 AR (`T = 0.7` x 3 seeds + greedy). | All `144` OP3 compounds across core PBMC cell types (`NK cells`, `Myeloid cells`, `T cells CD4+`, `T cells CD8+`, plus `B cells` and `T regulatory cells` where present), stratified by InChIKey overlap; AR validation subset `n >= 24` stratified compounds. Baselines: OOF `Mean-Shift`, 5-fold OOF `Morgan-ECFP4 (2048-bit, r=2)` Ridge & Tanimoto k-NN, zero-shot official `tahoe`/`parse` `ExpressionDecoder`. | **ALL of:** (1) Zero-shot CellGemma two-branch `L41` mean `Pearson Delta` on `logFC` > `+0.08` (bootstrap 95% CI lo > `0.05`) across all 144 compounds; (2) 5-fold OOF calibrated CellGemma beats OOF `Mean-Shift` on both `Pearson Delta` and `MRRMSE` (`delta MRRMSE < -0.005`, paired bootstrap 95% CI excludes 0); (3) On the `n >= 24` AR subset, two-branch `L41` vs Stage-1 AR mean `Spearman >= 0.50` AND hybrid `CellGemma + Morgan-ECFP4` improves over `Morgan-ECFP4` alone OR CellGemma OOF beats `Morgan-ECFP4` Ridge on `Pearson Delta`. | **FAIL** if any criterion fails; report exact gap vs `Morgan-ECFP4` Ridge and exact stratification across `unseen_all_checked`, `l1000_only_to_pbmc`, and `scrna_cancer_seen_to_pbmc`. |
| **`H_CB2`** | **Name vs Canonical SMILES Memorization Spectrum:** In primary human PBMCs, canonical SMILES drives the majority of CellGemma's transcriptional response, while drug-name shortcuts remain secondary and stronger on cancer-seen compounds than on unseen compounds. | `n >= 40` stratified OP3 compounds (`Myeloid cells` and `NK cells`) across 4 arms: `Both`, `Neutral-ID + Canonical SMILES`, `Name-only`, `Swapped-Name + Canonical SMILES`. | **ALL of:** (1) `Neutral-ID + Canonical SMILES` retains `>= 0.70` mean `Spearman` (and `>= 0.50` top-50 Jaccard) relative to `Both` AND beats `Name-only` on wet-lab `Pearson Delta` (paired Wilcoxon `p < 0.05`); (2) `Swapped-Name` top-50 DEG flip rate `< 0.35`. | **FAIL** if `Name-only` matches or beats `Neutral-ID + SMILES` on wet-lab accuracy, or if `Swapped-Name` flip rate `>= 0.35`. |
| **`H_CB3`** | **Matched Molecular Pairs, Activity Cliffs, Warhead Knockouts, and Stereoisomers:** CellGemma predicts wet-lab transcriptome divergence across real OP3 high-Tanimoto pairs (`Tanimoto >= 0.45`), responds more strongly to canonical RDKit warhead knockouts than to peripheral spectator edits, and detects `@` vs `@@` stereoisomer inversions where 2D Morgan-ECFP4 is blind. | (A) All real OP3 pairs with `ECFP4 Tanimoto >= 0.45`; (B) `n >= 12` active OP3 compounds with canonical RDKit warhead knockout vs matched peripheral spectator edit; (C) `n >= 6` chiral OP3 compounds with RDKit stereoisomer inversion (`@` vs `@@`). | **AT LEAST TWO of three sub-bars pass, and sub-bar (B) must pass:** (A) Positive Spearman (`rho >= 0.20`, `p < 0.05`) between CellGemma predicted distance and wet-lab PBMC distance across real `Tanimoto >= 0.45` pairs; (B) Warhead knockout produces significantly larger CellGemma signed-score shift than matched peripheral spectator edit (paired Wilcoxon `p < 0.05`, median ratio `>= 1.5x`); (C) Chiral inversion produces non-zero CellGemma shift (`median L2 shift > 0.05` and `median 1 - Pearson > 0.005`, where 2D ECFP4 shift is exact `0.0`). | **FAIL** if sub-bar (B) fails or fewer than 2 of 3 sub-bars pass. |
| **`H_CB4`** | **Exact `PLE-RelP` Substructure Attribution and Causal Faithfulness:** `ple_relp_context(attn_mode="freeze_qk", ple_mode="half_rule")` satisfies `fp32` Euler conservation `< 1e-5` on an OP3 PBMC prompt, localizes attribution to chemically meaningful BPE/RDKit substructures via global write layers (`L5..L23`), and mutating the top-attributed substructure shifts predicted gene responses significantly more than mutating an equal-token-length low-attributed substructure. | `fp32` Euler anchor (`1` OP3 prompt) + `n >= 16` diverse active OP3 compounds (`Myeloid cells`) with BPE-to-RDKit atom mapping, SMARTS functional groups, canonical RDKit top- vs low-attributed substructure ablation, and `L5/L11/L17/L23` `v_proj` binding profile. | **ALL of:** (1) `fp32` Euler `rel_err < 1e-5` and `fwd_max_diff < 1e-5` (while stock `relp_context` `ple_mode="none"` fails `> 1e-2`); (2) Canonical RDKit ablation of the top-attributed substructure produces significantly larger target-gene logit shift OR whole-transcriptome shift (`1 - Pearson`) than equal-length low-attributed substructure ablation (`paired Wilcoxon p < 0.05` AND bootstrap 95% CI lo > `0.0` AND median ratio `>= 1.3x`). | **FAIL** if `fp32` Euler fails (halts attribution) or causal ablation does not clear `p < 0.05` and bootstrap 95% CI > 0. |
| **`H_CB5`** | **OOD Pathway-Ratio Diagnostic Generalization:** The `conserved / cancer_cycle` pathway activation ratio discovered in `CW1` generalizes to the 144 OP3 primary-PBMC small molecules, separating SMILES-bearing OP3 drugs from OOD peptide negative controls (`AUROC >= 0.85`), while passive `L23` norm remains non-discriminative (`AUROC < 0.75`). | All `144` OP3 PBMC compounds vs `16` in-domain Tahoe A549 drugs, `8` Parse PBMC cytokines, and `8` CW1 OOD peptide negative controls (`BPC-157`, `TB-500`, `Ipamorelin`, `Epitalon`, `Pinealon`, `Semax`, `Selank`, `Tirzepatide`). | `conserved / cancer_cycle` ratio separates the `144` OP3 small molecules from the `8` OOD peptides with `AUROC >= 0.85` AND exceeds `L23` hidden-state norm AUROC by `>= +0.15`. | **FAIL** if pathway-ratio AUROC `< 0.85` or gap over `L23` norm `< +0.15`. |

---

## 4. Artifact and Verification Requirements

1. **Local Artifacts (`results/cellgemma_chembench/`, gitignored, `< 15 MB` total):**
   - `preflight_report.json`: GPU hardware, VRAM, HF download bandwidth, CUDA `bf16` synthetic mini-Gemma4 parity.
   - `dataset_manifest.json`: exact compound counts, cell types, gene overlap with `19,881` HGNC vocab, exact 14-char InChIKey overlap breakdown against Tahoe-100M, SciPlex3, and L1000, and 5-fold CV assignments.
   - `stage_a_benchmark.json` + `stage_a_per_compound.jsonl` + `stage_a_ar_validation.json`: `H_CB1` metrics across all models, target layers (`clipped_sign_log10_pval` and `logFC`), cell types, and InChIKey strata, plus `n = 24` AR noise floor and agreement.
   - `stage_b_name_vs_smiles.json` + `stage_b_rows.jsonl`: `H_CB2` 4-way counterfactual summary and per-drug rows.
   - `stage_c_mmp_sar.json`: `H_CB3` real OP3 MMP/cliff pairs (with RDKit 2D coordinates for top cliff/conserved examples), warhead-knockout vs spectator-edit rows, and stereoisomer sensitivity rows.
   - `stage_d_ple_relp_sar.json`: `H_CB4` `fp32` Euler anchor, per-compound BPE-to-RDKit atom attribution + RDKit 2D coordinates/bond graphs + SMARTS group scores, causal ablation paired statistics, and `L5/L11/L17/L23` global binding profile.
   - `stage_e_ood_diagnostic.json`: `H_CB5` pathway ratios, `L23` norms, AUROCs, and correlation with wet-lab accuracy.
   - `chembench_summary.json`: master single-file rollup with exact hypothesis grades (`PASS` / `FAIL` / `VOID`) and run telemetry (wall time, GPU model, CU spent).
2. **Gate-2 Local CPU Tests (`tests/test_chembench_gate2.py`):** Must pass `pytest` and `ruff check` before booting any cloud GPU.
3. **Gate-4 Mechanical Provenance Check:** `.venv/bin/python tools/check_results.py studies/cellgemma_chembench/RESULTS.md` must report `0 disagreements or failures`.
4. **Zero-Leak Teardown:** Immediately run `./infra/colab/cb session stop` after pulling artifacts and confirm `./infra/colab/cb audit --json` reports `active_assignments: 0, live_count: 0`.
