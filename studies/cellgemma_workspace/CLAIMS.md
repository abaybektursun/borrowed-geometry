# CW1 Claims Ledger & Scope Boundaries

**Status:** Pre-registered & Gate-2 verified (`v1.1`, `2026-12-02`). No live GPU results on `google/cellgemma-e4b` have been claimed yet. Every future claim must cite exact disk artifact paths (`results/cellgemma_workspace/...`), sample sizes `n`, matched baselines/nulls, raw `p` / Holm `q` values, and any failed gates.

---

## Verified Architectural & Gate-2 Facts (Primary Source + Live CPU Metal Checks)

| Claim ID | Statement | Exact Provenance | Status |
| :--- | :--- | :--- | :---: |
| **`CW-A1`** | `google/cellgemma-e4b` stores `7,730,531,370` unique BF16 parameters (`15.46 GB`), of which `3,034,644,480` (`39.3%`) sit in `embed_tokens_per_layer` (PLE). | HF safetensors headers + `config.json` (2026-12-02) | `VERIFIED` |
| **`CW-A2`** | Contradicting the HF model card's unified `K=V` wording, `google/cellgemma-e4b` sets `attention_k_eq_v = false` with distinct `k_proj`/`v_proj` on layers `0..23` and cross-layer KV sharing (`num_kv_shared_layers = 18`) on layers `24..41`. | `google/cellgemma-e4b/config.json` + `transformers 5.22.2` `modeling_gemma4.py` | `VERIFIED` |
| **`CW-A3`** | Official wrapped CellGemma drug prompts span `~4,246` tokens (`Drug SMILES:` lag = `4,177` tokens, `8.2x` the `512`-token sliding window), emit a sign token (`+`/`-`) at the first generation slot before any gene symbol, and span `19,881` canonical HGNC genes (`19,721` at `tid >= 262144` + `160` base-vocab genes incl. `TNF`, `SRC`, `MET`, `ATM`, `CRP`). | `spaces/google/cellgemma/engine.py`, `tokenizer.json`, `kg_sentences.json` (2026-12-02) | `VERIFIED` |
| **`CW-A4`** | Stock `relp_context` (missing Gemma 4 PLE rules) violates Euler degree-1 conservation on real `Gemma4ForCausalLM`, whereas `ple_relp_context(attn_mode="freeze_qk", ple_mode="half_rule")` restores exact joint Euler conservation `<h_0, g_h0> + <p_tok, g_ptok> == y` (`rel_err < 1e-5`, `fwd_max_diff = 0.0` in `fp32`) across all active PLE modes with zero hook leaks. | `tests/test_cw_gate2.py` + `results/cellgemma_workspace/dryrun_cpu/stage0_summary.json` | `VERIFIED (GATE 2)` |
| **`CW-A5`** | On `Gemma4ForCausalLM`, cross-position Jacobians `dh_final[t] / dh_in^(l)[s]` (`s < t`) equal exact `0.000e+00` for every KV-shared layer `l >= L - num_kv_shared_layers`, and detaching global `v_proj` + `k_proj` yields `global_funnel_energy_share = 1.0000` (`sliding_only_frob = 0.000e+00`) under both `use_ple_relp=True` and `False` beyond the sliding multi-hop horizon. | `modeling_gemma4.py` + `tests/test_cw_gate2.py` | `VERIFIED (GATE 2)` |
| **`CW-A6`** | `jmrs_jacobian_reliance_loss` executes 2nd-order backward cleanly on real `Gemma4ForCausalLM` inside `sdpa_math_context()`, and `rbf_hsic_loss` detects skew-symmetric conditional rotation product codes (`> 3x` over shuffled null) where raw second-moment `Cov(z z^T, x_nuis)` is blind. | `tests/test_cw_gate2.py` | `VERIFIED (GATE 2)` |

---

## Empirical GPU Claims (Populated Only After Disk Verification)

- **`H_CW1` (512-Window Global Funnel & Layer-23 KV Boundary on `google/cellgemma-e4b`):** `UNRUN`
- **`H_CW2` (Tahoe Name-vs-SMILES Shortcut & PLE L1 Share):** `UNRUN`
- **`H_CW3` (Sign-Slot Verification & Two-Branch Readout vs Stage-1 AR):** `UNRUN`
- **`H_CW4` (`CovariancePooledJDecode` vs `MeanPooledJDecode` & Official Stage 1+2):** `UNRUN`
- **`H_CW5` (`J-MRS` + `anti_product_code_cov_loss` + `rbf_hsic_loss` vs `LEACE` & Scalar Shaping):** `UNRUN`
- **`H_CW6` (4-Prompt Counterfactual `E_cross + E_gate` Epistasis Hubs on `Dong` & `Norman`):** `UNRUN`

---

## Explicit Scope Boundaries (Non-Claims)

1. **No solid-organ perturbation simulation:** Stage-2 perturbation SFT contains zero primary skeletal muscle, hepatocyte, cardiomyocyte, or neuron scRNA-seq perturbation screens. Mode A is strictly scoped to **primary healthy human PBMCs** (`Parse 10M` + `Dong PBMC`, Ficoll-isolated without neutrophils) and public human PBMC stress atlases.
2. **No resting-PBMC top-1,000 eQTL illusion:** Unstimulated PBMCs barely express `IL6`, `IFNL4`, `IL4`, or `IL10`; Abay's 5 immune variants are modeled through stimulus-induced paracrine ligand exposures and post-stimulation reQTL gain, reserving OneK1K `Source:` shifts strictly for baseline cis-eGenes verified to rank `<= 1,000`.
3. **No out-of-domain peptide predictions:** Short peptides, bioregulators, and next-gen incretins (`BPC-157`, `TB-500`, `Ipamorelin / CJC-1295`, `Epitalon`, `Pinealon`, `Thymagen`, `Selank`, `NA-Semax`, `Tirzepatide`, `Retatrutide`) trigger explicit OOD abstention in Mode B.
4. **Transcriptomic LFC != in-vivo pharmacokinetics:** Mode B reports mechanistic in-silico pathway diagnostics and shortcut ratios for in-domain small molecules, not in-vivo pharmacokinetic or clinical outcome predictions.
