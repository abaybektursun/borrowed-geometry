# Exp 20C-1 — Real Production HF Quantization & Pruning Zoo Tribunal
- Families: `['qwen3_4b_prod', 'qwen3_8b_full', 'llama31_8b_inst_full', 'llama31_8b_base_pruned', 'smollm3_3b_fp8']` | Valid checkpoints: `45` (perturbed: `40`, real HF children: `22`, errors: `0`)
- Mean runtimes: `M-CHI battery=41.19s` | `WT2 B1–B4=4.49s` | `RULER-lite=27.44s` | `HeldOut-3=153.44s` | `MultiKey-3K=40.19s`

## 1. Stratified Reference-Available Head-to-Head (Spearman ρ vs ΔDownstream-3Mean)
| Diagnostic | All Pert (n=40) | Real HF Only (n=22) | Silent PPL≤1.25x (n=30) | Cliff ≥10pp (n=10) | AUROC Cliff (All) | AUROC Cliff (HF) |
|---|---:|---:|---:|---:|---:|---:|
| `mchi_v2` | `+0.610` | `+0.465` | `+0.098` | `+0.794` | `1.000` | `1.000` |
| `mchi_sym` | `+0.649` | `+0.455` | `+0.193` | `+0.782` | `1.000` | `1.000` |
| `mchi_det` | `+0.778` | `+0.624` | `+0.485` | `+0.842` | `1.000` | `1.000` |
| `b1_wt2_ppl` | `+0.641` | `+0.505` | `+0.172` | `+0.576` | `0.983` | `1.000` |
| `b2_token_kld` | `+0.664` | `+0.494` | `+0.245` | `+0.576` | `0.977` | `1.000` |
| `b3_top1_flip` | `+0.683` | `+0.510` | `+0.275` | `+0.648` | `0.980` | `1.000` |
| `b4_margin_shrinkage_1mc` | `+0.697` | `+0.501` | `+0.295` | `+0.588` | `1.000` | `1.000` |
| `b4_margin_drop_dm` | `+0.722` | `+0.557` | `+0.362` | `+0.624` | `1.000` | `1.000` |
| `b5_ruler_lite` | `+0.605` | `+0.470` | `+0.332` | `+0.648` | `0.878` | `1.000` |
| `two_axis_sym_kld` | `+0.700` | `+0.507` | `+0.303` | `+0.830` | `1.000` | `1.000` |
| `two_axis_rank` | `+0.667` | `+0.486` | `+0.218` | `+0.817` | `1.000` | `1.000` |

## 2. Per-Benchmark Breakdown (All Perturbed, Spearman ρ vs ΔBenchmark)
| Diagnostic | GSM8K | ARC | Passkey-2K | MultiKey-3K | 4-Mean |
|---|---:|---:|---:|---:|---:|
| `mchi_v2` | `+0.610` | `+0.561` | `+0.595` | `+0.593` | `+0.601` |
| `mchi_sym` | `+0.633` | `+0.588` | `+0.595` | `+0.592` | `+0.641` |
| `mchi_det` | `+0.751` | `+0.657` | `+0.601` | `+0.593` | `+0.771` |
| `b1_wt2_ppl` | `+0.668` | `+0.493` | `+0.590` | `+0.660` | `+0.653` |
| `b2_token_kld` | `+0.692` | `+0.521` | `+0.590` | `+0.649` | `+0.676` |
| `b3_top1_flip` | `+0.710` | `+0.539` | `+0.592` | `+0.653` | `+0.695` |
| `b4_margin_shrinkage_1mc` | `+0.728` | `+0.542` | `+0.586` | `+0.683` | `+0.709` |
| `b4_margin_drop_dm` | `+0.756` | `+0.576` | `+0.601` | `+0.650` | `+0.731` |
| `b5_ruler_lite` | `+0.618` | `+0.477` | `+0.463` | `+0.603` | `+0.618` |
| `two_axis_sym_kld` | `+0.705` | `+0.577` | `+0.603` | `+0.619` | `+0.697` |
| `two_axis_rank` | `+0.677` | `+0.561` | `+0.608` | `+0.650` | `+0.673` |

## 3. Within-Family Deployment Selection Regret — Real Published HF Children (n_fam=4, random Top-1 regret=5.448pp)
| Diagnostic | Mean Top-1 Regret (pp) | Mean Top-3 Regret (pp) | Top-1 Oracle Hit | Mem≤60% Top-1 Regret (n_fam=4) |
|---|---:|---:|---:|---:|
| `mchi_v2` | `0.98` | `0.39` | `25%` | `0.72` |
| `mchi_sym` | `0.98` | `0.46` | `25%` | `0.72` |
| `mchi_det` | `0.07` | `0.07` | `75%` | `0.13` |
| `b1_wt2_ppl` | `1.76` | `0.39` | `25%` | `1.04` |
| `b2_token_kld` | `0.98` | `0.46` | `50%` | `1.04` |
| `b3_top1_flip` | `0.98` | `0.46` | `50%` | `1.04` |
| `b4_margin_shrinkage_1mc` | `1.76` | `0.39` | `25%` | `1.04` |
| `b4_margin_drop_dm` | `1.37` | `0.00` | `50%` | `0.65` |
| `b5_ruler_lite` | `0.86` | `0.46` | `25%` | `0.76` |
| `two_axis_sym_kld` | `0.65` | `0.46` | `50%` | `0.72` |
| `two_axis_rank` | `0.81` | `0.42` | `25%` | `0.72` |

## 4. Reference-Free Cross-Model Ranking (n=45)
| Diagnostic | All Checkpoints Pooled (ρ vs 3-Mean) | All Checkpoints Pooled (ρ vs 4-Mean) | Ref-Free? |
|---|---:|---:|:---:|
| `mchi_v2` | `+0.878` | `+0.879` | YES |
| `mchi_sym` | `+0.881` | `+0.882` | YES |
| `mchi_det` | `+0.901` | `+0.901` | YES |
| `b5_ruler_lite` | `+0.569` | `+0.568` | YES |
| `b1_neg_log_wt2_ppl` | `+0.029` | `+0.028` | YES |
| `b2_token_kld` | `N/A (matched parent required)` | `N/A` | NO |
| `b3_top1_flip` | `N/A (matched parent required)` | `N/A` | NO |
| `b4_margin_shrinkage_1mc` | `N/A (matched parent required)` | `N/A` | NO |
| `two_axis_sym_kld` | `N/A (matched parent required)` | `N/A` | NO |

## 5. 5-Seed Stability Check (qwen3_8b_full)
- `bf16_intact`: `mchi_v2=82.31±1.374` | `mchi_sym=77.20±0.924` | `mchi_det=79.51±1.054` (runtime=`44.1s`)
- `bnb_nf4`: `mchi_v2=81.39±1.114` | `mchi_sym=76.98±0.747` | `mchi_det=79.76±0.850` (runtime=`53.7s`)
- Paired Δ`mchi_v2`: `-0.92 ± 0.792` | both_arms_SD<1.0=`False` | gates=`['GREEN', 'GREEN', 'GREEN', 'GREEN', 'GREEN']`
- Paired Δ`mchi_sym`: `-0.22 ± 0.548` | both_arms_SD<1.0=`True` | gates=`['GREEN', 'GREEN', 'GREEN', 'GREEN', 'GREEN']`
- Paired Δ`mchi_det`: `+0.24 ± 0.354` | both_arms_SD<1.0=`False` | gates=`['GREEN', 'GREEN', 'GREEN', 'GREEN', 'GREEN']`
