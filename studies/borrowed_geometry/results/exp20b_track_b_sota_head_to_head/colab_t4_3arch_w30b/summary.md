# Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal
- Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst']` | Valid checkpoints: `33` (perturbed: `30`)
- Mean diagnostic runtimes: `M-CHI-v2=76.47s` | `WT2 B1–B4 pass=8.62s` | `RULER-lite B5=37.84s`

## Reference-Available Head-to-Head (Spearman ρ vs ΔDownstream)
| Diagnostic | All Perturbed (n=30) | Silent PPL≤1.25x (n=14) | Near-Base Union (n=14) | Cliff ≥10pp (n=18) | AUROC Cliff |
|---|---:|---:|---:|---:|---:|
| `mchi_v2` | `+0.913` | `+0.601` | `+0.601` | `+0.818` | `0.995` |
| `b1_wt2_ppl` | `+0.801` | `+0.357` | `+0.357` | `+0.515` | `0.931` |
| `b2_token_kld` | `+0.838` | `+0.352` | `+0.352` | `+0.618` | `0.949` |
| `b3_top1_flip` | `+0.838` | `+0.306` | `+0.306` | `+0.622` | `0.954` |
| `b4_margin_shrinkage_1mc` | `+0.821` | `+0.284` | `+0.284` | `+0.587` | `0.944` |
| `b4_margin_drop_dm` | `+0.846` | `+0.344` | `+0.344` | `+0.655` | `0.949` |
| `b5_ruler_lite` | `+0.853` | `+0.682` | `+0.682` | `+0.806` | `0.938` |

## Reference-Free Cross-Model Ranking (Spearman ρ vs Raw Downstream Mean)
| Diagnostic | All Checkpoints Pooled (n=33) | Ref-Free? |
|---|---:|:---:|
| `mchi_v2` | `+0.883` | YES |
| `b5_ruler_lite` | `+0.862` | YES |
| `b1_neg_log_wt2_ppl` | `+0.786` | YES |
| `b2_token_kld` | `N/A (matched parent required)` | NO |
| `b3_top1_flip` | `N/A (matched parent required)` | NO |
| `b4_margin_shrinkage_1mc` | `N/A (matched parent required)` | NO |

## 5-Seed M-CHI-v2 Stability (llama32_3b_inst)
- `bf16_intact`: `M-CHI-v2 = 72.68 ± 1.505` (SD<1.0: `False`, runtime=`62.1s`)
- `bnb_nf4`: `M-CHI-v2 = 73.48 ± 1.464` (SD<1.0: `False`, runtime=`160.0s`)
- Paired ΔM-CHI-v2: `+0.80 ± 0.551` | gates=`['GREEN', 'GREEN', 'GREEN', 'GREEN', 'GREEN']`
