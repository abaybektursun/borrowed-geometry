# Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal
- Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst']` | Valid checkpoints: `12` (perturbed: `9`)
- Mean diagnostic runtimes: `M-CHI-v2=53.51s` | `WT2 B1–B4 pass=7.69s` | `RULER-lite B5=29.06s`

## Reference-Available Head-to-Head (Spearman ρ vs ΔDownstream)
| Diagnostic | All Perturbed (n=9) | Silent PPL≤1.25x (n=7) | Near-Base Union (n=8) | Cliff ≥10pp (n=0) | AUROC Cliff |
|---|---:|---:|---:|---:|---:|
| `mchi_v2` | `+0.485` | `+0.519` | `+0.258` | `+0.000` | `—` |
| `b1_wt2_ppl` | `+0.145` | `+0.148` | `-0.074` | `+0.000` | `—` |
| `b2_token_kld` | `+0.443` | `+0.519` | `+0.196` | `+0.000` | `—` |
| `b3_top1_flip` | `+0.187` | `+0.259` | `-0.012` | `+0.000` | `—` |
| `b4_margin_shrinkage_1mc` | `+0.162` | `+0.185` | `-0.049` | `+0.000` | `—` |
| `b4_margin_drop_dm` | `+0.187` | `+0.037` | `-0.172` | `+0.000` | `—` |
| `b5_ruler_lite` | `+0.316` | `+0.299` | `+0.012` | `+0.000` | `—` |

## Reference-Free Cross-Model Ranking (Spearman ρ vs Raw Downstream Mean)
| Diagnostic | All Checkpoints Pooled (n=12) | Ref-Free? |
|---|---:|:---:|
| `mchi_v2` | `+0.411` | YES |
| `b5_ruler_lite` | `+0.665` | YES |
| `b1_neg_log_wt2_ppl` | `+0.735` | YES |
| `b2_token_kld` | `N/A (matched parent required)` | NO |
| `b3_top1_flip` | `N/A (matched parent required)` | NO |
| `b4_margin_shrinkage_1mc` | `N/A (matched parent required)` | NO |
