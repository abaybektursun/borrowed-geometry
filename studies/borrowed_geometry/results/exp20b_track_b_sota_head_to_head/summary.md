# Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal
- Models: `['qwen3_4b_inst', 'olmo2_7b_inst', 'smollm3_3b']` | Valid checkpoints: `37` (perturbed: `34`)
- Mean diagnostic runtimes: `M-CHI-v2=12.02s` | `WT2 B1–B4 pass=3.03s` | `RULER-lite B5=9.35s`

## Reference-Available Head-to-Head (Spearman ρ vs ΔDownstream)
| Diagnostic | All Perturbed (n=34) | Silent PPL≤1.25x (n=20) | Near-Base Union (n=20) | Cliff ≥10pp (n=15) | AUROC Cliff |
|---|---:|---:|---:|---:|---:|
| `mchi_v2` | `+0.912` | `+0.723` | `+0.723` | `+0.861` | `0.975` |
| `b1_wt2_ppl` | `+0.917` | `+0.729` | `+0.729` | `+0.675` | `0.996` |
| `b2_token_kld` | `+0.885` | `+0.571` | `+0.571` | `+0.725` | `0.989` |
| `b3_top1_flip` | `+0.890` | `+0.561` | `+0.561` | `+0.750` | `0.993` |
| `b4_margin_shrinkage_1mc` | `+0.867` | `+0.477` | `+0.477` | `+0.679` | `0.996` |
| `b4_margin_drop_dm` | `+0.832` | `+0.301` | `+0.301` | `+0.689` | `0.993` |
| `b5_ruler_lite` | `+0.596` | `+0.274` | `+0.274` | `+0.479` | `0.823` |

## Reference-Free Cross-Model Ranking (Spearman ρ vs Raw Downstream Mean)
| Diagnostic | All Checkpoints Pooled (n=37) | Ref-Free? |
|---|---:|:---:|
| `mchi_v2` | `+0.895` | YES |
| `b5_ruler_lite` | `+0.688` | YES |
| `b1_neg_log_wt2_ppl` | `+0.783` | YES |
| `b2_token_kld` | `N/A (matched parent required)` | NO |
| `b3_top1_flip` | `N/A (matched parent required)` | NO |
| `b4_margin_shrinkage_1mc` | `N/A (matched parent required)` | NO |

## 5-Seed M-CHI-v2 Stability (qwen3_4b_inst)
- `bf16_intact`: `M-CHI-v2 = 84.22 ± 0.933` (SD<1.0: `True`, runtime=`7.6s`)
- `bnb_nf4`: `M-CHI-v2 = 81.78 ± 0.998` (SD<1.0: `True`, runtime=`10.3s`)
- Paired ΔM-CHI-v2: `-2.44 ± 0.906` | gates=`['GREEN', 'GREEN', 'YELLOW', 'GREEN', 'YELLOW']`
