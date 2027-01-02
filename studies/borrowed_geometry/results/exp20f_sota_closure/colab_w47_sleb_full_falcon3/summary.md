# Exp 20F — SOTA Head-to-Head & Confound-Closure Kill-Tests (Stages A–E)
- Models: `['falcon3_3b_inst']` | Stages: `['A']` | Dry: `False`
- Disjoint Haystack: `True` (`wt2_texts[240:]`, zero overlap with `wt2_texts[:240]`)
- SLEB Config: `n_chunks=128`, `seq_len=2048`, `batch_size=2` (`WT2-train`)
- Healing Config: `heal_mix=wt2`, `steps=200`

## Model: `falcon3_3b_inst` (`L=22`, `k_15=3`, `k_25=6`)
| Stage | Method | Prune | MeanDepth | MidCore | GSM8K | ARC | PK-2K | MK-3K | Down4 | WT2-PPL | Token-KLD | M-CHI-det | Sel (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | `sleb_full_train` | `15%` | `0.524` | `100.0%` | `  5.5%` | ` 36.7%` | `100.0%` | ` 43.8%` | ` 46.5%` | ` 13.05` | `0.4147` | ` 38.4` | `8282.7` |
| `A` | `sleb_full_train` | `25%` | `0.500` | `100.0%` | `  3.9%` | ` 26.6%` | ` 50.0%` | ` 15.6%` | ` 24.0%` | ` 18.97` | `0.9597` | ` 23.9` | `8282.7` |

### 25%-Pruned LoRA Healed (Before → After, `disjoint_haystack=True`)
| Stage | Method | MeanDepth | Before→After Down4 | ΔDown4 | Before→After GSM8K | Before→After PPL | Drift |
|---|---|---:|---|---:|---|---|---:|
| `A` | `sleb_full_train` | `0.500` | `24.0%→39.5%` | `+15.4pp` | ` 3.9%→ 4.7%` | ` 19.0→ 11.4` | `0.0e+00` |

