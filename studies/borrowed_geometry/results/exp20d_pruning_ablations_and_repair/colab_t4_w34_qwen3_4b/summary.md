# Exp 20D — Pruning Ablations (`sleb_bi_greedy` & `mchi_det_greedy_prot_l2`) + Post-Pruning LoRA Healing
- Part A Models: `['qwen3_4b_inst']` | Part B Heal Models: `['qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `r=16`, `alpha=32.0`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1`, `lr=0.0002` (WikiText-2 `train` split only)

## Part A — 15% Layer Pruning Comparison (Mean Across Available Models)
| Method | N | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-v2 | M-CHI-det | Sel (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | ` 27.3%` | ` 84.4%` | `100.0%` | `100.0%` | ` 77.9%` | ` 27.14` | `1.0321` | ` 82.9` | ` 76.3` | `1.7` |
| `sleb_bi_greedy` | `1` | ` 21.1%` | ` 79.7%` | `100.0%` | `100.0%` | ` 75.2%` | ` 21.49` | `0.7590` | ` 74.2` | ` 70.4` | `56.9` |
| `wt2_kld_greedy` | `1` | ` 28.9%` | ` 64.8%` | `100.0%` | `100.0%` | ` 73.4%` | ` 13.10` | `0.2891` | ` 64.9` | ` 62.9` | `37.6` |
| `mchi_det_greedy` | `1` | ` 21.9%` | ` 79.7%` | ` 81.2%` | `100.0%` | ` 70.7%` | ` 21.43` | `0.8755` | ` 80.7` | ` 76.8` | `150.7` |
| `mchi_det_greedy_prot_l2` | `1` | ` 28.9%` | ` 81.2%` | ` 87.5%` | `100.0%` | ` 74.4%` | ` 20.22` | `0.7900` | ` 81.7` | ` 75.3` | `1208.8` |
| `two_axis_greedy` | `1` | ` 47.7%` | ` 80.5%` | `100.0%` | `100.0%` | ` 82.0%` | ` 15.65` | `0.5221` | ` 75.2` | ` 71.0` | `182.4` |

## Part A — 25% Layer Pruning Comparison (Mean Across Available Models)
| Method | N | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-v2 | M-CHI-det | Sel (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | `  0.8%` | ` 25.0%` | ` 75.0%` | ` 96.9%` | ` 49.4%` | `325.30` | `3.6162` | ` 33.0` | ` 42.7` | `1.7` |
| `sleb_bi_greedy` | `1` | `  7.8%` | ` 78.1%` | `100.0%` | `100.0%` | ` 71.5%` | ` 28.30` | `1.1387` | ` 44.8` | ` 49.2` | `56.9` |
| `wt2_kld_greedy` | `1` | `  5.5%` | ` 53.9%` | `100.0%` | ` 90.6%` | ` 62.5%` | ` 19.19` | `0.7394` | ` 60.1` | ` 58.3` | `37.6` |
| `mchi_det_greedy` | `1` | `  8.6%` | ` 60.9%` | `100.0%` | `100.0%` | ` 67.4%` | ` 48.84` | `1.7925` | ` 67.1` | ` 64.1` | `150.7` |
| `mchi_det_greedy_prot_l2` | `1` | `  9.4%` | ` 53.1%` | `100.0%` | `100.0%` | ` 65.6%` | ` 39.81` | `1.5424` | ` 72.6` | ` 67.0` | `1208.8` |
| `two_axis_greedy` | `1` | ` 10.2%` | ` 57.8%` | `100.0%` | `100.0%` | ` 67.0%` | ` 23.25` | `0.9881` | ` 60.3` | ` 60.1` | `182.4` |

## Part B — 25%-Pruned Post-Pruning LoRA Recovery Healing (Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | ` 49.4%` | ` 70.7%` | `+21.3pp` | `  0.8%` | `  4.7%` | `325.30` | ` 19.99` | ` 42.7` | ` 68.3` |
| `wt2_kld_greedy` | `1` | ` 62.5%` | ` 66.8%` | ` +4.3pp` | `  5.5%` | `  8.6%` | ` 19.19` | ` 11.85` | ` 58.3` | ` 66.0` |
| `mchi_det_greedy` | `1` | ` 67.4%` | ` 70.9%` | ` +3.5pp` | `  8.6%` | ` 14.1%` | ` 48.84` | ` 16.15` | ` 64.1` | ` 68.0` |
| `mchi_det_greedy_prot_l2` | `1` | ` 65.6%` | ` 69.5%` | ` +3.9pp` | `  9.4%` | ` 18.0%` | ` 39.81` | ` 16.99` | ` 67.0` | ` 69.3` |

## Per-Model Part A Breakdown
| Model | Prune | Method | Layers | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-det |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3_4b_inst` | `15%` | `sleb_bi_greedy` | `20,25,27,30,31` | ` 21.1%` | ` 79.7%` | `100.0%` | `100.0%` | ` 75.2%` | ` 21.49` | `0.7590` | ` 70.4` |
| `qwen3_4b_inst` | `15%` | `mchi_det_greedy_prot_l2` | `10,25,27,28,30` | ` 28.9%` | ` 81.2%` | ` 87.5%` | `100.0%` | ` 74.4%` | ` 20.22` | `0.7900` | ` 75.3` |
| `qwen3_4b_inst` | `25%` | `sleb_bi_greedy` | `2,16,17,20,25,26,27,30,31` | `  7.8%` | ` 78.1%` | `100.0%` | `100.0%` | ` 71.5%` | ` 28.30` | `1.1387` | ` 49.2` |
| `qwen3_4b_inst` | `25%` | `mchi_det_greedy_prot_l2` | `8,10,11,25,26,27,28,30,31` | `  9.4%` | ` 53.1%` | `100.0%` | `100.0%` | ` 65.6%` | ` 39.81` | `1.5424` | ` 67.0` |

## Per-Model Part B Healing Breakdown (25% Pruned, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4%→70.7%` | `+21.3pp` | ` 0.8%→ 4.7%` | `325.3→ 20.0` | `5.753→3.250` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `wt2_kld_greedy` | `2,3,14,15,16,17,18,26,32` | `62.5%→66.8%` | ` +4.3pp` | ` 5.5%→ 8.6%` | ` 19.2→ 11.9` | `3.153→2.760` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4%→70.9%` | ` +3.5pp` | ` 8.6%→14.1%` | ` 48.8→ 16.1` | `3.963→3.046` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy_prot_l2` | `8,10,11,25,26,27,28,30,31` | `65.6%→69.5%` | ` +3.9pp` | ` 9.4%→18.0%` | ` 39.8→ 17.0` | `3.807→3.060` | `0` | `0.0e+00` |

