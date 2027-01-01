# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `['falcon3_3b_inst']` (`methods=['sleb_ppl_greedy', 'reverse_last_k']`) | Part B Heal Models: `['falcon3_3b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` + 50% WikiText-2 `train` alternating chunks)

## Part A — 15% Layer Pruning Comparison (Mean Across Available Models)
| Method | N | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-v2 | M-CHI-det | Sel (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | `  5.5%` | ` 36.7%` | `100.0%` | ` 53.1%` | ` 48.8%` | ` 13.05` | `0.4147` | ` 27.9` | ` 38.4` | `0.4` |
| `sleb_ppl_greedy` | `1` | `  5.5%` | ` 36.7%` | `100.0%` | ` 53.1%` | ` 48.8%` | ` 13.05` | `0.4147` | ` 27.9` | ` 38.4` | `61.2` |
| `reverse_last_k` | `1` | `  0.0%` | ` 73.4%` | ` 40.6%` | ` 43.8%` | ` 39.5%` | `4630.75` | `6.1524` | ` 21.8` | ` 44.7` | `0.0` |
| `wt2_kld_greedy` | `1` | `  5.5%` | ` 36.7%` | `100.0%` | ` 53.1%` | ` 48.8%` | ` 13.05` | `0.4147` | ` 27.9` | ` 38.4` | `172.0` |
| `mchi_det_greedy` | `1` | `  3.9%` | ` 48.4%` | `100.0%` | `100.0%` | ` 63.1%` | ` 25.98` | `1.2336` | ` 51.2` | ` 58.8` | `340.7` |
| `two_axis_greedy` | `1` | `  7.0%` | ` 46.1%` | ` 93.8%` | ` 37.5%` | ` 46.1%` | ` 16.03` | `0.5398` | ` 40.3` | ` 47.2` | `481.4` |

## Part A — 25% Layer Pruning Comparison (Mean Across Available Models)
| Method | N | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-v2 | M-CHI-det | Sel (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | `  3.1%` | ` 26.6%` | ` 62.5%` | ` 15.6%` | ` 27.0%` | ` 21.93` | `1.1375` | ` 10.4` | ` 23.4` | `0.4` |
| `sleb_ppl_greedy` | `1` | `  0.8%` | ` 25.0%` | ` 25.0%` | `  6.2%` | ` 14.3%` | ` 20.23` | `1.0702` | `  8.1` | ` 22.9` | `61.2` |
| `reverse_last_k` | `1` | `  0.0%` | ` 32.0%` | `  0.0%` | `  0.0%` | `  8.0%` | `13343.70` | `7.5471` | `  9.3` | ` 23.4` | `0.0` |
| `wt2_kld_greedy` | `1` | `  3.9%` | ` 26.6%` | ` 75.0%` | ` 21.9%` | ` 31.8%` | ` 18.97` | `0.9597` | `  8.9` | ` 23.9` | `172.0` |
| `mchi_det_greedy` | `1` | `  1.6%` | ` 26.6%` | ` 81.2%` | ` 40.6%` | ` 37.5%` | ` 44.30` | `1.9133` | ` 29.5` | ` 40.6` | `340.7` |
| `two_axis_greedy` | `1` | `  1.6%` | ` 20.3%` | ` 62.5%` | ` 21.9%` | ` 26.6%` | ` 23.30` | `1.1612` | ` 13.2` | ` 26.5` | `481.4` |

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | ` 27.0%` | ` 42.8%` | `+15.8pp` | `  3.1%` | `  8.6%` | ` 21.93` | ` 11.72` | ` 23.4` | ` 34.2` |
| `wt2_kld_greedy` | `1` | ` 31.8%` | ` 45.3%` | `+13.5pp` | `  3.9%` | ` 10.9%` | ` 18.97` | ` 11.63` | ` 23.9` | ` 38.5` |
| `sleb_ppl_greedy` | `1` | ` 14.3%` | ` 39.6%` | `+25.4pp` | `  0.8%` | `  3.9%` | ` 20.23` | ` 11.73` | ` 22.9` | ` 37.0` |
| `reverse_last_k` | `1` | `  8.0%` | ` 50.2%` | `+42.2pp` | `  0.0%` | `  0.8%` | `13343.70` | ` 45.61` | ` 23.4` | ` 24.0` |
| `mchi_det_greedy` | `1` | ` 37.5%` | ` 54.1%` | `+16.6pp` | `  1.6%` | ` 10.2%` | ` 44.30` | ` 15.24` | ` 40.6` | ` 54.2` |

## Per-Model Part A Breakdown
| Model | Prune | Method | Layers | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-det |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `falcon3_3b_inst` | `15%` | `sleb_ppl_greedy` | `10,11,12` | `  5.5%` | ` 36.7%` | `100.0%` | ` 53.1%` | ` 48.8%` | ` 13.05` | `0.4147` | ` 38.4` |
| `falcon3_3b_inst` | `15%` | `reverse_last_k` | `19,20,21` | `  0.0%` | ` 73.4%` | ` 40.6%` | ` 43.8%` | ` 39.5%` | `4630.75` | `6.1524` | ` 44.7` |
| `falcon3_3b_inst` | `25%` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `  0.8%` | ` 25.0%` | ` 25.0%` | `  6.2%` | ` 14.3%` | ` 20.23` | `1.0702` | ` 22.9` |
| `falcon3_3b_inst` | `25%` | `reverse_last_k` | `16,17,18,19,20,21` | `  0.0%` | ` 32.0%` | `  0.0%` | `  0.0%` | `  8.0%` | `13343.70` | `7.5471` | ` 23.4` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0%→42.8%` | `+15.8pp` | ` 3.1%→ 8.6%` | ` 21.9→ 11.7` | `2.921→1.754` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `wt2_kld_greedy` | `8,9,10,11,12,13` | `31.8%→45.3%` | `+13.5pp` | ` 3.9%→10.9%` | ` 19.0→ 11.6` | `2.602→1.739` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `14.3%→39.6%` | `+25.4pp` | ` 0.8%→ 3.9%` | ` 20.2→ 11.7` | `2.682→1.755` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `reverse_last_k` | `16,17,18,19,20,21` | ` 8.0%→50.2%` | `+42.2pp` | ` 0.0%→ 0.8%` | `13343.7→ 45.6` | `9.521→2.780` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5%→54.1%` | `+16.6pp` | ` 1.6%→10.2%` | ` 44.3→ 15.2` | `3.235→1.906` | `0` | `0.0e+00` |

