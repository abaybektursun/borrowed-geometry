# Exp 20D — Pruning Ablations (`sleb_bi_greedy` & `mchi_det_greedy_prot_l2`) + Post-Pruning LoRA Healing
- Part A Models: `[]` | Part B Heal Models: `['falcon3_3b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `r=16`, `alpha=32.0`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1`, `lr=0.0002` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning LoRA Recovery Healing (Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `1` | ` 27.0%` | ` 43.0%` | `+16.0pp` | `  3.1%` | `  3.1%` | ` 21.93` | ` 11.36` | ` 23.4` | ` 31.4` |
| `wt2_kld_greedy` | `1` | ` 31.8%` | ` 43.4%` | `+11.5pp` | `  3.9%` | `  4.7%` | ` 18.97` | ` 11.39` | ` 23.9` | ` 32.2` |
| `mchi_det_greedy` | `1` | ` 37.5%` | ` 54.1%` | `+16.6pp` | `  1.6%` | `  1.6%` | ` 44.30` | ` 14.74` | ` 40.6` | ` 48.4` |
| `mchi_det_greedy_prot_l2` | `1` | ` 21.5%` | ` 54.3%` | `+32.8pp` | `  0.8%` | `  1.6%` | ` 56.69` | ` 13.89` | ` 36.8` | ` 48.7` |

## Per-Model Part B Healing Breakdown (25% Pruned, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0%→43.0%` | `+16.0pp` | ` 3.1%→ 3.1%` | ` 21.9→ 11.4` | `3.565→2.599` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `wt2_kld_greedy` | `8,9,10,11,12,13` | `31.8%→43.4%` | `+11.5pp` | ` 3.9%→ 4.7%` | ` 19.0→ 11.4` | `3.294→2.593` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5%→54.1%` | `+16.6pp` | ` 1.6%→ 1.6%` | ` 44.3→ 14.7` | `4.426→2.807` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy_prot_l2` | `6,7,10,15,16,17` | `21.5%→54.3%` | `+32.8pp` | ` 0.8%→ 1.6%` | ` 56.7→ 13.9` | `4.231→2.754` | `0` | `0.0e+00` |

