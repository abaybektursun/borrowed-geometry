# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst', 'smollm3_3b']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_clean_wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` (format-neutral, prompt-masked) + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_clean_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `4` | ` 37.6%` | ` 45.1%` | ` +7.5pp` | `  2.1%` | `  9.6%` | ` 23.86` | ` 13.40` | ` 38.1` | ` 49.6` |
| `shortgpt_bi` | `4` | ` 26.4%` | ` 59.0%` | `+32.6pp` | `  1.4%` | ` 15.4%` | `113.95` | ` 16.44` | ` 31.9` | ` 49.1` |
| `mchi_det_greedy` | `4` | ` 49.8%` | ` 62.4%` | `+12.6pp` | `  3.9%` | ` 19.9%` | ` 59.13` | ` 17.83` | ` 50.6` | ` 61.5` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2%→49.0%` | ` -0.2pp` | ` 2.3%→15.6%` | ` 40.6→ 17.9` | `2.889→1.914` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `shortgpt_bi` | `18,20,21,22,23,24,25` | `15.6%→68.2%` | `+52.5pp` | ` 1.6%→34.4%` | `142.2→ 19.3` | `4.036→1.888` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0%→66.8%` | `+16.8pp` | ` 3.1%→26.6%` | `107.1→ 20.3` | `3.515→1.939` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `13.5%→40.6%` | `+27.1pp` | ` 0.0%→ 5.5%` | ` 20.2→ 11.7` | `2.623→1.646` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0%→39.6%` | `+12.7pp` | ` 3.1%→ 7.0%` | ` 21.9→ 11.7` | `2.820→1.632` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5%→51.8%` | `+14.3pp` | ` 1.6%→ 8.6%` | ` 44.3→ 15.3` | `3.075→1.783` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3%→48.2%` | ` +1.9pp` | ` 3.9%→ 3.9%` | ` 14.8→ 10.8` | `1.973→1.492` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `shortgpt_bi` | `2,19,20,21,22,23,24,25,29` | `46.1%→57.6%` | `+11.5pp` | ` 0.8%→10.9%` | ` 17.9→ 12.0` | `2.192→1.536` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5%→65.2%` | ` +9.8pp` | ` 2.3%→11.7%` | ` 42.1→ 17.0` | `2.704→1.723` | `0` | `0.0e+00` |
| `smollm3_3b` | `sleb_ppl_greedy` | `11,12,13,14,15,16,17,27,32` | `41.4%→42.4%` | ` +1.0pp` | ` 2.3%→13.3%` | ` 19.8→ 13.2` | `2.496→1.857` | `0` | `0.0e+00` |
| `smollm3_3b` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `17.0%→70.5%` | `+53.5pp` | ` 0.0%→ 9.4%` | `273.8→ 22.8` | `6.300→2.069` | `0` | `0.0e+00` |
| `smollm3_3b` | `mchi_det_greedy` | `2,6,7,16,24,28,29,30,31` | `56.2%→65.8%` | ` +9.6pp` | ` 8.6%→32.8%` | ` 43.0→ 18.7` | `2.924→1.918` | `0` | `0.0e+00` |

