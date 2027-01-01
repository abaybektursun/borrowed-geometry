# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst', 'smollm3_3b']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `4` | ` 26.4%` | ` 59.2%` | `+32.8pp` | `  1.4%` | ` 21.1%` | `113.95` | ` 15.51` | ` 31.9` | ` 48.9` |
| `reverse_last_k` | `4` | ` 13.1%` | ` 47.3%` | `+34.2pp` | `  0.2%` | ` 18.0%` | `121367927.01` | ` 35.50` | ` 32.8` | ` 38.8` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `shortgpt_bi` | `18,20,21,22,23,24,25` | `15.6%→71.9%` | `+56.2pp` | ` 1.6%→42.2%` | `142.2→ 18.2` | `4.214→1.894` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `reverse_last_k` | `21,22,23,24,25,26,27` | `19.3%→36.9%` | `+17.6pp` | ` 0.8%→39.8%` | `1814.2→ 24.7` | `6.517→2.178` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0%→43.8%` | `+16.8pp` | ` 3.1%→ 9.4%` | ` 21.9→ 11.5` | `2.921→1.903` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `reverse_last_k` | `16,17,18,19,20,21` | ` 8.0%→54.3%` | `+46.3pp` | ` 0.0%→ 1.6%` | `13332.6→ 37.6` | `9.521→2.726` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `shortgpt_bi` | `2,19,20,21,22,23,24,25,29` | `46.1%→50.6%` | ` +4.5pp` | ` 0.8%→10.2%` | ` 17.9→ 11.4` | `2.442→1.885` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | ` 6.4%→56.6%` | `+50.2pp` | ` 0.0%→ 0.0%` | `291365.9→ 37.1` | `12.998→2.645` | `0` | `0.0e+00` |
| `smollm3_3b` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `17.0%→70.7%` | `+53.7pp` | ` 0.0%→22.7%` | `273.8→ 20.9` | `8.888→1.974` | `0` | `0.0e+00` |
| `smollm3_3b` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `18.8%→41.4%` | `+22.7pp` | ` 0.0%→30.5%` | `485165195.4→ 42.5` | `29.015→2.508` | `0` | `0.0e+00` |

