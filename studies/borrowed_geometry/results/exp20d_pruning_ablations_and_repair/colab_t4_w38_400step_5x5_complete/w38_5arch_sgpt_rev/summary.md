# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst', 'smollm3_3b', 'qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `5` | ` 31.0%` | ` 59.1%` | `+28.1pp` | `  1.2%` | `  3.9%` | `156.22` | ` 15.73` | ` 34.1` | ` 51.6` |
| `reverse_last_k` | `5` | ` 17.3%` | ` 43.0%` | `+25.7pp` | `  0.3%` | `  7.3%` | `97094504.52` | ` 30.50` | ` 35.2` | ` 43.2` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `shortgpt_bi` | `18,20,21,22,23,24,25` | `15.6%→62.9%` | `+47.3pp` | ` 1.6%→ 7.8%` | `142.2→ 17.5` | `5.227→2.809` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `reverse_last_k` | `21,22,23,24,25,26,27` | `19.3%→29.7%` | `+10.3pp` | ` 0.8%→10.2%` | `1814.2→ 23.4` | `7.807→3.048` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0%→40.2%` | `+13.3pp` | ` 3.1%→ 3.1%` | ` 21.9→ 11.5` | `3.565→2.765` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `reverse_last_k` | `16,17,18,19,20,21` | ` 8.0%→26.2%` | `+18.2pp` | ` 0.0%→ 1.6%` | `13332.6→ 34.1` | `9.761→4.053` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `shortgpt_bi` | `2,19,20,21,22,23,24,25,29` | `46.1%→52.3%` | ` +6.2pp` | ` 0.8%→ 2.3%` | ` 17.9→ 11.1` | `3.264→2.335` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | ` 6.4%→53.7%` | `+47.3pp` | ` 0.0%→ 1.6%` | `291365.9→ 34.0` | `12.454→3.476` | `0` | `0.0e+00` |
| `smollm3_3b` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `17.0%→67.2%` | `+50.2pp` | ` 0.0%→ 3.9%` | `273.8→ 19.9` | `5.641→2.940` | `0` | `0.0e+00` |
| `smollm3_3b` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `18.8%→29.3%` | `+10.6pp` | ` 0.0%→ 3.9%` | `485165195.4→ 37.5` | `31.214→3.505` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4%→72.9%` | `+23.4pp` | ` 0.8%→ 2.3%` | `325.3→ 18.6` | `5.753→2.956` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `34.2%→76.4%` | `+42.2pp` | ` 0.8%→19.5%` | `814.5→ 23.5` | `6.839→3.217` | `0` | `0.0e+00` |

