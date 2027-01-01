# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['qwen25_3b_inst', 'llama32_3b_inst', 'falcon3_3b_inst', 'smollm3_3b', 'qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `5` | ` 41.4%` | ` 48.0%` | ` +6.6pp` | `  2.3%` | `  4.2%` | ` 22.80` | ` 12.83` | ` 38.3` | ` 47.6` |
| `reverse_last_k` | `5` | ` 17.3%` | ` 40.2%` | `+22.9pp` | `  0.3%` | `  7.8%` | `97094504.52` | ` 36.81` | ` 35.2` | ` 43.2` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3%→45.5%` | ` -0.8pp` | ` 3.9%→ 3.1%` | ` 14.8→ 10.4` | `2.791→2.662` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | ` 6.4%→53.3%` | `+46.9pp` | ` 0.0%→ 2.3%` | `291365.9→ 39.6` | `12.458→4.025` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2%→47.1%` | ` -2.1pp` | ` 2.3%→ 4.7%` | ` 40.6→ 17.4` | `3.982→2.645` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `reverse_last_k` | `21,22,23,24,25,26,27` | `19.3%→26.8%` | ` +7.4pp` | ` 0.8%→11.7%` | `1814.2→ 26.6` | `7.809→3.105` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `13.5%→41.6%` | `+28.1pp` | ` 0.0%→ 3.9%` | ` 20.2→ 11.6` | `3.371→2.591` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `reverse_last_k` | `16,17,18,19,20,21` | ` 8.0%→22.7%` | `+14.7pp` | ` 0.0%→ 3.1%` | `13332.6→ 41.3` | `9.762→3.743` | `0` | `0.0e+00` |
| `smollm3_3b` | `sleb_ppl_greedy` | `11,12,13,14,15,16,17,27,32` | `41.4%→42.6%` | ` +1.2pp` | ` 2.3%→ 3.1%` | ` 19.8→ 12.9` | `3.339→2.363` | `0` | `0.0e+00` |
| `smollm3_3b` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `18.8%→23.2%` | ` +4.5pp` | ` 0.0%→ 5.5%` | `485165195.4→ 50.0` | `31.347→3.862` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2,14,15,16,17,18,21,26,32` | `56.8%→63.5%` | ` +6.6pp` | ` 3.1%→ 6.2%` | ` 18.6→ 11.9` | `3.096→2.774` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `34.2%→75.0%` | `+40.8pp` | ` 0.8%→16.4%` | `814.5→ 26.5` | `6.838→3.558` | `0` | `0.0e+00` |

