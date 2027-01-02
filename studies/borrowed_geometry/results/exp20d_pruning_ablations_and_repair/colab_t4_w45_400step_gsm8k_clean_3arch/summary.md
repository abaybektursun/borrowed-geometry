# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_clean_wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` (format-neutral, prompt-masked) + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_clean_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `3` | ` 36.3%` | ` 48.1%` | `+11.8pp` | `  2.1%` | ` 12.2%` | ` 25.22` | ` 13.08` | ` 35.0` | ` 45.8` |
| `shortgpt_bi` | `3` | ` 29.6%` | ` 57.3%` | `+27.7pp` | `  1.8%` | ` 20.8%` | ` 60.68` | ` 13.70` | ` 33.8` | ` 47.0` |
| `mchi_det_greedy` | `3` | ` 47.7%` | ` 61.8%` | `+14.2pp` | `  2.3%` | ` 20.8%` | ` 64.50` | ` 16.63` | ` 48.7` | ` 60.7` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2%→51.2%` | ` +1.9pp` | ` 2.3%→21.9%` | ` 40.6→ 17.3` | `2.889→1.529` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `shortgpt_bi` | `18,20,21,22,23,24,25` | `15.6%→69.9%` | `+54.3pp` | ` 1.6%→38.3%` | `142.2→ 18.3` | `4.036→1.568` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0%→66.8%` | `+16.8pp` | ` 3.1%→31.2%` | `107.1→ 19.2` | `3.515→1.596` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `13.5%→40.0%` | `+26.6pp` | ` 0.0%→ 4.7%` | ` 20.2→ 11.5` | `2.623→1.736` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `shortgpt_bi` | `8,9,10,11,12,14` | `27.0%→42.2%` | `+15.2pp` | ` 3.1%→10.2%` | ` 21.9→ 11.4` | `2.820→1.738` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5%→52.9%` | `+15.4pp` | ` 1.6%→13.3%` | ` 44.3→ 14.7` | `3.075→1.864` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3%→53.1%` | ` +6.8pp` | ` 3.9%→10.2%` | ` 14.8→ 10.4` | `1.973→1.523` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `shortgpt_bi` | `2,19,20,21,22,23,24,25,29` | `46.1%→59.8%` | `+13.7pp` | ` 0.8%→14.1%` | ` 17.9→ 11.5` | `2.192→1.605` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5%→65.8%` | `+10.3pp` | ` 2.3%→18.0%` | ` 42.1→ 16.0` | `2.704→1.743` | `0` | `0.0e+00` |

