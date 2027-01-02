# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['smollm3_3b', 'qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_clean_wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` (format-neutral, prompt-masked) + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_clean_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `2` | ` 49.1%` | ` 56.4%` | ` +7.3pp` | `  2.7%` | ` 20.3%` | ` 19.18` | ` 12.32` | ` 43.3` | ` 61.6` |
| `shortgpt_bi` | `2` | ` 33.2%` | ` 75.1%` | `+41.9pp` | `  0.4%` | ` 25.0%` | `299.54` | ` 20.22` | ` 34.5` | ` 63.3` |
| `mchi_det_greedy` | `2` | ` 61.8%` | ` 72.2%` | `+10.4pp` | `  8.6%` | ` 36.3%` | ` 45.92` | ` 16.95` | ` 60.3` | ` 68.3` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `smollm3_3b` | `sleb_ppl_greedy` | `11,12,13,14,15,16,17,27,32` | `41.4%→43.8%` | ` +2.3pp` | ` 2.3%→14.8%` | ` 19.8→ 12.8` | `2.496→1.374` | `0` | `0.0e+00` |
| `smollm3_3b` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `17.0%→71.3%` | `+54.3pp` | ` 0.0%→14.8%` | `273.8→ 21.1` | `6.300→1.673` | `0` | `0.0e+00` |
| `smollm3_3b` | `mchi_det_greedy` | `2,6,7,16,24,28,29,30,31` | `56.2%→66.4%` | `+10.2pp` | ` 8.6%→31.2%` | ` 43.0→ 17.8` | `2.924→1.556` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2,14,15,16,17,18,21,26,32` | `56.8%→69.1%` | `+12.3pp` | ` 3.1%→25.8%` | ` 18.6→ 11.9` | `2.121→1.573` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4%→78.9%` | `+29.5pp` | ` 0.8%→35.2%` | `325.3→ 19.3` | `4.150→1.807` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4%→77.9%` | `+10.6pp` | ` 8.6%→41.4%` | ` 48.8→ 16.1` | `2.679→1.740` | `0` | `0.0e+00` |

