# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_clean_wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` (format-neutral, prompt-masked) + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_clean_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `1` | ` 56.8%` | ` 67.6%` | `+10.7pp` | `  3.1%` | ` 22.7%` | ` 18.56` | ` 12.21` | ` 39.0` | ` 62.0` |
| `shortgpt_bi` | `1` | ` 49.4%` | ` 75.8%` | `+26.4pp` | `  0.8%` | ` 28.1%` | `325.30` | ` 20.90` | ` 42.7` | ` 71.5` |
| `mchi_det_greedy` | `1` | ` 67.4%` | ` 73.8%` | ` +6.5pp` | `  8.6%` | ` 28.9%` | ` 48.84` | ` 16.88` | ` 64.1` | ` 70.2` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2,14,15,16,17,18,21,26,32` | `56.8%→67.6%` | `+10.7pp` | ` 3.1%→22.7%` | ` 18.6→ 12.2` | `2.121→1.467` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4%→75.8%` | `+26.4pp` | ` 0.8%→28.1%` | `325.3→ 20.9` | `4.150→1.745` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4%→73.8%` | ` +6.5pp` | ` 8.6%→28.9%` | ` 48.8→ 16.9` | `2.679→1.669` | `0` | `0.0e+00` |

