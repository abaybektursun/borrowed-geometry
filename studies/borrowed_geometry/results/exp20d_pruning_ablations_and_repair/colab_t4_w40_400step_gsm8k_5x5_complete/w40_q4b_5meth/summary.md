# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `1` | ` 56.8%` | ` 63.9%` | ` +7.0pp` | `  3.1%` | ` 26.6%` | ` 18.56` | ` 11.85` | ` 39.0` | ` 61.8` |
| `wt2_kld_greedy` | `1` | ` 62.5%` | ` 66.0%` | ` +3.5pp` | `  5.5%` | ` 32.0%` | ` 19.19` | ` 11.81` | ` 58.3` | ` 66.6` |
| `shortgpt_bi` | `1` | ` 49.4%` | ` 65.6%` | `+16.2pp` | `  0.8%` | ` 34.4%` | `325.30` | ` 19.41` | ` 42.7` | ` 72.3` |
| `reverse_last_k` | `1` | ` 34.2%` | ` 79.9%` | `+45.7pp` | `  0.8%` | ` 49.2%` | `814.54` | ` 24.94` | ` 44.6` | ` 65.5` |
| `mchi_det_greedy` | `1` | ` 67.4%` | ` 67.4%` | ` +0.0pp` | `  8.6%` | ` 36.7%` | ` 48.84` | ` 16.12` | ` 64.1` | ` 70.9` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2,14,15,16,17,18,21,26,32` | `56.8%→63.9%` | ` +7.0pp` | ` 3.1%→26.6%` | ` 18.6→ 11.8` | `2.387→1.850` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `wt2_kld_greedy` | `2,3,14,15,16,17,18,26,32` | `62.5%→66.0%` | ` +3.5pp` | ` 5.5%→32.0%` | ` 19.2→ 11.8` | `2.344→1.823` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4%→65.6%` | `+16.2pp` | ` 0.8%→34.4%` | `325.3→ 19.4` | `4.596→2.151` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `34.2%→79.9%` | `+45.7pp` | ` 0.8%→49.2%` | `814.5→ 24.9` | `6.039→2.311` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4%→67.4%` | ` +0.0pp` | ` 8.6%→36.7%` | ` 48.8→ 16.1` | `2.954→2.036` | `0` | `0.0e+00` |

