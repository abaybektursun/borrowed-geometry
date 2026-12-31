# Exp 20D — Pruning Ablations (`sleb_bi_greedy` & `mchi_det_greedy_prot_l2`) + Post-Pruning LoRA Healing
- Part A Models: `[]` | Part B Heal Models: `['llama32_3b_inst', 'qwen25_3b_inst', 'smollm3_3b', 'qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mix=gsm8k_wt2`, `r=16`, `alpha=32.0`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1`, `lr=0.0002` (50% GSM8K `train` + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning LoRA Recovery Healing (`heal_mix=gsm8k_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortgpt_bi` | `4` | ` 32.0%` | ` 64.0%` | `+32.0pp` | `  0.8%` | ` 21.1%` | `189.80` | ` 18.63` | ` 36.7` | ` 58.1` |
| `wt2_kld_greedy` | `4` | ` 50.3%` | ` 51.6%` | ` +1.3pp` | `  3.9%` | ` 18.8%` | ` 23.99` | ` 13.59` | ` 46.4` | ` 56.6` |
| `mchi_det_greedy` | `4` | ` 57.3%` | ` 64.6%` | ` +7.4pp` | `  5.7%` | ` 25.6%` | ` 60.26` | ` 18.13` | ` 56.5` | ` 65.5` |

## Per-Model Part B Healing Breakdown (25% Pruned, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `shortgpt_bi` | `18,20,21,22,23,24,25` | `15.6%→71.9%` | `+56.2pp` | ` 1.6%→39.1%` | `142.2→ 19.1` | `4.214→2.032` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `wt2_kld_greedy` | `8,9,17,18,19,22,23` | `49.2%→48.8%` | ` -0.4pp` | ` 2.3%→20.3%` | ` 40.7→ 17.9` | `2.910→2.060` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0%→64.1%` | `+14.1pp` | ` 3.1%→31.2%` | `107.1→ 20.3` | `3.820→2.081` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `shortgpt_bi` | `2,19,20,21,22,23,24,25,29` | `46.1%→51.4%` | ` +5.3pp` | ` 0.8%→ 9.4%` | ` 17.9→ 12.0` | `2.442→1.655` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `wt2_kld_greedy` | `3,16,17,18,19,20,21,22,23` | `46.9%→48.6%` | ` +1.8pp` | ` 3.1%→12.5%` | ` 14.8→ 10.8` | `2.262→1.600` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5%→66.4%` | `+10.9pp` | ` 2.3%→11.7%` | ` 42.1→ 16.9` | `3.109→1.893` | `0` | `0.0e+00` |
| `smollm3_3b` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `17.0%→68.2%` | `+51.2pp` | ` 0.0%→ 9.4%` | `273.8→ 22.6` | `8.888→2.195` | `0` | `0.0e+00` |
| `smollm3_3b` | `wt2_kld_greedy` | `11,12,13,14,15,16,20,27,32` | `42.8%→41.4%` | ` -1.4pp` | ` 4.7%→10.2%` | ` 21.2→ 13.5` | `2.610→1.974` | `0` | `0.0e+00` |
| `smollm3_3b` | `mchi_det_greedy` | `2,6,7,16,24,28,29,30,31` | `56.2%→59.8%` | ` +3.5pp` | ` 8.6%→23.4%` | ` 43.0→ 18.5` | `2.991→2.036` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `shortgpt_bi` | `25,26,27,28,29,30,31,32,33` | `49.4%→64.6%` | `+15.2pp` | ` 0.8%→26.6%` | `325.3→ 20.9` | `4.596→1.919` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `wt2_kld_greedy` | `2,3,14,15,16,17,18,26,32` | `62.5%→67.6%` | ` +5.1pp` | ` 5.5%→32.0%` | ` 19.2→ 12.2` | `2.344→1.623` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4%→68.4%` | ` +1.0pp` | ` 8.6%→35.9%` | ` 48.8→ 16.9` | `2.954→1.845` | `0` | `0.0e+00` |

