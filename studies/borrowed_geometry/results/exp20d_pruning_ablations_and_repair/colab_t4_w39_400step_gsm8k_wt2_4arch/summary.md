# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'qwen25_3b_inst', 'smollm3_3b']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=gsm8k_wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (50% GSM8K `train` + 50% WikiText-2 `train` alternating chunks)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=gsm8k_wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `4` | ` 37.6%` | ` 45.2%` | ` +7.6pp` | `  2.1%` | ` 15.4%` | ` 23.86` | ` 13.00` | ` 38.1` | ` 49.4` |
| `wt2_kld_greedy` | `4` | ` 42.7%` | ` 45.0%` | ` +2.3pp` | `  3.5%` | ` 16.6%` | ` 23.93` | ` 13.06` | ` 37.8` | ` 49.1` |
| `mchi_det_greedy` | `4` | ` 49.8%` | ` 61.4%` | `+11.6pp` | `  3.9%` | ` 22.5%` | ` 59.13` | ` 16.85` | ` 50.6` | ` 61.7` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2%→47.3%` | ` -1.9pp` | ` 2.3%→20.3%` | ` 40.6→ 17.3` | `2.910→1.851` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `wt2_kld_greedy` | `8,9,17,18,19,22,23` | `49.2%→47.3%` | ` -1.9pp` | ` 2.3%→20.3%` | ` 40.7→ 17.3` | `2.910→1.851` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0%→63.3%` | `+13.3pp` | ` 3.1%→31.2%` | `107.1→ 19.2` | `3.820→1.927` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `13.5%→42.6%` | `+29.1pp` | ` 0.0%→10.2%` | ` 20.2→ 11.5` | `2.682→1.902` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `wt2_kld_greedy` | `8,9,10,11,12,13` | `31.8%→42.2%` | `+10.3pp` | ` 3.9%→11.7%` | ` 19.0→ 11.4` | `2.602→1.892` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5%→55.1%` | `+17.6pp` | ` 1.6%→13.3%` | ` 44.3→ 14.7` | `3.235→2.040` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3%→47.3%` | ` +1.0pp` | ` 3.9%→13.3%` | ` 14.8→ 10.4` | `2.262→1.792` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `wt2_kld_greedy` | `3,16,17,18,19,20,21,22,23` | `46.9%→47.3%` | ` +0.4pp` | ` 3.1%→13.3%` | ` 14.8→ 10.4` | `2.262→1.792` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5%→67.0%` | `+11.5pp` | ` 2.3%→18.0%` | ` 42.1→ 15.9` | `3.109→2.058` | `0` | `0.0e+00` |
| `smollm3_3b` | `sleb_ppl_greedy` | `11,12,13,14,15,16,17,27,32` | `41.4%→43.8%` | ` +2.3pp` | ` 2.3%→18.0%` | ` 19.8→ 12.7` | `2.515→1.620` | `0` | `0.0e+00` |
| `smollm3_3b` | `wt2_kld_greedy` | `11,12,13,14,15,16,20,27,32` | `42.8%→43.2%` | ` +0.4pp` | ` 4.7%→21.1%` | ` 21.2→ 13.0` | `2.610→1.653` | `0` | `0.0e+00` |
| `smollm3_3b` | `mchi_det_greedy` | `2,6,7,16,24,28,29,30,31` | `56.2%→60.2%` | ` +3.9pp` | ` 8.6%→27.3%` | ` 43.0→ 17.6` | `2.991→1.837` | `0` | `0.0e+00` |

