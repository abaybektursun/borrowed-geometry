# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama32_3b_inst', 'falcon3_3b_inst', 'smollm3_3b', 'qwen3_4b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `4` | ` 40.2%` | ` 47.7%` | ` +7.5pp` | `  2.0%` | `  5.1%` | ` 24.79` | ` 13.02` | ` 40.1` | ` 51.7` |
| `wt2_kld_greedy` | `4` | ` 46.6%` | ` 47.7%` | ` +1.1pp` | `  4.1%` | `  4.1%` | ` 25.02` | ` 13.07` | ` 44.5` | ` 51.5` |
| `mchi_det_greedy` | `4` | ` 52.8%` | ` 60.7%` | ` +8.0pp` | `  5.5%` | `  8.8%` | ` 60.81` | ` 16.29` | ` 54.4` | ` 60.9` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2%→45.7%` | ` -3.5pp` | ` 2.3%→ 5.5%` | ` 40.6→ 16.6` | `3.984→2.657` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `wt2_kld_greedy` | `8,9,17,18,19,22,23` | `49.2%→45.7%` | ` -3.5pp` | ` 2.3%→ 5.5%` | ` 40.7→ 16.6` | `3.984→2.657` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0%→61.7%` | `+11.7pp` | ` 3.1%→ 7.8%` | `107.1→ 18.4` | `4.830→2.798` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `sleb_ppl_greedy` | `7,8,10,11,12,13` | `13.5%→39.5%` | `+26.0pp` | ` 0.0%→ 2.3%` | ` 20.2→ 11.4` | `3.371→2.773` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `wt2_kld_greedy` | `8,9,10,11,12,13` | `31.8%→40.0%` | ` +8.2pp` | ` 3.9%→ 1.6%` | ` 19.0→ 11.4` | `3.294→2.738` | `0` | `0.0e+00` |
| `falcon3_3b_inst` | `mchi_det_greedy` | `6,7,10,16,17,20` | `37.5%→49.0%` | `+11.5pp` | ` 1.6%→ 2.3%` | ` 44.3→ 14.2` | `4.426→3.052` | `0` | `0.0e+00` |
| `smollm3_3b` | `sleb_ppl_greedy` | `11,12,13,14,15,16,17,27,32` | `41.4%→41.8%` | ` +0.4pp` | ` 2.3%→ 2.3%` | ` 19.8→ 12.4` | `3.337→2.498` | `0` | `0.0e+00` |
| `smollm3_3b` | `wt2_kld_greedy` | `11,12,13,14,15,16,20,27,32` | `42.8%→38.7%` | ` -4.1pp` | ` 4.7%→ 0.8%` | ` 21.2→ 12.7` | `3.397→2.527` | `0` | `0.0e+00` |
| `smollm3_3b` | `mchi_det_greedy` | `2,6,7,16,24,28,29,30,31` | `56.2%→61.7%` | ` +5.5pp` | ` 8.6%→12.5%` | ` 43.0→ 17.1` | `4.109→2.721` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `sleb_ppl_greedy` | `2,14,15,16,17,18,21,26,32` | `56.8%→63.9%` | ` +7.0pp` | ` 3.1%→10.2%` | ` 18.6→ 11.6` | `3.094→2.370` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `wt2_kld_greedy` | `2,3,14,15,16,17,18,26,32` | `62.5%→66.4%` | ` +3.9pp` | ` 5.5%→ 8.6%` | ` 19.2→ 11.6` | `3.153→2.392` | `0` | `0.0e+00` |
| `qwen3_4b_inst` | `mchi_det_greedy` | `7,11,18,25,26,27,28,31,34` | `67.4%→70.5%` | ` +3.1pp` | ` 8.6%→12.5%` | ` 48.8→ 15.5` | `3.963→2.722` | `0` | `0.0e+00` |

