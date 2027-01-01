# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['olmo2_7b_inst', 'llama31_8b_inst', 'qwen3_8b']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `3` | ` 50.0%` | ` 53.7%` | ` +3.7pp` | `  2.9%` | `  4.4%` | ` 20.57` | ` 11.16` | ` 44.9` | ` 53.1` |
| `reverse_last_k` | `3` | ` 35.8%` | ` 61.5%` | `+25.6pp` | `  1.3%` | ` 15.9%` | `8981.38` | ` 21.68` | ` 49.1` | ` 56.5` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `olmo2_7b_inst` | `sleb_ppl_greedy` | `4,9,12,15,21,22,23,28` | `50.8%→57.8%` | ` +7.0pp` | ` 3.1%→ 2.3%` | ` 23.1→ 12.0` | `3.553→2.410` | `0` | `0.0e+00` |
| `olmo2_7b_inst` | `reverse_last_k` | `24,25,26,27,28,29,30,31` | `47.5%→48.0%` | ` +0.6pp` | ` 1.6%→ 6.2%` | `930.5→ 20.3` | `7.232→2.904` | `0` | `0.0e+00` |
| `llama31_8b_inst` | `sleb_ppl_greedy` | `9,10,11,12,19,25,26,28` | `39.8%→44.5%` | ` +4.7pp` | ` 2.3%→ 7.0%` | ` 19.0→ 10.7` | `3.385→2.132` | `0` | `0.0e+00` |
| `llama31_8b_inst` | `reverse_last_k` | `24,25,26,27,28,29,30,31` | `37.7%→57.8%` | `+20.1pp` | ` 2.3%→18.0%` | `1619.7→ 22.0` | `7.648→2.942` | `0` | `0.0e+00` |
| `qwen3_8b` | `sleb_ppl_greedy` | `2,14,15,16,17,18,20,21,26` | `59.4%→58.8%` | ` -0.6pp` | ` 3.1%→ 3.9%` | ` 19.7→ 10.8` | `3.154→2.650` | `0` | `0.0e+00` |
| `qwen3_8b` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | `22.3%→78.5%` | `+56.2pp` | ` 0.0%→23.4%` | `24393.9→ 22.7` | `10.414→3.361` | `0` | `0.0e+00` |

