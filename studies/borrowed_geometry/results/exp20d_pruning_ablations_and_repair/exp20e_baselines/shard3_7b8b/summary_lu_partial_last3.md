# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['llama31_8b_inst', 'olmo2_7b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lu_partial_last3`, `lr=1e-05`, `heal_mix=wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lu_partial_last3`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_last_k` | `2` | ` 42.6%` | ` 41.3%` | ` -1.3pp` | `  2.0%` | ` 19.9%` | `1275.14` | ` 32.25` | ` 49.3` | ` 49.1` |
| `sleb_ppl_greedy` | `2` | ` 45.3%` | ` 44.9%` | ` -0.4pp` | `  2.7%` | `  1.2%` | ` 21.02` | ` 15.00` | ` 46.6` | ` 46.9` |
| `mchi_det_greedy` | `2` | ` 66.2%` | ` 66.9%` | ` +0.7pp` | `  4.7%` | `  9.0%` | ` 57.64` | ` 16.74` | ` 61.8` | ` 62.7` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lu_partial_last3`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `llama31_8b_inst` | `reverse_last_k` | `24,25,26,27,28,29,30,31` | `37.7%→40.0%` | ` +2.3pp` | ` 2.3%→21.1%` | `1619.7→ 33.7` | `7.648→3.367` | `0` | `0.0e+00` |
| `llama31_8b_inst` | `sleb_ppl_greedy` | `9,10,11,12,19,25,26,28` | `39.8%→39.5%` | ` -0.4pp` | ` 2.3%→ 0.8%` | ` 19.0→ 13.9` | `3.385→2.446` | `0` | `0.0e+00` |
| `llama31_8b_inst` | `mchi_det_greedy` | `3,19,20,23,24,25,26,28` | `66.8%→67.6%` | ` +0.8pp` | ` 6.2%→ 7.0%` | ` 80.5→ 18.3` | `4.194→2.762` | `0` | `0.0e+00` |
| `olmo2_7b_inst` | `reverse_last_k` | `24,25,26,27,28,29,30,31` | `47.5%→42.6%` | ` -4.9pp` | ` 1.6%→18.8%` | `930.5→ 30.8` | `7.232→3.397` | `0` | `0.0e+00` |
| `olmo2_7b_inst` | `sleb_ppl_greedy` | `4,9,12,15,21,22,23,28` | `50.8%→50.4%` | ` -0.4pp` | ` 3.1%→ 1.6%` | ` 23.1→ 16.1` | `3.553→2.729` | `0` | `0.0e+00` |
| `olmo2_7b_inst` | `mchi_det_greedy` | `2,13,23,24,25,26,27,29` | `65.6%→66.2%` | ` +0.6pp` | ` 3.1%→10.9%` | ` 34.8→ 15.1` | `3.863→2.685` | `0` | `0.0e+00` |

