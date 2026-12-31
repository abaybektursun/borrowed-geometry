# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['qwen25_3b_inst', 'llama32_3b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lu_partial_last3`, `lr=1e-05`, `heal_mix=wt2`, `steps=200`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lu_partial_last3`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reverse_last_k` | `2` | ` 12.9%` | ` 23.2%` | `+10.3pp` | `  0.4%` | `  5.9%` | `146590.02` | ` 56.68` | ` 34.4` | ` 36.1` |
| `sleb_ppl_greedy` | `2` | ` 47.8%` | ` 48.4%` | ` +0.7pp` | `  3.1%` | `  3.1%` | ` 27.71` | ` 19.15` | ` 41.0` | ` 42.0` |
| `mchi_det_greedy` | `2` | ` 52.7%` | ` 58.6%` | ` +5.9pp` | `  2.7%` | `  4.3%` | ` 74.60` | ` 27.52` | ` 52.7` | ` 56.2` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lu_partial_last3`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen25_3b_inst` | `reverse_last_k` | `27,28,29,30,31,32,33,34,35` | ` 6.4%→24.4%` | `+18.0pp` | ` 0.0%→ 0.0%` | `291365.9→ 70.2` | `12.458→4.680` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3%→46.9%` | ` +0.6pp` | ` 3.9%→ 3.1%` | ` 14.8→ 13.3` | `2.791→2.968` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5%→54.7%` | ` -0.8pp` | ` 2.3%→ 3.9%` | ` 42.1→ 25.9` | `3.852→3.679` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `reverse_last_k` | `21,22,23,24,25,26,27` | `19.3%→22.1%` | ` +2.7pp` | ` 0.8%→11.7%` | `1814.2→ 43.2` | `7.809→3.613` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `sleb_ppl_greedy` | `8,9,17,18,19,22,23` | `49.2%→50.0%` | ` +0.8pp` | ` 2.3%→ 3.1%` | ` 40.6→ 25.0` | `3.982→3.062` | `0` | `0.0e+00` |
| `llama32_3b_inst` | `mchi_det_greedy` | `15,17,18,22,23,25,26` | `50.0%→62.5%` | `+12.5pp` | ` 3.1%→ 4.7%` | `107.1→ 29.1` | `4.829→3.214` | `0` | `0.0e+00` |

