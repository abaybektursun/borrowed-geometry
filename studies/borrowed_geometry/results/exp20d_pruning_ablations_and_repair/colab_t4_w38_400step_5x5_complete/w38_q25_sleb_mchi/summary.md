# Exp 20D — Pruning Baselines (`iter_bi_greedy`, `sleb_ppl_greedy`, `reverse_last_k`, `reverse_penult_k`, `mchi_det_greedy_prot_l2`) + Post-Pruning Healing
- Part A Models: `[]` (`methods=['iter_bi_greedy', 'mchi_det_greedy_prot_l2']`) | Part B Heal Models: `['qwen25_3b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `heal_mode=lora`, `r=16`, `alpha=32.0`, `lr=0.0002`, `heal_mix=wt2`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning Recovery Healing (`heal_mode=lora`, `heal_mix=wt2`, Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sleb_ppl_greedy` | `1` | ` 46.3%` | ` 47.9%` | ` +1.6pp` | `  3.9%` | `  1.6%` | ` 14.83` | ` 10.19` | ` 31.3` | ` 35.7` |
| `mchi_det_greedy` | `1` | ` 55.5%` | ` 65.8%` | `+10.3pp` | `  2.3%` | `  6.2%` | ` 42.10` | ` 15.18` | ` 49.0` | ` 57.4` |

## Per-Model Part B Healing Breakdown (25% Pruned, `heal_mode=lora`, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen25_3b_inst` | `sleb_ppl_greedy` | `3,16,17,18,19,20,21,22,23` | `46.3%→47.9%` | ` +1.6pp` | ` 3.9%→ 1.6%` | ` 14.8→ 10.2` | `2.791→2.267` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy` | `6,9,13,22,23,28,29,30,34` | `55.5%→65.8%` | `+10.3pp` | ` 2.3%→ 6.2%` | ` 42.1→ 15.2` | `3.854→2.660` | `0` | `0.0e+00` |

