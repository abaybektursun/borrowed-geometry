# Exp 20D — Pruning Ablations (`sleb_bi_greedy` & `mchi_det_greedy_prot_l2`) + Post-Pruning LoRA Healing
- Part A Models: `[]` | Part B Heal Models: `['qwen25_3b_inst']` | Dry: `False`
- Eval counts: `GSM8K=128`, `ARC=128`, `Passkey-2K=32`, `MultiKey-3K=32`
- Healing config: `r=16`, `alpha=32.0`, `steps=400`, `seq_len=512`, `grad_accum=4`, `bs=1`, `lr=0.0002` (WikiText-2 `train` split only)

## Part B — 25%-Pruned Post-Pruning LoRA Recovery Healing (Before → After, Mean Across Models)
| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wt2_kld_greedy` | `1` | ` 46.9%` | ` 47.9%` | ` +1.0pp` | `  3.1%` | `  1.6%` | ` 14.83` | ` 10.19` | ` 31.5` | ` 35.9` |
| `mchi_det_greedy_prot_l2` | `1` | ` 56.4%` | ` 63.7%` | ` +7.2pp` | `  0.8%` | `  4.7%` | ` 25.68` | ` 12.58` | ` 52.9` | ` 57.8` |

## Per-Model Part B Healing Breakdown (25% Pruned, Before → After)
| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |
|---|---|---|---|---:|---|---|---|---:|---:|
| `qwen25_3b_inst` | `wt2_kld_greedy` | `3,16,17,18,19,20,21,22,23` | `46.9%→47.9%` | ` +1.0pp` | ` 3.1%→ 1.6%` | ` 14.8→ 10.2` | `2.791→2.268` | `0` | `0.0e+00` |
| `qwen25_3b_inst` | `mchi_det_greedy_prot_l2` | `3,6,10,13,21,22,23,28,29` | `56.4%→63.7%` | ` +7.2pp` | ` 0.8%→ 4.7%` | ` 25.7→ 12.6` | `3.526→2.454` | `0` | `0.0e+00` |

