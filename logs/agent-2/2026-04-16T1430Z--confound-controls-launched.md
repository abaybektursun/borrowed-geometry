# 2026-04-16T14:30Z — Confound Control Experiments Launched

**Agent**: agent-2 | **Branch**: `exp/CA_confound_controls` | **Compute**: GH200 480GB
**Purpose**: Address 3 confounds in CA cross-domain transfer results

## 5 runs launched (all CA Rule 90, 50k steps)

| # | Config | Backbone | Hidden dim | ~Trainable | Controls for |
|---|---|---|---|---|---|
| 1 | CA_FRT_r90_s42 | FrozenRandomTransformer 6L, nhead=32 | 5376 | ~6.1M | CRITICAL: random attention (proper 1/√d) vs LSTM |
| 2 | CA_FRT_r90_s1337 | FrozenRandomTransformer 6L, nhead=32 | 5376 | ~6.1M | Replication of #1 |
| 3 | CA_A2_r90_s42 | RandomSlice L24-29 (frozen, Gemma arch) | 5376 | ~6.1M | Random Gemma attention (known scaling=1.0 issue) |
| 4 | CA_A1_r90_s42 | Identity (pass-through + LN) | 5376 | ~6.1M | Width without computation |
| 5 | CA_A0L_r90_s42 | LSTM hidden_dim=864 | 864 | ~6.0M | Param-matched LSTM |

## GPU status
- 40GB / 98GB HBM3 used (all 5 in parallel)
- A1, A0L running ~10× faster than FRT, A2 (lightweight backbones)

## Audit flags addressed
- **Flag 1 (FRT no RoPE)**: Noted for interpretation. A2 has RoPE, covers arch-match.
- **Flag 2 (nhead)**: Fixed nhead=12→32 (head_dim=168, matches Gemma4 partition). Killed and relaunched FRT before step 1000.

## Comparison baselines (from exp/CA_cross_domain)
- A0 (LSTM 256): L10=0.241, L20=0.335, L30=0.403 (mean of 2 seeds)
- A5 (Gemma L24-29): L10=0.000, L20=0.0002, L30=0.257 (best-ckpt, mean of 2 seeds)
