# Exp 19C — Compression & Alignment Circuit Health Card Pooled Calibration
- Total checkpoints: `80` across `['gemma2_9b_it', 'llama31_8b_inst', 'mistral7b_inst', 'qwen25_3b_inst', 'qwen25_7b_inst']`

## Pooled Compression Verdict
- **Circuit Health Index (CHI):** `rho = +0.910` (`p = 1.26e-27`)
- **WikiText-2 log-PPL:** `rho = +0.869` (`p = 1.66e-22`)
- **Stage-0 Weight-Only:** `rho = -0.251` (`p = 0.0362`)
- **Paired Bootstrap Δρ (CHI − PPL):** `+0.040` (`95% CI [-0.026, +0.116]`, `p = 0.1219`)
- **Pre-Registered Bar (`rho >= 0.80, Δrho >= +0.15, p < 0.05`):** `CHI=FAIL/PARTIAL` | `M-CHI=FAIL/PARTIAL`

### Silent Failures (Downstream Drop >= 10pp while WT2 PPL Ratio <= 1.10x)
