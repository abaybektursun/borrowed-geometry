# SCALEREGIME — First-Principles Explainer Video Series

A 5-episode, 1080p (`1920×1080`, 30 fps, H.264/AAC) narrated visual explainer series introducing the core linear-algebra and representation-geometry concepts behind `SCALEREGIME` from first principles.

## Episodes

| # | Video | Duration | Core Concept | Generator Script |
|---|---|---:|---|---|
| **Full Series** | `scaleregime_full_series.mp4` | 5m 10s | All 5 episodes stitched seamlessly | — |
| **Ep 01** | `ep01_privileged_basis.mp4` | 62.6 s | **Why Neuron Axes Matter:** SwiGLU activations, exact orthogonal rotation test ($Q^T Q = I$), outlier protection (`BPR_bulk`), and 15-model / 12-probe proof | [`ep01_privileged_basis.py`](ep01_privileged_basis.py) |
| **Ep 02** | `ep02_moe_factorization.mp4` | 61.5 s | **Scale vs. Routing:** Exact MoE factorization ($\mathrm{BPR}_{\text{across}} = \mathrm{BPR}_{\text{within}} \times \mathrm{BPR}_{\text{inter}}$), monotonic router-skew scaling (`1.00 → 4.09×`), and the shared-expert confound | [`ep02_moe_factorization.py`](ep02_moe_factorization.py) |
| **Ep 03** | `ep03_subspace_flip.mp4` | 60.3 s | **The 60-Layer Subspace Flip:** Depth compounding ($d/L$), dynamic sparse axes vs. fixed `W_down` SVD truncation (`0.11×` on `Qwen3-32B` vs. `1.77–3.52×` on MoEs), and write-space effective rank | [`ep03_subspace_flip.py`](ep03_subspace_flip.py) |
| **Ep 04** | `ep04_angular_vs_radial.mp4` | 59.1 s | **Direction vs. Length:** Middle-layer U-trough, polar decomposition of pruning error (angular distortion drives `89–107%` of loss), and `Gemma 4`'s `post_feedforward_layernorm` sphere invariance | [`ep04_angular_vs_radial.py`](ep04_angular_vs_radial.py) |
| **Ep 05** | `ep05_causal_spillover.mp4` | 67.0 s | **Sparsity vs. Modularity:** Causal off-target spillover (`grad × act` + matched controls), decoupling from static `BPR`, and the two-factor law (residual width `d_model` × conditional routing at fixed width) | [`ep05_causal_spillover.py`](ep05_causal_spillover.py) |

## Re-Rendering Locally

All 5 videos are 100% reproducible from pure Python + `ffmpeg` + AWS Polly Generative (`Matthew`, 24 kHz, `--profile fuelos --region us-east-1`) using the shared engine [`engine.py`](engine.py):

```bash
python3 studies/scaleregime/videos/ep01_privileged_basis.py
python3 studies/scaleregime/videos/ep02_moe_factorization.py
python3 studies/scaleregime/videos/ep03_subspace_flip.py
python3 studies/scaleregime/videos/ep04_angular_vs_radial.py
python3 studies/scaleregime/videos/ep05_causal_spillover.py
```
