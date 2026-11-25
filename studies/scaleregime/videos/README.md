# SCALEREGIME — First-Principles Explainer Video Series

A 5-episode, 1080p (`1920×1080`, 60 fps, H.264/AAC) Manim explainer series introducing the core linear-algebra and representation-geometry findings behind `SCALEREGIME` from first principles in 3Blue1Brown visual style with unhurried documentary narration (**9m 32s** total).

## Narration & Visual Engine

- **Visuals:** **Manim Community v0.22.1** (`Scene` & `ThreeDScene`) on a `#0A0E17` dark canvas with signature 3B1B palette (`#58C4DD`, `#F0AC5F`, `#83C167`, `#FC6255`, `#B189C6`), `STIX Two Text` math typography, `Avenir Next` UI typography, continuous geometric morphisms, and beat-synchronized pacing (~101–127 s per episode).
- **Voice:** **Kokoro-82M** (`hexgrad/Kokoro-82M`, `voice="af_heart"`, `speed=0.96`, 24 kHz neural TTS → 80 Hz highpass + 2:1 gentle compression → `-16.0 LUFS` broadcast master at 48 kHz stereo), matching the FuelOS pitch-deck narration voice and mastering chain.

## Episodes

| # | Video | Duration | Size | Core Concept | Generator Script |
|---|---|---:|---:|---|---|
| **Full Series** | `scaleregime_full_series.mp4` | 9m 32s | 40.9 MB | All 5 episodes stitched seamlessly (`-movflags +faststart`) | — |
| **Ep 01** | `ep01_privileged_basis.mp4` | 119.9 s | 8.6 MB | **Why Neuron Axes Matter:** SwiGLU MLP activations, continuous orthogonal rotation test ($Q^\top Q = I$), top-16 outlier protection (`BPR_bulk`), and 15-model / 12-probe proof | [`ep01_privileged_basis.py`](ep01_privileged_basis.py) |
| **Ep 02** | `ep02_moe_factorization.mp4` | 127.3 s | 8.7 MB | **Scale vs. Routing:** Exact MoE factorization ($\mathrm{BPR}_{\text{across}} = \mathrm{BPR}_{\text{within}} \times \mathrm{BPR}_{\text{inter}}$), monotonic router-skew scaling (`1.00 → 4.09×`), and the shared-expert confound | [`ep02_moe_factorization.py`](ep02_moe_factorization.py) |
| **Ep 03** | `ep03_subspace_flip.mp4` | 114.5 s | 7.7 MB | **The 60-Layer Subspace Flip:** Multiplicative depth compounding ($d/L$), dynamic sparse neuron axes vs. fixed `W_down` SVD singular ellipse (`0.11×` on `Qwen3-32B` / `-0.29×` on `Gemma-4-31B` vs. `1.77–3.52×` on MoEs), and write-space effective rank | [`ep03_subspace_flip.py`](ep03_subspace_flip.py) |
| **Ep 04** | `ep04_angular_vs_radial.mp4` | 101.5 s | 8.1 MB | **Direction vs. Length:** Universal middle-layer U-trough, polar decomposition of pruning error (`89–107%` angular tilt across `14/14` models), and 3D `post_feedforward_layernorm` hypersphere invariance confirmed blind `4/4` on `Gemma 4` | [`ep04_angular_vs_radial.py`](ep04_angular_vs_radial.py) |
| **Ep 05** | `ep05_causal_spillover.mp4` | 109.1 s | 7.8 MB | **Sparsity Is Not Modularity:** Off-target causal spillover (`grad × act` + matched controls), decoupling from static `BPR_bulk`, and the two-factor geometric law (residual width `d_model` × conditional MoE routing) | [`ep05_causal_spillover.py`](ep05_causal_spillover.py) |

## Re-Rendering Locally

All 5 episodes and contact sheets are rendered cleanly from pure Python + Manim + Kokoro-82M + `ffmpeg` using [`engine.py`](engine.py) via the isolated `.manim_venv`:

```bash
.manim_venv/bin/python studies/scaleregime/videos/ep01_privileged_basis.py
.manim_venv/bin/python studies/scaleregime/videos/ep02_moe_factorization.py
.manim_venv/bin/python studies/scaleregime/videos/ep03_subspace_flip.py
.manim_venv/bin/python studies/scaleregime/videos/ep04_angular_vs_radial.py
.manim_venv/bin/python studies/scaleregime/videos/ep05_causal_spillover.py
```

Each script outputs its 1080p60 MP4 and a 6-frame `3×2` visual QA contact sheet (`contact_epNN.png`) alongside it (both ignored by `.gitignore`).
