# SCALEREGIME — First-Principles Explainer Video Series

A 5-episode, 1080p (`1920×1080`, 60 fps, H.264/AAC) Manim explainer series introducing the core linear-algebra and representation-geometry findings behind `SCALEREGIME` from first principles in 3Blue1Brown visual style, with zero unexplained jargon, explicit **Pause & Predict** moments, continuous visual transitions, and unhurried documentary narration (**19m 14s** total).

## Narration & Visual Engine

- **Visuals:** **Manim Community v0.22.1** (`Scene` & `ThreeDScene`) on a `#0A0E17` dark canvas with signature 3B1B palette (`#58C4DD`, `#F0AC5F`, `#83C167`, `#FC6255`, `#B189C6`), `STIX Two Text` math typography, `Avenir Next` UI typography, continuous geometric morphisms, self-contained `make_progress_bar` meters, `self.ponder(...)` pause-and-predict prompts, and 2-frame-per-beat dense QA contact sheets.
- **Voice:** **Google Gemini 3.8 Flash TTS** (`gemini-3.8-flash-tts` via Vertex AI `project=fuelos`, `location=global`, voice `Sulafat` by default — configurable via `SCALEREGIME_TTS_VOICE`, directorial tone via `speechMetadata.style` for warm calm 3Blue1Brown pacing at ~115–145 wpm, 24 kHz WAV → transparent mastering to `-16.0 LUFS` at 48 kHz stereo, SHA-256 cached in `.tts_cache/`).

## Episodes

| # | Video | Duration | Size | Core Concept | Generator Script |
|---|---|---:|---:|---|---|
| **Full Series** | `scaleregime_full_series.mp4` | 19m 14s | 96 MB | All 5 episodes stitched seamlessly (`-movflags +faststart`) | — |
| **Ep 01** | `ep01_privileged_basis.mp4` | 4m 32s (271.6 s) | 18.2 MB | **Why Neuron Axes Matter:** `"The capital of France is ___" → "Paris"` concrete hook defining `ΔNLL`, bars-to-2D-vector morph, *Aligned Neuron Axes* vs. *Heavy-Tailed Illusion* (defined from concrete concept arrows), 42° orthogonal rotation Pause & Predict, top-16 utility-outlier vault (`BPR_bulk`), and 15-model / 12-probe proof | [`ep01_privileged_basis.py`](ep01_privileged_basis.py) |
| **Ep 02** | `ep02_moe_factorization.mp4` | 3m 51s (230.9 s) | 18.1 MB | **Scale vs. Routing:** Active- vs. total-matched dense controls, first-principles MoE layer anatomy, Pause & Predict between internal cleanliness vs. router skew, private-room (`Q_within`) vs. global (`Q_across`) rotations, exact product $\mathrm{BPR}_{\text{across}} = \mathrm{BPR}_{\text{within}} \times \mathrm{BPR}_{\text{inter}}$, monotonic router-skew scaling (`1.00 → 4.09×`), and the shared-expert control | [`ep02_moe_factorization.py`](ep02_moe_factorization.py) |
| **Ep 03** | `ep03_subspace_flip.mp4` | 3m 29s (208.8 s) | 14.4 MB | **The 60-Layer Subspace Flip:** Non-monotonic rebound at 60–64 layers, multiplicative compounding $(1+\varepsilon)^L$ and variance explained $R^2$ (`79% → 92%`), geometric `W_down` unit-circle-to-ellipse SVD intuition, Pause & Predict on the `16×` flip (`0.11×` on `Qwen3-32B` / `-0.29×` denoising on `Gemma-4-31B` vs. `1.77–3.52×` on MoEs), and write-space effective rank | [`ep03_subspace_flip.py`](ep03_subspace_flip.py) |
| **Ep 04** | `ep04_angular_vs_radial.mp4` | 3m 36s (216.1 s) | 17.2 MB | **Direction vs. Length:** Universal middle-layer U-trough, polar split of pruning error (length vs. direction), surgical Rescaled Native vs. Isotropic Shrink counterfactuals, 3D `Post-FFN RMSNorm` hypersphere Pause & Predict solved blind before seeing data, 14-model dissection (`89–107%` angular tilt), and `4/4` blind confirmation on `Gemma 4` | [`ep04_angular_vs_radial.py`](ep04_angular_vs_radial.py) |
| **Ep 05** | `ep05_causal_spillover.mp4` | 3m 47s (226.8 s) | 17.5 MB | **Sparsity Is Not Modularity:** Shared-whiteboard residual highway Pause & Predict, `grad × act` + `±10%` energy & write-norm matched random control protocol, decoupling from static `BPR_bulk` (Spearman $\rho$), two-factor geometric law (residual width `1/√d` × conditional routing), and the 4-law series synthesis | [`ep05_causal_spillover.py`](ep05_causal_spillover.py) |

## Re-Rendering Locally

All 5 episodes and dense per-beat QA contact sheets are rendered cleanly from pure Python + Manim + Vertex AI Gemini 3.8 Flash TTS (`gcloud auth`) + `ffmpeg` using [`engine.py`](engine.py) via the isolated `.manim_venv`:

```bash
.manim_venv/bin/python studies/scaleregime/videos/ep01_privileged_basis.py
.manim_venv/bin/python studies/scaleregime/videos/ep02_moe_factorization.py
.manim_venv/bin/python studies/scaleregime/videos/ep03_subspace_flip.py
.manim_venv/bin/python studies/scaleregime/videos/ep04_angular_vs_radial.py
.manim_venv/bin/python studies/scaleregime/videos/ep05_causal_spillover.py
```

Override the Gemini 3.8 voice if desired with `SCALEREGIME_TTS_VOICE=Charon` (or `Sadaltager`, `Sulafat`, etc.). Each script outputs its 1080p60 MP4 and a dense 2-frame-per-beat visual QA contact sheet (`contact_epNN.png`) alongside it (both ignored by `.gitignore`).
