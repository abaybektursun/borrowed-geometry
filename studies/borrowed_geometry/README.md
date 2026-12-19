# Borrowed Geometry — Revitalized

**Core question (Platonic Computation via simple frozen transfer):**
Using a **frozen pretrained LLM** (a contiguous mid-depth slice of frozen transformer layers) wrapped in nothing more than a tiny trainable linear encoder and linear decoder — classic, dead-simple transfer learning (`Linear → FrozenSlice → Linear`, **no LoRA, no NTM, no FiLM, no extra adapter**) — can we transfer into genuinely unseen non-language tasks and domains and get clean, unexpected results?

The Platonic Representation Hypothesis (Huh et al., 2024) argues that scaling drives models toward shared *representations*. Here we test the companion hypothesis of **Platonic Computation**: that pretrained mid-depth layers contain reusable, compositional *computational operators* (content-addressed retrieval, multi-hop binding, in-context statistical inference, dynamical state tracking) that transfer zero-gradient across unseen input modalities.

---

## Anti-Slop Principles

Every addition to this directory must earn its place against four strict rules:

1. **Simplest possible interface:** `Linear(in_dim, H) → FrozenSlice → Linear(H, out_dim)`. Modern Pre-RMSNorm layers are already scale-invariant; optional `InputStatsMatcher` stays strictly opt-in (tested only via explicit ablation).
2. **Controls that kill every cheap explanation:**
   - Match `rope_base` (`500K`/`1M`) on `MT-RoPE` and `FRT-RoPE`, AND include **`MT-RoPE-RandPos`** (Ruoss et al., ACL 2023 randomized monotonic position offsets during training) so length-OOD wins cannot be dismissed as "the LLM saw longer contexts during pretraining."
   - Include **compact `MT-RoPE`** (`H=256/512`) alongside wide `MT-RoPE` so from-scratch optimization isn't artificially handicapped by over-wide random init.
   - Include **fixed-length low-data sweeps** ($N \in \{200, 500, 2000, 10000\}$ at fixed `L=16/20`) where zero length extrapolation exists.
   - Include **`RowShuffle`** (exact same architecture + RoPE + norms, permuted linear rows) and **`LayerShuffle`** (intact layers in permuted depth order).
3. **Verify at the metal:** Log both `best` and `final` metrics, exact Bayes error floors, seed variance ($n \ge 3$), and inspect raw predictions before interpreting aggregates.
4. **Multi-family replication before general claims:** Any positive finding must replicate across $\ge 2$ distinct open model families (`Llama-3.1`, `Qwen2.5`/`Qwen3`, `Gemma`).

---

## What Survived Raw-Data Audit From `archive/borrowed-geometry/`

Only one core frozen-transfer signal from the archive survived direct raw-JSON & source-code verification cleanly (everything else stays in `archive/` until re-tested without the original code bugs):

- **Associative Recall length-OOD transfer (`L=2–8` train → `L=30` eval, 3.75× OOD):**
  - 3 frozen Gemma 4 31B layers (`L25–27`, no NTM, 118K linear params) reached **`L30 = 0.0415` best (`0.0498` final)** — near the `0.0268` birthday-paradox collision floor of 8-bit keys.
  - `A7_1layer` (`L27` alone) failed (`L30 = 0.4385`) → requires $\ge 2$-layer composition.
  - `row_shuffle` (exact same Gemma layers + RoPE + norms, permuted linear rows) solved in-distribution (`L4 = 0.0015`, `L8 = 0.0083`) but collapsed OOD (`L30 = 0.413–0.440`).
  - `layer_shuffle` (intact pretrained layers in permuted order) still solved OOD (`L30 = 0.045–0.066`).
  - *Confound to close first:* archived `MT` and `FRT` baselines had **no positional encoding (NoPE)** and ran flat LR.

*(Archived bugs explicitly left behind: raw-L0-embedding `text_probe_v2.py` skipping L0–L23, reverse-fill 19-step `evaluate_online()` buffer bug in D4RL Walker2d, `T=2` constant-goal last-token bottleneck in OGBench `GemmaIQL`, and 50%-overlap sample-split leakage in LIBERO offline probes.)*

---

## Layout

```text
studies/borrowed_geometry/
├── README.md           # Vision, anti-slop rules, verified archive anchor
├── lib/
│   ├── tasks.py        # AssociativeRecallTask (unique & collision) + MultiHopRecallTask (2-hop)
│   ├── backbones.py    # FrozenHFSlice (+ RowShuffle/LayerShuffle), RoPETransformer (MT/FRT + RandPos), optional InputStatsMatcher
│   └── transfer.py     # Minimal Linear -> Backbone -> Linear wrapper + fp32 cosine train/eval (online & fixed-N low-data)
└── tests/
    └── test_core.py    # Gate-2 CPU parity, sliding-window, bf16 backward, and invariance tests
```

---

## Iterative Experiment Roadmap

1. **Experiment 1 (Gate-0 Honest Control Test — Algorithmic Composition & Sample Efficiency):**
   - Two distinct families (`Llama-3.1-8B` and `Qwen2.5-7B`), mid-depth `3L` & `6L` slices, pure `Linear → FrozenSlice → Linear`.
   - **Test 1A (Length-OOD vs. RandPos control):** 1-hop `AssociativeRecallTask` (`L=2–8 → L=30–60`) and 2-hop `MultiHopRecallTask` (`A → B → V`, `L=2–6 → L=16–30`) against `RowShuffle`, `LayerShuffle`, `FRT-RoPE`, `MT-RoPE` (matched `rope_base`), and `MT-RoPE-RandPos`.
   - **Test 1B (Zero-OOD Low-Data Sample Efficiency):** Fixed `L=16` on 1-hop & 2-hop recall with finite training sets $N \in \{200, 500, 2000, 10000\}$.
   - **Test 1C (Real-Text Causal Link):** Score heads on full-model `L0→L_end` English text (proper BOS, masked self-attention) and ablate top language induction heads vs. entropy-matched random heads.
2. **Experiment 2 (Unseen Non-Language Real Domains — only after Exp 1 lands cleanly):**
   - **In-Context Continuous Regression / Rotated Tabular ICL** (exact Ridge/k-NN Bayes baselines).
   - **In-Context Physical System Identification** (coupled oscillators / Lotka-Volterra / Lorenz with unseen parameters per trajectory, vs. AR($p$)/Kalman).
   - **Low-Data Real Multivariate Time Series (UEA / PhysioNet ECG & EEG)** (vs. MiniROCKET, 1D-CNN, `MT-RoPE`, `FRT-RoPE`, `RowShuffle`).
