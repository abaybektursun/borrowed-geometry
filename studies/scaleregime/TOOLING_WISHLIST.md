# SCALEREGIME — Tooling, Library, Kernel & Hardware Wishlist (Living Log)

Tracks concrete tooling gaps, standard-library features, GPU kernel accelerations, and infrastructure alignments discovered while executing `SCALEREGIME` (2026-11-25). Every entry cites the exact observed bottleneck and measured/projected impact.

---

## 1. Standard Library & `transformers` / PyTorch API Gaps

1. **First-class pre-`down_proj` / post-gating hook points inside fused 3D MoE `Experts.forward` (`transformers 5.x`):**
   - *Pain observed:* `transformers 5.22/5.24` unified MoE weights into 3D `gate_up_proj` / `down_proj` parameters behind `@use_experts_implementation` (`grouped_mm`), leaving **zero** submodule boundary at the SwiGLU post-activation `h = act(gate) * up`! Intercepting `h` requires re-implementing `Experts.forward` in Python, which (a) loses `grouped_mm` fusion and (b) creates `3e-4` to `1e-3` nats `bf16` rounding drift vs HF's fused kernel (`G_IDENT` on `OLMoE`, `30B-A3B`, `35B-A3B`).
   - *Wish:* An official `experts_act_hook(h_packed, expert_offsets, top_k_weights) -> h_packed` callback inside `torch._grouped_mm` / HF `Experts.forward` so interpretability interventions run inside the native fused kernel with **exact `0.0` identity parity** and zero throughput loss.

2. **Standardized `find_mlp_blocks(model)` / Architecture Introspection Protocol in `transformers`:**
   - *Pain observed:* Layer containers live at `model.layers` (`Qwen3`), `model.language_model.layers` (`Gemma4`), with 4 incompatible MLP layouts (`dense`, `moe`, `moe_shared`, `parallel_dense_moe` with separate `post_feedforward_layernorm_{1,2}` and variable `double_wide_mlp` width in `Gemma-4-E2B`). Every interp lab rewrites brittle `hasattr` walkers.
   - *Wish:* A built-in `model.iter_mlp_blocks()` metadata API exposing `(layer_idx, kind, d_model, d_active, d_total, norm_hooks, shared_expert, parallel_branches)` across all HF architectures.

3. **Native `torch.linalg` Gram Representer / Dual Linear Probe Solver (`d >> n`):**
   - *Pain observed:* Economy SVD on `[256, 98304]` (`Qwen3-30B-A3B` I2 probes) stalled CPU for `>39 min` across 168 CV folds. Switching to exact `n × n` Gram eigendecomposition (`K = X @ X.T`) cut each reduction from `~15s -> 0.031s` (`~480×` speedup) at `1.55e-14` relative error.
   - *Wish:* `sklearn` / PyTorch probing utilities (`l2_logreg_dual`) that automatically dispatch to GPU `n × n` Gram eigendecomposition whenever `d > 2n`, plus batched multi-`C` / multi-seed / multi-layer parallel probe solving on GPU.

4. **Built-in GPU-Resident Streaming Second-Moment & Effective-Rank Accumulator:**
   - *Pain observed:* Computing `r_eff` via CPU `np.linalg.eigvalsh` on `40–64` layers of `[5120, 5120]` covariance matrices took `226s/arm` (`11+ min` on `Qwen3-14B`). Moving `eigvalsh` to CUDA cut it to `<1s`.
   - *Wish:* A lightweight `torch.stats.StreamingCovRank` accumulator supporting fp32/fp64 CUDA `addmm_` + on-device `eigvalsh`, kurtosis, Gini, and top-k energy shares with zero host syncs.

5. **Deterministic / Reproducible `bf16` Scatter-Add & `grouped_mm` Parity Mode:**
   - *Pain observed:* CUDA `bf16` `index_add_` and `grouped_mm` vs `F.linear` accumulate in different orders across tokens/experts, producing `~5e-4–1e-3` NLL drift on 16–48 layer MoEs even for an exact identity hook.
   - *Wish:* A `torch.use_fp32_accum_scatter(True)` flag or deterministic `bf16 -> fp32 -> bf16` reduction option in `grouped_mm` / `index_add_` for exact causal intervention baselines.

---

## 2. Custom GPU Kernels & Algorithmic Accelerations

6. **Fused Triton Kernel for 2-Pass Permuted Signed Orthonormal DCT-II (`Q_{2\Pi}`) + Top-K Masking:**
   - *Pain observed:* `rot_within` / `rot_across` currently runs 4 separate `torch.fft.rfft`/`irfft` + permutation + `topk` passes in PyTorch eager mode, making rotated arms `2–4×` slower than native arms (e.g., `16–32s` vs `6–10s` on `Qwen3-14B/32B`) and allocating temporary fp32 buffers per layer.
   - *Wish:* A single fused Triton/CUDA kernel (`fused_q2pi_topk_mask(h, p, seed)`) keeping the `[tile, d_exp]` block in SRAM/shared memory — applying `D_1 -> DCT -> D_2 -> Pi -> DCT -> D_3 -> topk -> inverse` in one memory round-trip (`5–10×` faster, `0` extra VRAM).

7. **Fused Triton Sparse-Activation Masked `grouped_mm` (Direct Speedup for Law 2 / W4-B Depth-Adaptive Pruning!):**
   - *Pain observed:* Our W4-B experiments mask 90% of post-activation neurons (93% early/late, 84% mid), yet dense/MoE `down_proj` still multiplies all 100% of columns including zeros!
   - *Wish:* A fused `swiglu_topk_down_proj` kernel that computes `act(gate) * up`, keeps only the top `k_l` active indices per token (using per-layer depth-adaptive `k_l` from our W4-B schedule), and performs a sparse gather-GEMM against `W_down[:, idx]` — turning 90% dynamic activation sparsity into real `3–6×` wall-clock inference speedup on Blackwell/Ada GPUs.

8. **Batched Multi-Arm Counterfactual Evaluation (Shared Prefix / Forked Residual Pass):**
   - *Pain observed:* Running 39–57 arms on `Qwen3.6-35B-A3B` (`55s/arm`, 50 min total) recomputes identical tokenization, embeddings, and all un-intervened layers (e.g., in `band_late` arms, layers `0..26` are 100% identical to `identity`!).
   - *Wish:* A **layer-checkpointed counterfactual fork engine** that caches the residual stream at layer `L_start` once during `identity`, then evaluates `band_mid`, `band_late`, `post_se`, and multi-seed rotations starting directly from `L_start` (cutting band/depth sweeps by `2–3×` immediately, and `3–5×` on slow linear-attention models like DeltaNet!).

9. **Exact Layer-Local Jacobian / Early-Exit Checkpointed `grad × act` Engine (for `I3` Causal Attribution):**
   - *Pain observed:* Computing upstream neuron attribution for 96 target pairs across 3 depths required writing bespoke early-exit forward + gradient-checkpointed backward wrappers with single-hook MoE concatenation (`lib/spillover.py`), plus a custom 3-stage `L_inf` Chebyshev matched-control solver.
   - *Wish:* A reusable library primitive `attrib.upstream_drivers(model, target_neurons, k_top, checkpoint=True, early_exit=True)` with built-in energy+write-norm matched control sampling (`±ε` Chebyshev solver) and RMSNorm radial-coupling decomposition (`δ||x||/||x||`).

10. **Pre-Built Binary Wheels for Hybrid Linear-Attention Kernels (`flash-linear-attention` / `causal-conv1d`):**
    - *Pain observed:* `Qwen3.6-35B-A3B` (3:1 Gated DeltaNet) fell back to slow PyTorch eager recurrence (`55s/arm` vs `13s/arm` on `Qwen3-30B-A3B`, `4.2×` slower!) because building `causal-conv1d` / `fla` from source on rented cloud GPUs risks 15-min compilation failures.
    - *Wish:* Pre-built PyTorch/CUDA wheel matrix (or `torch.compile`-native DeltaNet chunkwise Triton kernel shipped inside `transformers`) so hybrid SSM/DeltaNet models run at full hardware speed out of the box.

---

## 3. Research Workflow, Verification & Cloud Infrastructure Tooling

11. **Hardware-Aware Adaptive Batch-Size & VRAM Auto-Tuner:**
    - *Pain observed:* Manually guessing `--batch-size 4` vs `8` across `L40S 45GB` vs `RTX PRO 6000 96GB` vs `Colab L4 24GB` across 15 models (`0.6B–35B`).
    - *Wish:* `--batch-size auto` that runs 1 micro-probe batch at startup and picks the largest power-of-2 batch size staying under `80%` VRAM with OOM-safe fallback.

12. **Resumable Arm-Level Checkpoint + Private Per-Window Loss Store (`metrics_windows.npz`):**
    - *Pain observed:* When `Qwen3-30B-A3B` stalled inside old I2 after finishing 55/55 I1 arms, `metrics.json` stripped `_per_window_nll` (needed for 10,000-draw paired bootstrap CIs), forcing a full 18-min re-run instead of resuming at I2.
    - *Wish:* Standard `run_model` persistence that always saves `per_window_nll.npz` alongside `metrics.json` and supports `--resume` at arm granularity (skipping completed arms and jumping straight to remaining arms or I2).

13. **Zero-Friction Multi-Provider GPU Broker with Pre-Warmed HF Cache & Auto-Teardown:**
    - *Pain observed:* Colab `G4`/`A100` returned HTTP 503 while `L4` worked; Vast.ai worked immediately at `17.9 Gbps` NVMe download, but required manual SSH/tarball sync and manual instance destruction.
    - *Wish:* A unified `gpu run` broker that tries free Colab credits first (with fast 503 detection), falls back seamlessly to Vast.ai/AWS only for tiers unavailable on Colab, mirrors `results/` to S3 live, and enforces hard idle auto-teardown timers (`--idle-kill-min 10`).

14. **Strict Research-Hygiene Linter & Pre-Registration Guard (`seal-guard`):**
    - *Pain observed:* Keeping sealed holdout models (`Gemma 4`) strictly untouched until `scaleregime-pred-gemma4` is tagged, enforcing strict `\n`-only JSONL parsing (immune to `U+2028/U+2029`), and verifying `manifest_sha256` parity across waves required bespoke checks in `analyze.py` and `gates.py`.
    - *Wish:* A reusable `interp-guard` CLI package providing cryptographic dataset manifests, sealed-model download blockers (blocking HF download of sealed IDs until a git tag exists), strict JSONL sample validators, and automatic failing-input gate verification.

15. **Model Health & Prompt-Format Smoke Check Built Into Eval Runners (`chat_sanity` alongside raw `NLL_0`):**
    - *Pain observed:* Heavily post-trained reasoning/chat models (`google/gemma-4-26B-A4B-it`, `±30` logit softcap, `<|turn>user` / `<|channel>thought` format) exhibit `NLL_0 = 9.855` on raw non-chat WikiText chunks (and `loss = 4.90` on raw prose) even while generating coherent chat completions and predicting deterministic WikiText continuations at `p = 0.9999999`. Distinguishing genuine `-it` logit sharpness from a `transformers` weight-loading or attention bug required an ad-hoc SSH diagnostic.
    - *Wish:* A standard 2-second startup sanity check in every causal-LM eval harness that verifies (a) `lm_head` / `embed_tokens` norm & tying, (b) one chat-formatted greedy completion, and (c) one high-predictability completion, logging all three in `controls.json`.

16. **Scale-Normalized Numerical Parity Gates (`|ΔNLL| / NLL_0`) + Exact Untouched-Branch Passthrough:**
    - *Pain observed:* On `Gemma 4 26B-A4B-it` (`NLL_0 = 9.855`, `4.3×` higher than Qwen3, with 128-expert discrete top-8 routing), a `3e-7` fp32 `Q^T Q` roundtrip cast to `bf16` flipped discrete expert selections enough to produce `ΔNLL = -0.0084` (`0.085%` of `NLL_0`), tripping a fixed `2e-3` nats gate calibrated on `NLL_0 ≈ 2.3`. Simultaneously, wrapping an untouched MoE branch in Python `F.linear` instead of calling `orig_forward` (`grouped_mm`) injected `bf16` kernel drift into `branch="dense"` runs.
    - *Wish:* Gate tolerances expressed as `max(abs_floor, rel_tol * |NLL_0|)` alongside exact algebraic `fp32` unit checks (`< 1e-5`), and hook frameworks that automatically bypass custom kernels on untouched branches when `collect_stats=False`.

17. **Non-Blocking Detached Launch & Reliable File Sync in Colab CLI (`cb run --detach` / `cb session cp`):**
    - *Pain observed:* `cb run` hung in a blocking `colab exec --timeout 0.0` loop on `L4`, and raw `colab exec` websockets dropped mid-launch. Switching to `cb session up` + `cb session exec --file` (packaging a 125 KB tarball via base64 into a detached `start_new_session=True` worker) + `cb session ssh` worked immediately and cleanly.
    - *Wish:* First-class `cb session put <local> <remote>`, `cb session get <remote> <local>`, and `cb session launch --detach <script>` subcommands built into `infra/colab/cb` so detached GPU runs and artifact retrieval never depend on brittle long-lived websockets.

18. **Built-In `post_feedforward_layernorm` / Normalization-Invariance Graph Detector:**
    - *Pain observed:* In `Gemma 4`, every MLP branch is followed by an explicit `post_feedforward_layernorm` (`_1` / `_2` / combined), making radial norm-scaling interventions (`isotropic_shrink_matched`, `rescaled_native`) mathematically invariant (`Iso/Nat ≈ 0`) up to RMSNorm `eps`, unlike pre-norm Qwen3 where radial shrinkage shifts residual norms directly.
    - *Wish:* Static FX / module-graph inspection (`detect_scale_invariant_sites(model)`) that flags whether a hook site feeds directly into an RMSNorm/LayerNorm before residual addition, preventing confounded radial vs angular interpretations across architectures.
