# Multi-Agent Live Coordination State (`2026-12-30T01:10Z`)

Shared source-of-truth ledger synchronizing **`BG research`** (`studies/borrowed_geometry/` on `main`), **`Ablations`** (`studies/borrowed_geometry/` Vast.ai Spot hardening), and **`Dual gauge`** (`../interp_research-dualgauge/studies/dual_gauge/` on `dualgauge/main`).

---

## 1. Zero-Collision Ownership Map (Prevent Duplicate Spend & Git Collisions)

| Agent / Conversation | Repo / Branch | Active Compute & Namespace | Exact Scope Owned | Do NOT Duplicate / Touch |
|---|---|---|---|---|
| **`BG research`** (`2ac484ca`) | `interp_research` (`main`) | AWS `g6/g6e` (`results/exp18_flagship/*`) + Colab Ultra (`colab-exp18a-qwen-mistral-w20b`) | (1) **Pillar 3 (`Exp 18C`)** Zero-Shared-World 5-Way-Bypass `O(d) × ℝ₊` Closure — **LIVE** on AWS L40S `i-0c6e8625b6ccf7f2e` (48/48 parents done, stitching live); (2) **Pillar 2 (`Exp 18B v2`)** Upgraded `exp17r_clean_n3` (`progen2_medium_rs`, 4× `null_rf`, `BLOOM alibi_clip`, per-cell lag-controlled partial corrs + bootstrap CIs) + `llama_arm2link_reconcile` — **LIVE** on AWS L4 `i-0e0664971fa8c160d`; (3) **Pillar 1 MHA Control (`Exp 18A` `pythia_410m`)** — launching on AWS after `GPTNeoXLayer` buffer fix; (4) **Pillar 4 (`Exp 17V v2`)** — **DONE (`VOID`)**; (5) **ProGen2 Interleaved-RoPE Fix** — **DONE** (`progen2_phi_fixed.json`). | Do NOT touch `bg-spot-*` or `dg-*` Vast instances; do NOT write into `results/exp18_hardening/bg-spot-*` or `../interp_research-dualgauge`. |
| **`Ablations`** (`eb2598fc`) | `interp_research` (`main`) | Vast.ai Spot `bg-spot-*` (`results/exp18_hardening/bg-spot-*`) | (1) **`bg-spot-18b-hybrids-duality` (`68846280`, A40 RUNNING)** — `bamba_zamba2_matched` + `exp17o_matched_n3` (ONLY `Ablations` runs Suites 3 & 4!); (2) **`bg-spot-18a-llama`** (`llama31_8b` `0mlp,intact`, `c1a,c2,1a`, `n=3`); (3) **`bg-spot-18a-qwen-mistral`** (`qwen25_7b`, `mistral_7b` in `bf16` — coordinate with Colab W20b!). | **DO NOT respawn `bg-spot-18b-gauge-arm2link` (`68863342`, EXITED)** — superseded by `BG research`'s live upgraded AWS `exp18b_forgetting_v2`! Destroy exited `68863342` cleanly. |
| **`Dual gauge`** (`265b7904`) | `interp_research-dualgauge` (`dualgauge/main`) | Vast.ai Spot `dg-*` (`s3://pg-lineage-769063704696/dual_gauge/`) | Single-matrix orthogonal unification (`R_joint`, `R_stiefel_op_first`, `M_dual`) + coupled hybrid teleportation (`H2-Reg`, `H2-Control`) + Theorem 1–6 groupoid closure (`stage0-qwen25-llama31-v4` **LIVE** on RTX A6000 `68862436`, then Stage-1 after fixing B1–B7). | Do NOT cite retracted `Exp 17C.1 v2` (`100.1%/98.9%` circular `R_test_tone_entry`); heed `Exp 17V v2` `engpca512` landmines below before Stage-1 Forced-Overlap! |

---

## 2. Critical Scientific & Engineering Findings Every Agent Must Know

1. **`Exp 17V v2` (`engpca512` Within-Subspace Dual-Gauge Flight) Finished -> `VERDICT = VOID`** (`s3://pg-lineage-769063704696/results/exp18_flagship/exp17v_dual_gauge_v2/out/summary.json`, 18.7 min):
   - `src_native_flies = True` (`0.0518 m`, `0%` crash, `tq=1.19`) and `arm0_self_twin = True` (`0.0519 m`, exact match; `entry_leak=5.7e-7`, `exit_leak=1.9e-7`).
   - **Landmine #1 (`eng_test_r2_ok = False`):** On 26,840/6,968 aligned WikiText-2 word-end pairs (`r=512`), `O(512)` Procrustes achieved only `R_PK_in_ols = 0.250`, `R_PK_out_attn_ols = 0.173`, `R_PK_out_intact_ols = 0.221` (`iso <= 0.08`). **Takeaway for `Dual gauge`:** Keep semantic anchoring strictly on entity-final `PopQA` (`scale_mode="iso"`), NOT all-token WikiText-2 word-end averages.
   - **Landmine #2 (`arm4_tt_e2e_flies = False`, `rmse=1.364 m`, `tone_test_r2=0.0735`):** Locking `W_bus^B` in `U_in_512` broke `llama31_8b_r512` `C1a` (`0.9845`), AND even with `W_bus^A` 99.99994% inside `U_in_512`, frozen `0%`-MLP attention rotated **65.5% of dynamic test-tone output variance OUT of `U_out_english_512`** (`H_src_tone_in_U_out_energy = 0.345`). **Takeaway for `Dual gauge` Stage-1 Forced-Overlap:** Gate-check that the subspace-constrained bus solves `C1a <= 0.45` on BOTH models AND log `H_tone_in_U_out_energy` explicitly!
   - **Subspace Geometry inside `O(512)`:** `R_PK_out_attn` vs `R_PK_out_intact` align strongly (`trace_cos = 0.793`, `z = +225.8σ..+299.5σ`), whereas `R_PK_out_attn` vs `R_TT_out_locked` are nearly orthogonal (`trace_cos = 0.042` at `k=64`, `z = +11.6σ`; vs `R_PK_out_intact` `trace_cos = 0.029`, `z = +6.0σ`), and both `R_PK` arms crashed (`61–100%`, `3.14–5.32 m`).
2. **Retracted Prior Numbers (NEVER Cite in Any Draft or Spec):**
   - `Exp 17C.1 v2` `100.1% / 98.9% / 98.1% / 96.4%` (`RESULTS.md:1137-1138`) came from circular layer-0 `R_test_tone_entry` (true post-layer midpoint was `24.6%–30.7%`, `outcome: VOID`).
   - `Exp 17L` `"Zero-Shear O(r) × D_+ Lie Group"` is mathematically Regularized Whitened Procrustes / CCA (not a Lie subgroup of `GL(r)`).
   - `Exp 17Q` falsified the `κ=100` Softmax-vs-SSM preconditioning half (only the forgetting/flush axis held under matched training).
   - `Exp 15B` `0.38 µs` hot-swap literally timed a Python dict lookup.
3. **ProGen2 Interleaved-RoPE Fix Completed (`progen2_phi_fixed.json`):** Fixing GPT-J interleaved partial RoPE + `ln_1.bias` + LayerNorm centering (`4.02e-5` fp64 parity) lifted `Φ_Platonic` Unseen Open-17 AUROC `0.5857 -> 0.8429 (p = 0.009)` and All-104 AUROC to `0.9314` (`ρ_C2 = -0.817`), while keeping `Φ_K-comp` strictly scoped as a within-family developmental detector.
4. **Code Fixes on `main` (`63980987c`, `80e8c2462`, plus `GPTNeoXLayer` buffer fix):**
   - `lib/clean_adapter.py`: fixed `o_proj.bias != None` (`Pythia-410M`) and `ProGenAttnOnlyLayer.out_proj`.
   - `lib/backbones.py`: fixed `torch._dynamo` meta-device import crash AND stripped legacy `GPTNeoX` causal-mask/inv_freq non-parameter buffers while keeping `strict=True` for all weights.
   - `experiments/exp18b_clean_replications.py` + `exp17r_forgetting_gauge.py`: upgraded Suite 1 with `progen2_medium_rs`, 4× `null_rf`, `BLOOM alibi_clip K=1,2`, and per-cell lag-controlled partial correlations + bootstrap CIs.
