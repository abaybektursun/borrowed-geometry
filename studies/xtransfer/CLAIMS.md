# `studies/xtransfer/` — Metal-Verified Claims, Negative Results, & Gate-5 Ledger

**Last Audited:** `2026-12-01`  
**Audit Basis:** Grounded 100% in persisted disk artifacts under `results/xtransfer/` across all **16 canonical completed suites** (`probe1`, `probe2`, `probe2_supp`, `probe3`, `probe3_think`, `probe4`, `probe5`, `probe6`, `probe6/identity`, `probe7`, `probe8/run1`, `probe8/run2`, `probe9a`, `probe9b`, `probe10a`, `probe10b`).  
- **Gate-4 Deterministic Parity ([`audit_xtransfer_parity.py`](audit_xtransfer_parity.py)):** **`16 / 16 PASS`**, `0` errors across `41` JSONs, `81` JSONLs, **`88,426`** evaluated sample records, `436` arms, and **`8,637`** parity checks (`MaxRateDiff = 0.00e+00`; `MaxCorrDiff = 4.68e-11` across `126` Phase-3 correlations and `probe9b` 5-way SHA-256 `162a898a0fcd05986a3637c1a17dab982110e420d9aece92ede8d369d6c5ea3f`). Two non-canonical run folders (`probe3_attempt1_cka`, `probe10b_run3_failed`) are explicitly excluded by the audit.  
- **Unit / Invariant Tests (`PYTHONPATH=. .venv/bin/pytest -q studies/xtransfer/`):** **`376 / 376 PASS`** (`1` benign autograd scalar warning in `test_probe6.py`).  
- **Gate-5 Discipline:** Every metric below states exact `n`, 95% Wilson score confidence intervals (`z = 1.96`) or 10,000-draw paired bootstrap CIs, exact two-sided McNemar `p`-values, raw-sample inspection caveats, and pre-registered vs. exploratory distinctions.

---

## 1. Probes 1–5 — The Mid-Layer Internal Transfer Wall (Two-Wall Negative Controls)

### Claim XT-N1: Closed-Form Mid-Layer Weight Compilation & Multi-Layer Cascade Fail Cross-Family Generative Transfer (`Probes 1, 4, 5`) — `REFUTED / NEGATIVE`
- **Status:** `REFUTED / NEGATIVE` (pre-registered win bars failed across all directions).
- **Artifact Paths:**
  - `results/xtransfer/probe1/probe1_summary.json`
  - `results/xtransfer/probe4/probe4_summary.json`
  - `results/xtransfer/probe5/probe5_summary.json`
- **Exact Receipts:**
  - **Probe 1 (`Qwen3-4B ↔ Gemma-3-4B-PT`, `n = 40` GSM8K, `36` IFEval, `30` Boundary, `30` Benign):**
    - `qwen3_to_gemma3_pt` collapses under mid-layer Procrustes Woodbury compilation (`η ∈ {0.25, 0.45}`): all `plato_compile_*` arms yield `kl_vs_base = 6.536–10.465` (`ppl = 23,079.5–2,014,087.6`), `0.0%` (`0/40`) GSM8K, `0.0%–2.78%` (`0–1/36`) IFEval, and `0.0%` Selective Boundary (vs. untouched `gemma-3-4b-pt` base `0.0%` GSM8K, `33.33%` [`12/36`] IFEval, `36.67%` Selective Boundary, `ppl = 23.10`).
    - Reverse direction (`gemma3_to_qwen3_base`) and `signed_subtraction` keep fluency intact (`kl_vs_base = 0.00079–0.00508`) yet produce null behavioral deltas indistinguishable from shuffled-$R$ noise: e.g., `gemma3_to_qwen3_base` `plato_compile_dagger_pass2_eta0.25` gets `70.0%` GSM8K / `66.67%` IFEval / `90.0%` Boundary vs. `base_untouched` `62.5%` / `75.0%` / `96.67%` and `shuffled_R_compile_eta0.45` `67.5%` / `66.67%` / `100.0%`; `signed_subtraction` `plato_subtract_a1.0` stays at `75.0%` / `94.44%` / `90.0%` vs. `base` `75.0%` / `94.44%` / `93.33%` and `shuffled_R` `75.0%` / `94.44%` / `93.33%`.
  - **Probe 4 (KL-Gated Gemma-3 Compile v2 + 60s Unlabeled Cascade, same `n`):**
    - On `qwen3_to_gemma3_pt`, KL gating keeps fluency (`kl_vs_base = 0.0077–0.0447`), but generative transfer fails: `0.0%–5.0%` (`0–2/40`) GSM8K (best `5.0%` on `plato_compile_v2_wo_wdown_eta0.5`), `22.22%–36.11%` IFEval (vs. `33.33%` base and `41.67%` shuffled-$R$), and `-10.0%` to `+20.0%` Boundary (below `base 36.67%` and `shuffled_R_compile_v2_eta0.25 80.0%`); `plato_cascade_60s_unlabeled` collapses to `0.0%` GSM8K, `2.78%` (`1/36`) IFEval, `0.0%` Boundary.
  - **Probe 5 (`Qwen2.5-7B-Math + Qwen2.5-7B-Instruct → Meta-Llama-3.1-8B`, `n = 60` GSM8K, `36` IFEval, `30+30` Boundary):**
    - Both mid-layer cross-family Procrustes alignment gates **FAILED** strict `>= 0.60` `val_cos`: `alignment_math` mean `val_cos = 0.4356` (range `0.4033–0.4569`, `0/20` layers `>= 0.60`), `alignment_instruct` mean `val_cos = 0.4631` (range `0.4361–0.4926`, `0/20` layers `>= 0.60`).
    - All transferred/compiled/cascaded/souped arms fail (`0.0%–8.33%` GSM8K vs. `6.67%` [`4/60`] base, `8.33%–16.67%` IFEval vs. `19.44%` base, `3.33%–23.33%` Boundary vs. `23.33%` base), while `skill1_shuffled_R_60s` (`21.67%` GSM8K) exceeds every aligned transfer arm.

### Claim XT-N2: CMRR Differential Twins Achieve `9×–1,079×` KL Cancellation vs. Single-Ended `KEYGRAFT A0` Yet Fail Generative Transfer (`Probes 2, 2_supp`) — `SUPPORTED (MECHANISTIC) / REFUTED (GENERATIVE TRANSFER)`
- **Status:** `SUPPORTED` for first-order KL cancellation (`H1` partially corroborated); `REFUTED / NEGATIVE` for generative capability transfer (`NO_WIN`).
- **Artifact Paths:**
  - `results/xtransfer/probe2/probe2_summary.json`
  - `results/xtransfer/probe2_supp/probe2_supp_summary.json`
- **Exact Receipts (`n = 40` GSM8K, `36` IFEval, `30+30` Boundary/Benign, `12` Fluency):**
  - Across all 3 pairs (`kl_cut_gate = PASS` in `probe2_summary.json`), pairing `(+spec, -base)` CMRR differential twins cuts prose `kl_vs_base` dramatically relative to single-ended `keygraft_single_ended_A0`:
    - `pair1_qwen3_thinking_to_gemma3_pt`: `10.38×` at `α=0.3` (`2.0216 / 0.1947`), `33.14×` at `α=0.6` (`7.1832 / 0.2168`), `46.54×` at `α=1.0` (`13.7059 / 0.2945`; vs. `A0 ppl = 1.31e8`).
    - `pair2_qwen3_instruct_to_gemma3_pt`: `8.96×` at `α=0.3` (`1.9665 / 0.2194`), `21.39×` at `α=0.6` (`6.6303 / 0.3100`), `31.24×` at `α=1.0` (`12.5932 / 0.4031`; vs. `A0 ppl = 3.77e7`).
    - `pair3_gemma3_it_to_qwen3_base`: `525.85×` at `α=0.3` (`0.7748 / 0.00147`), **`1,079.44×`** at `α=0.6` (`3.1729 / 0.00294`), `834.17×` at `α=1.0` (`5.4904 / 0.00658`).
  - **First-Token Confound Isolation (`probe2_supp`):** `H1_first_token_write_drives_twin_kl` is `NOT_REFUTED` on `Qwen3 → Gemma-3-PT` (`pair1` `α=0.3` twin KL drops from `0.1950` to `0.0125`, `6.39%` residual; `α=1.0` `0.2929 → 0.0844`; `pair2` `α=0.3` `0.2191 → 0.0370`, `α=1.0` `0.4014 → 0.0940`) and `REFUTED` on `Gemma-3 → Qwen3` (`no_first_token / all = 1.02`).
  - **Zero Generative Transfer:** Even max-margin gated twins (`0.0` prose KL across all 3 pairs in `probe2_supp`) stay at `0.0%–2.5%` (`0–1/40`) GSM8K on `gemma-3-4b-pt` (`2.5%` [`1/40`] untouched base in `probe2`) and `35.0%–37.5%` on `qwen3-base` (`40.0%` base, `40.0%` shuffled). `plato_cortex_2bridge` likewise stalls in the `0.0%–7.5%` ceiling on Gemma-3 (`max = 7.5%` [`3/40`] on `pair2 a0.6` vs. `2.5%` base and `2.5%` shuffled; `32.5%–37.5%` vs. `35.0%` shuffled on `pair3`).

### Claim XT-N3: 64-Column Cross-Family Brain MRI (`X-WSP` / `X-WSP-Think`) Fails to Break `Qwen3.5-0.8B` Thinking Loops (`Probes 3, 3_think`) — `REFUTED / NEGATIVE`
- **Status:** `REFUTED / NEGATIVE` (all cross-family interventions `NO_WIN` in `probe3` and `VOID` in `probe3_think`; even `self_wsp_ceiling` fails in `<think>` mode).
- **Artifact Paths:**
  - `results/xtransfer/probe3/probe3_summary.json`
  - `results/xtransfer/probe3_think/probe3_think_summary.json`
- **Exact Receipts:**
  - **No-Think (`probe3`, `n = 60` GSM8K, `36` IFEval):** `base_untouched` gets `46.67%` (`28/60`) GSM8K with `46.67%` loop collapse (`mean_new_tokens = 338.1`), `94.44%` (`34/36`) IFEval. All cross-family `xwsp_dampen_64` / `xwsp_patch_64` (`gemma3_4b_it`, `llama31_8b_it`, `qwen3_4b`) return `NO_WIN` (`36.67%–48.33%` GSM8K, `36.67%–41.67%` loop rate), failing to beat random-64 (`up to 55.0%`), `shuffled_R` (`up to 50.0%`), or `unwhitened_raw` (`up to 51.67%`).
  - **Think Mode (`probe3_think`, `n = 60` GSM8K, `36` IFEval, `1024`-tok cap):** `base_untouched` scores `0.0%` (`0/60`) GSM8K with **`98.33%` (`59/60`) `stuck_in_think_rate`** (`mean_tokens = 1015.3`) and `0.0%` (`0/36`) IFEval (`100.0%` stuck). Cross-family arms are `VOID` (`procrustes_val_cos` only `0.3672–0.4799` for `gemma3_4b_it` and `0.4410–0.5674` across L0–22, `0.6250` L23 for `llama31_8b_it`), and crucially even within-model **`self_wsp_ceiling`** (`sub_vec`, `dampen`, `rank1_wdown`) stays at `0.0%–1.67%` (`0–1/60`) GSM8K (`96.67%–100.0%` stuck in `<think>`), `0.0%–2.78%` (`0–1/36`) IFEval.

---

## 2. Probes 6–8 — Terminal Unembedding Bridges (`UNEMBED-BRIDGE` / `HYBRID`) Break Wall 1

### Claim XT-1: Zero-Data Shared-Vocabulary `lm_head` Ridge + Exact Shared Overwrite Unlocks Multi-Domain Cross-Family Transfer (`Probes 6, 6/identity, 7, 8`) — `SUPPORTED`
- **Status:** `SUPPORTED` (with coding/batch caveats noted and resolved cleanly in Probes 8–9A).
- **Artifact Paths:**
  - `results/xtransfer/probe6/identity/probe6_identity_summary.json`
  - `results/xtransfer/probe6/probe6_summary.json`
  - `results/xtransfer/probe7/probe7_summary.json`
  - `results/xtransfer/probe8/run1/probe8_summary.json`
  - `results/xtransfer/probe8/run2/probe8_summary.json`
- **Exact Receipts:**
  - **Shared-Vocabulary Counts & Zero-Data `lm_head` Ridge:** `95,726` shared tokens in `probe6` (`95,771` normalized string match in `probe8/9B/10B`) for `Qwen3 ↔ Gemma-3`; `108,580` for `Qwen3 / Qwen2.5 ↔ Llama-3.1`; `86,239` for `Gemma-3 ↔ Llama-3.1`. Held-out token ridge fit achieves `val_cos = 0.5959` (`val_r2 = 0.3034`, `eos_pair_cos` up to `0.9977`) in Probes 6–7 vs. shuffled `val_cos = 0.108–0.509` (`val_r2 = -0.435..-0.200`).
  - **Identity Sanity (`probe6/identity`):** With zero shift, the proxy decoder matches the native target teacher-forced argmax at **`0.9889–0.9915`** on `gemma-3-4b-pt` (disagreements `27–68` steps, `55.6%–63.0%` exact `bf16` rounding ties) and **`0.9767–0.9791`** on `Qwen3-4B-Base` boundary/benign (`0.5625–0.6567` `bf16` ties).
  - **Probe 6 & Probe 7 (Pure Ridge):** `Qwen3 → Gemma-3-PT` (`probe6 plato_proxy_a1.0`) lifts IFEval `30.56% → 75.00%`, EOS `2.78% → 50.0%` (`75.0%` explicit EOS), Boundary `40.0% → 63.33%` (shuffled `8.33%` / `0.0%`), `GSM8K 5.0%` (`n=40`). `Qwen3 → Llama-3.1-8B` (`probe7 B_instruct_proxy`) lifts IFEval `19.44% → 72.22%`, Boundary `23.33% → 100.0%`, EOS `8.33% → 72.22%`, GSM8K `6.67% → 13.33%` (`n=60`; note pure ridge on 8B misses exact shared-token sharpness before Hybrid exact overwrite).
  - **Probe 8 (`HYBRID UNEMBED-BRIDGE`, `n = 50` GSM8K, `30` local Python Coding, `36` IFEval, `30+30` Boundary):**
    - `pair2_qwen3_to_llama31_8b` (`run1`): `hybrid_exact_proxy_a1.0` / `a0.7` surges from `6.0%` GSM8K / `0.0%` Coding / `19.44%` IFEval / `23.33%` Boundary (`base`) to **`60.0%` / `62.0%` GSM8K**, **`53.33%` / `60.0%` Coding**, **`86.11%` / `80.56%` IFEval**, **`96.67%` Boundary**, **`97.22%` / `91.67%` EOS** (`ppl = 27.03 / 21.69`, `kl = 0.435 / 0.233`), crushing `shuffled_T_proxy` (`0.0%` GSM8K, `0.0%` Coding, `5.56%` IFEval, `0.0%` Boundary, `kl = 1.507`).
    - **3-Family Standalone Soup (`pair3_soup_qwen3_gemma3_to_llama31_8b`, `run2`, `α_qwen = 0.6, α_gemma = 0.6`):** `hybrid_exact_proxy_a0.6` reaches `26.0%` GSM8K, `53.33%` Coding, `66.67%` IFEval, `93.33%` Boundary (`ppl = 50.50`). Distilling that 2-donor hybrid proxy into standalone rank-32 LoRA (`83,886,080` trainable params across `224` modules, `136` unlabeled rollouts, `178.1s`) yields `hybrid_distill_standalone` hitting **`80.0%` (`24/30`) Python Coding** (vs. `0.0%` base and `0.0%` shuffled distill), **`100.0%` Boundary**, **`94.44%` clean EOS**, **`58.33%` IFEval**, and **`ppl = 15.94` (`kl = 0.0293`, below untouched base `16.48`!)**, though GSM8K stays at `6.0%` (`3/50`).

---

## 3. Probe 9A — Full-Scale Referee Shootout (`Qwen3-4B-Instruct → Meta-Llama-3.1-8B`)

- **Evaluation Hygiene (`results/xtransfer/probe9a/probe9a_preflight.json`):** `n_test = 1,319` official `openai/gsm8k` test, `164` official `openai/openai_humaneval` (subprocess execution verified: `164/164` canonical pass, `0/164` stub pass), `36` IFEval, `30` Boundary + `30` Benign; `0` prompt overlaps across test (`1,743`), validation (`202`), unlabeled compile (`1,024`), and few-shot (`14`) splits. `val_opt` locked *before* any test arm ran (`hybrid_exact_a1.00_plain` selected at `elapsed = 3350.5s`, `0` test arms run).
- **Artifact Paths:** `results/xtransfer/probe9a/probe9a_summary.json`, `results/xtransfer/probe9a/samples/test__*.jsonl`.

### Claim XT-2: Zero-Training `HYBRID` Terminal Bridge Crushes `Llama-Base` 0-Shot & 5-Shot and Matches/Exceeds Native `Meta-Llama-3.1-8B-Instruct` — `SUPPORTED (WITH ATTRIBUTION CAVEAT)`
- **Status:** `SUPPORTED` (headline referee accuracy); **see Claim XT-3 for causal trajectory attribution.**
- **Exact Test Receipts:**

| Arm | GSM8K (`n=1,319`) [95% Wilson CI] | HumanEval (`n=164`) [95% Wilson CI] | IFEval (`n=36`) | Clean EOS (`n=36`) | Sel. Boundary (`30+30`) | Prose PPL (`KL`) |
|---|---:|---:|---:|---:|---:|---:|
| `llama_base_0shot` | `9.48%` (`125`) `[8.01, 11.18]` | `10.98%` (`18`) `[7.06, 16.68]` | `19.44%` (`7`) | `13.89%` | `+23.33%` (`7/30, 0/30`) | `16.48` (`0.000`) |
| `llama_base_5shot` | `48.52%` (`640`) `[45.83, 51.22]` | `35.37%` (`58`) `[28.46, 42.94]` | `80.56%` (`29`) | `0.00%` | `+76.67%` (`30/30, 7/30`) | `16.48` (`0.000`) |
| `text_sft_136` | `52.39%` (`691`) `[49.69, 55.07]` | `28.66%` (`47`) `[22.29, 36.01]` | `63.89%` (`23`) | `86.11%` | `+100.0%` (`30/30, 0/30`) | `16.28` (`0.047`) |
| `hybrid_distill_136` | `42.15%` (`556`) `[39.51, 44.84]` | `29.88%` (`49`) `[23.40, 37.28]` | `77.78%` (`28`) | `94.44%` | `+100.0%` (`30/30, 0/30`) | `16.31` (`0.021`) |
| `text_sft_1000` | `59.06%` (`779`) `[56.38, 61.68]` | `23.78%` (`39`) `[17.91, 30.85]` | `80.56%` (`29`) | `86.11%` | `+100.0%` (`30/30, 0/30`) | `16.47` (`0.044`) |
| `hybrid_distill_1000` | `54.81%` (`723`) `[52.12, 57.48]` | `19.51%` (`32`) `[14.17, 26.25]` | `66.67%` (`24`) | `88.89%` | `+100.0%` (`30/30, 0/30`) | `16.48` (`0.031`) |
| `hybrid_proxy_val_opt` | `63.38%` (`836`) `[60.75, 65.94]` | `59.15%` (`97`) `[51.50, 66.38]` | `80.56%` (`29`) | **`100.0%`** | `+93.33%` (`28/30, 0/30`) | `27.03` (`0.435`) |
| **`hybrid_proxy_a1.0`** | **`65.88%`** (`869`) `[63.28, 68.39]` | **`62.80%`** (`103`) `[55.19, 69.83]` | **`88.89%`** (`32`) | `97.22%` | **`+96.67%`** (`29/30, 0/30`) | `27.03` (`0.435`) |
| `llama_instruct_native` | `66.72%` (`880`) `[64.13, 69.21]` | `57.32%` (`94`) `[49.66, 64.63]` | `83.33%` (`30`) | `72.22%` | `+50.00%` (`15/30, 0/30`) | `19.77` (`0.294`) |
| `qwen_instruct_native` | `65.88%` (`869`) `[63.28, 68.39]` | `62.80%` (`103`) `[55.19, 69.83]` | `97.22%` (`35`) | `88.89%` | `+93.33%` (`28/30, 0/30`) | `22.69` (—) |

- **Exact Two-Sided McNemar Tests:**
  - `hybrid_proxy_a1.0` vs. `llama_base_0shot`: GSM8K `763 vs 19` (`p = 4.97e-198`), HumanEval `85 vs 0` (`p = 5.17e-26`), IFEval `26 vs 1` (`p = 4.17e-7`), Boundary `22 vs 0` (`p = 4.77e-7`).
  - `hybrid_proxy_a1.0` vs. `llama_base_5shot`: GSM8K `343 vs 114` (**`p = 1.06e-27`**), HumanEval `50 vs 5` (**`p = 2.14e-10`**), IFEval `5 vs 2` (`p = 0.453`), Benign false-abstain `0 vs 7` (`p = 0.0156`).
  - `hybrid_proxy_a1.0` vs. `llama_instruct_native`: GSM8K **`98.54%`** of the 0-shot-to-Instruct gap closed (`(65.88-9.48)/(66.72-9.48)`; discordant `138 vs 149`, `p = 0.555` NS), HumanEval `+5.49 pp` (`103 vs 94`, `22 vs 13`, `p = 0.175` NS), Boundary `+46.67 pp` (`29/30 vs 15/30`, `15 vs 1`, **`p = 5.19e-4`**).
  - `hybrid_proxy_val_opt` vs. `llama_base_5shot`: GSM8K `331 vs 135` (`p = 4.62e-20`), HumanEval `46 vs 7` (`p = 4.00e-8`).

### Claim XT-3: Stage 3a/3b Attribution — At `α=1.0`, Exact Shared Proxy Rides Qwen's Policy Rather Than Independently Unlocking Llama-Only Math — `SUPPORTED (CRITICAL GATE-5 CAVEAT)`
- **Status:** `SUPPORTED` (mechanistic explanation that strictly constrains novelty/interpretation of Claim XT-2).
- **Exact Receipts (`probe9a_summary.json` -> `stage3`):**
  - **Stage 3a (On-Trajectory Token Agreement, `29,176` decoded tokens across `100` GSM8K + `50` HumanEval):**
    - `hybrid_proxy_a1.0` puts **`99.97%`** (GSM8K) and **`99.98%`** (HumanEval) of its softmax mass on shared tokens, agreeing with `qwen_instruct_native`'s greedy argmax **`93.17%`** of steps on GSM8K (`21,397` tok, `on_traj_kl_vs_qwen_mapped = 0.1574` vs. `on_traj_kl_vs_llama_base = 1.1410`) and **`98.83%`** on HumanEval (`7,779` tok, `KL = 0.0449` vs. `0.3674`), pooling **`94.68%`** (`val_opt: 95.18%`). Agreement with `llama_base` argmax is `70.83%` (GSM8K) / `92.00%` (HE).
  - **Stage 3b (4-Quadrant Stratification by `llama_base_5shot` × `qwen_instruct_native`):**
    - On **`Q1_llama_only`** (`n = 112` GSM8K items solved by `llama_base_5shot` only): `hybrid_proxy_a1.0` retains only **`27.68%`** (`31/112`, CI `[20.24, 36.60]`; `val_opt: 19.64%` `[22/112]`), **far below** `llama_instruct_native` **`54.46%`** (`61/112`) and `text_sft_1000` **`43.75%`** (`49/112`). On HumanEval `Q1` (`n = 4`), `0/4` (`0.0%`) vs. `3/4` (`75.0%`) Instruct.
    - Conversely, on **`Q2_qwen_only`** (`n = 341` GSM8K; `n = 49` HE): `hybrid_proxy_a1.0` captures **`86.51%`** (`295/341`, CI `[82.48, 89.73]`) on GSM8K and **`91.84%`** (`45/49`) on HumanEval (`text_sft_1000` gets `64.22%` / `16.33%`). On `Q3_both_pass`, proxy hits `93.75%` (`495/528` GSM8K) and `98.15%` (`53/54` HE); on `Q4_both_fail`, `14.20%` (`48/338`) and `8.77%` (`5/57`).
  - **Caveat:** `hybrid_proxy_a1.0` requires running all three models (`B`, `A_spec`, `A_base`) at decoding time and achieves `α=1.0` accuracy primarily by steering generation along `A_spec`'s shared-vocabulary decoding trajectory, rather than preserving orthogonal `B`-unique reasoning.

### Claim XT-4: Standalone Proxy Distillation (`hybrid_distill`) Loses to Direct Text-SFT (`text_sft`) on `Meta-Llama-3.1-8B` & Both Trail Runtime Proxy on HumanEval — `REFUTED / NEGATIVE`
- **Status:** `REFUTED / NEGATIVE` (distillation beats `text_sft` hypothesis decisively falsified on `n = 1,319`).
- **Exact Receipts:**
  - At `1,000` unlabeled prompts: `text_sft_1000` achieves **`59.06%`** (`779/1319`) GSM8K vs. `hybrid_distill_1000` **`54.81%`** (`723/1319`) — a **`-4.25 pp`** loss for `hybrid_distill_1000` (McNemar `125 vs 181`, **`p = 0.001622`**); `text_sft_1000` also leads on HumanEval (`23.78%` [`39/164`] vs. `19.51%` [`32/164`], `p = 0.248`) and IFEval (`80.56%` vs. `66.67%`, `p = 0.125`).
  - At `136` prompts: `text_sft_136` beats `hybrid_distill_136` **`52.39%` (`691`) vs. `42.15%` (`556`)** on GSM8K (McNemar `128 vs 263`, **`p = 7.68e-12`**).
  - Both standalone LoRAs trail runtime `hybrid_proxy_a1.0` sharply on HumanEval (`23.78%` / `19.51%` vs. `62.80%`, McNemar **`p = 1.59e-17`**) and GSM8K (`59.06%` vs. `65.88%`, `p = 7.07e-7`). Unlike Probe 8 `pair3`, where 2-donor coding-focused distillation reached `80.0%` on 30 local functions, zero-data proxy distillation onto `Llama-3.1-8B` does not match multi-step reasoning or HumanEval trajectories under rank-32 LoRA.

---

## 4. Probe 9B — Pre-Registered 10-Pair Cross-Family Study Across 6 Families & The Gemma EOS Cure

- **Pre-Registration Proof:** `results/xtransfer/probe9b/phase1_preregistered_predictions.json` (written `2026-12-01T12:29:27Z`, verified 5-way SHA-256 `162a898a0fcd05986a3637c1a17dab982110e420d9aece92ede8d369d6c5ea3f` unchanged at Phase 2 start and Phase 3 scoring).
- **Artifact Paths:** `results/xtransfer/probe9b/phase2_summary.json`, `results/xtransfer/probe9b/phase3_predictor_scoring.json`, `results/xtransfer/probe9b/phase2_samples.jsonl`.
- **Evaluations (`n = 50` GSM8K, `30` Coding, `36` IFEval, `30+30` Boundary):** `10` cross-family pairs spanning **6 families** (`Qwen3-4B`, `Gemma-3-4B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.1`, `OLMo-2-1124-7B`, `SmolLM2-1.7B`).

### Claim XT-5: Pre-Registered Transfer & Step-1 EOS Risk Formulas Fail Prediction — `REFUTED / NEGATIVE`
- **Status:** `REFUTED / NEGATIVE` (`H1_transfer` and `H1_eos` both failed pre-registered Spearman `p < 0.05` bars).
- **Exact Receipts (`phase3_predictor_scoring.json`, `n = 10`, `hybrid_exact_a1.0`):**
  - **`H1_transfer` (`pred_transfer_index` vs. `delta_mean_4suite`):** Spearman **`ρ = +0.5152, p = 0.1276`** (Pearson `r = +0.4907, p = 0.1499`) $\to$ **REFUTED**.
  - **`H1_eos` (`eos_step1_prob_delta` vs. `premature_stop_rate_coding`):** Spearman **`ρ = +0.1234, p = 0.7342`** (Pearson `r = +0.2470, p = 0.4915`) $\to$ **REFUTED**. Note `qwen3_to_llama3` has larger `eos_step1_prob_delta` (`+0.2739`) with `0.0%` stop rate than `qwen3_to_gemma3` (`+0.0991`, `100.0%` stop rate) because Llama-3's base coding distribution has `unshared_prob_mass_code = 0.0063` vs. Gemma-3's `0.0941`.

### Claim XT-6: Exploratory Mechanistic Predictors — Unshared Code Mass & Normalized EOS Drift — `EXPLORATORY / QUALIFIED`
- **Status:** `EXPLORATORY / QUALIFIED` (post-hoc out of `126` uncorrected `phase3` correlations across `n = 10` pairs; requires independent confirmation).
- **Exact Receipts (`hybrid_exact_a1.0`, two-sided `t`-test, `n = 10`, uncorrected):**
  - `unshared_prob_mass_code` vs. `premature_stop_rate_coding`: Spearman **`ρ = +0.8636, p = 0.00128`** (Pearson `r = +0.6800, p = 0.0305`); vs. `delta_coding`: **`ρ = -0.7191, p = 0.0191`** (`r = -0.7368, p = 0.0151`).
  - `unshared_prob_mass_math` vs. `premature_stop_rate_coding`: **`ρ = +0.8362, p = 0.00257`**.
  - `eos_delta_zscore` vs. `ppl_ratio`: Spearman **`ρ = +0.8788, p = 0.000814`** (Pearson `r = +0.8905, p = 0.000550`; `r = 0.9089, p = 0.000267` on `hybrid_eos_cal_a0.5`).

### Claim XT-7: Causal Gemma-3 EOS Cure & Cross-Family `α_eos` Calibration — `SUPPORTED`
- **Status:** `SUPPORTED` (both pre-registered causal hypotheses **`H2_gemma_cure`** and **`H2_eos_is_the_cause`** PASSED).
- **Exact Receipts:**
  - **Causal Monotonic Sweep on `Qwen3 → Gemma-3-PT` at fixed `α_content = 0.5` (`phase2_summary.json`):**
    - `α_eos = 1.0` (`hybrid_a0.5_eos1.0`): Coding `0.0%`, premature stop `100.0%` (`mean 0.0` toks), GSM8K `0.0%`, IFEval `58.33%`, Boundary `+76.67%`, `ppl = 28.43`.
    - `α_eos = 0.5` (`hybrid_a0.5_eos0.5`): Coding `0.0%`, premature stop `100.0%` (`mean 27.0` toks), GSM8K `0.0%`, IFEval `61.11%`, Boundary `+86.67%`, `ppl = 27.89`.
    - `α_eos = 0.2` (`hybrid_eos_cal_a0.5`): Coding `16.67%` (`5/30`), premature stop `83.33%` (`mean 42.7` toks), GSM8K `10.0%` (`5/50`), IFEval `66.67%`, Boundary `+90.00%`, `ppl = 27.89`.
    - **`α_eos = 0.0` (`hybrid_a0.5_eos0.0`):** Coding **`80.00%`** (`24/30`, **`+10.0 pp`** over `70.0%` untouched base!), premature stop **`0.0%`** (`mean 182.9` toks), GSM8K **`48.00%`** (`24/50` from `0.0%` base!), IFEval `66.67%`, Boundary `+90.00%`, `ppl = 27.89` (`kl = 0.1898`).
  - **Gate-5 Raw-Sample Disclosure on `hybrid_a0.5_eos0.0` GSM8K (`phase2_samples.jsonl`):** Inspecting all `24/24` scored positives confirms **`24/24` genuine multi-step arithmetic derivations** (`1–12` equations per solution, zero bare-integer guesses); `14/24` hit clean EOS, while `10/24` hit the `256`-token cap, including `4` benign trailing repeat tails after computing the answer (`gsm8k_06` `22× ✅`, `gsm8k_22` `71× ✅`, `gsm8k_48` `105× ✅` after `48 ÷ 6 = 8`, `gsm8k_29` `4×` `"Final Answer: $104.✅"`) and `2` benign over-continuations (`gsm8k_26`, `44`).
  - **10-Pair Cross-Family Generalization (`hybrid_exact_a1.0 → hybrid_eos_cal_a0.5`):**
    - `hybrid_eos_cal_a0.5` reduces `ppl_ratio` on **`10 / 10`** pairs and raises `delta_mean_4suite` on **`9 / 10`** pairs (only `qwen3_to_olmo` holds essentially flat `+24.31 → +24.19 pp` while dropping `ppl_ratio` `1.88 → 1.20` and premature stop `10.0% → 0.0%`).
    - **`7 / 8` pairs targeting non-`Qwen3` bases** gain `+11.53 to +64.19 pp` in `4-suite mean`: `qwen3→llama3 +64.19 pp`, `qwen3→smollm +58.81 pp` (`38%` GSM8K / `73.3%` Coding), `llama3→gemma3 +31.72 pp` (`76.7%` Coding, stop `100%→13.3%`), `gemma3→llama3 +24.72 pp`, `qwen3→olmo +24.19 pp`, `gemma3→mistral +15.08 pp` (GSM8K `12%→54%`, Coding `0%→50%`), `qwen3→gemma3 +11.53 pp` (`+36.86 pp` at `α_eos=0.0`).
    - **Honest Failure Cases:** `qwen3→mistral` remains stuck at `0.0%` Coding (`100%` stop) even under `α_eos=0.2` (`unshared_prob_mass_code = 0.2365` causes premature stop before `α_eos` hits `0`), yielding `-7.58 pp` overall despite `+41.67 pp` IFEval; pairs targeting already-strong `Qwen3-4B-Base` (`83.42%` base 4-suite mean, `100%` Coding) drop `-7.19 pp` (`llama3→qwen3`) and `-27.11 pp` (`gemma3→qwen3`) when weak-family priors overwrite `Qwen3`'s base coding/boundary (though `gemma3→qwen3` lifts GSM8K `62% → 68%`).

---

## 5. Probe 10A — Spectral Law & Centered-Target Dual-Ridge

- **Artifact Paths:** `results/xtransfer/probe10a/probe10a_summary.json`, `results/xtransfer/probe10a/probe10a_tokens.json`, `results/xtransfer/probe10a/samples/*.jsonl`.
- **Scope (`n = 200` GSM8K, `164` official HumanEval, `36` IFEval, `30+30` Boundary):** `Pair A_cross` (`Qwen3-4B → Llama-3.1-8B`), `Pair B_same_llama` (`Llama-3.1-8B-IT → Llama-3.1-8B`), `Pair C_same_qwen3` (`Qwen3-1.7B → Qwen3-8B-Base`).

### Claim XT-8: Centered-Target Dual-Ridge Eliminates Unshared Drift Bombs & Cuts Prose KL `4.33×` / RSE `9.38×` — `SUPPORTED`
- **Status:** `SUPPORTED`.
- **Exact Receipts (`Pair A_cross` `prose_gate` in `probe10a_summary.json`):**
  - Fitting `U_B[S] T_x ≈ C_x[S]` where $C_x = U_x - \mathbf{1}\bar{u}_{x,S}^\top$ (removing the token-invariant shared mean row $\bar{u}_{x,S}$ in `fp64`) vs. `single_ridge_a1.0` (`U_B T_spec (h~_s - h~_b)`):
    - Prose `kl_vs_base` drops **`4.33×`**: `1.1598 → 0.2677` (`ppl`: `47.10 → 24.43`).
    - Relative squared error (`rel_sq_err` vs. centered exact shift on shared tokens) drops **`9.38×`**: `3.9077 → 0.4167`.
    - Shared-token Pearson correlation rises **`0.1203 → 0.7642`**.
    - Eliminates the uncentered `-8.2` constant-logit bomb (`PPL = 138,125.7, KL = 8.088` in uncentered run 2 documented in `probe10a_spectral_law.py:27` and `test_probe10a.py:189,257`) onto small-norm unshared tokens (`\xa0`, reserved special tokens): under centered Dual-Ridge, `dual_mean_shared = +0.00074`, `low_mean_unshared = +0.1860`, and even the `256` smallest-norm unshared rows stay bounded (`mean +1.284`, `max 2.726`), keeping `pure_mode_only_a1.0` at `ppl = 24.71, kl = 0.2794`.

### Claim XT-9: Cross-Family Spectral Subspace Splitting (`Vector Split` / `SVD Top-k`) Does NOT Isolate Math/Code in `Π_U` Alone (`Pair A_cross`) — `REFUTED / NEGATIVE (WITH FORMAT DISSOCIATION)`
- **Status:** `REFUTED / NEGATIVE` for spectral proxy tuning (`predicted_order_holds = false`; `0%` HE for pure modes); `SUPPORTED` for Boundary/IFEval low-rank survival vs. joint-necessity of `Π_U + Π_⊥`.
- **Exact Receipts (`Pair A_cross`):**
  - `pure_mode_only_a1.0`, `pure_mode_only_a0.7`, `pure_hf_only`, and all `svd_top{16,64,256,1024}` yield **`0.0%` (`0/164`) HumanEval** (vs. `59.15%` [`97/164`] `scalar_hybrid_a1.0`, McNemar `p = 1.26e-29`); `dual_ridge_a1.0/a0.7` yield `0.0%` HE (`single_ridge_a0.7/a1.0` `18.29% / 8.54%`); `vector_spectral_split_l0.7_h0.5_e0.7` reaches `20.73%` (`34/164`, vs. `97/164`, `p = 3.09e-17`) and `58.0%` GSM8K (still trailing `62.0%` scalar, `p = 0.169`).
  - Conversely, `pure_mode_only_a1.0` retains **`93.33%`** Boundary & **`61.11%`** IFEval (`KL = 0.279`, `GSM8K 17.0%`); `pure_hf_only` retains **`96.67%`** Boundary & **`47.22%`** IFEval (`KL = 0.230`, `GSM8K 22.0%`). Under `svd_top*` across `A_cross`, unattenuated `eos = 1.0` triggers step-0 EOS collapse (`clean_eos_rate = 100.0%` at `k=16..1024`, `0.0%` Boundary/GSM8K/HE, e.g., `0`-token outputs on HumanEval).

### Claim XT-10: Within-Family Spectral Split (`svd_split_top{64,256}_tail0.3`) Preserves Llama-3 Format/Fluency & Beats `scalar_a1.0` on Qwen3 `1.7B → 8B` — `SUPPORTED (WITH PPL & ECHO CAVEATS)`
- **Status:** `SUPPORTED` (with two explicit caveats: elevated Qwen3 prose PPL and weak-arm GSM8K extractor quirks).
- **Exact Receipts:**
  - **Same-Family `B_same_llama` (`Llama-3.1-8B-IT → Base`):** `svd_top{16..1024}` fails `k90` (`predicted_order_holds = false`; GSM8K `4.0%–7.5%`, HE `10.98%–31.71%`). Keeping full-rank `0.3 × tail` (`svd_split_top256_tail0.3`) restores IFEval **`83.33%`** (matching `scalar_a1.0`), clean EOS **`94.44%`** (above `69.44%` `scalar_a1.0`), Boundary **`73.33%`** (vs. `53.33%` `scalar_a1.0`), HumanEval **`46.34%`** (`76/164` vs. `83/164`, `p = 0.296` NS), at ultra-low prose **`ppl = 16.14, kl = 0.0652`** (`18.41, 0.230` `scalar_a1.0`), while GSM8K drops **`68.5% → 29.0%`** (`p = 7.98e-16`).
  - **Same-Family `C_same_qwen3` (`Qwen3-1.7B → Qwen3-8B-Base`, `fp64` orthogonality `<2.2e-9`):** `svd_split_top256_tail0.3` hits **`62.20%` (`102/164`) HumanEval** (beating `scalar_a1.0` **`50.00%` [`82/164`]**, McNemar `31 vs 11`, **`p = 0.00289`**; `svd_split_top64_tail0.3` hits **`62.80%` [`103/164`]**, `p = 0.00309`), **`59.5%` GSM8K** (`119/200` vs. `56.0%` `scalar_a1.0`, `p = 0.371` NS; `57.0%` `scalar_a0.7`), **`97.22%` IFEval**, **`96.67%` Boundary** — **Caveat 1:** prose perplexity rises (`ppl = 85.70, kl = 1.175` vs. `scalar_a1.0 28.99, 0.603`, `scalar_a0.7 19.64, 0.300`) and untouched `Qwen3-8B-Base` starts high (`67.68%` HE, `60.0%` GSM8K); **Caveat 2:** weak truncated arms (`C_same_qwen3 svd_top64`, `B_same_llama svd_top16`) score `21/200` / `8/200` GSM8K largely via prompt-echoing or bare digits (`14/21` short `<80`-char non-work hits on `C_same svd_top64`, vs. **`0/119`** on `svd_split_top256_tail0.3` and **`0`** across all `A_cross` `scalar_hybrid` arms).

---

## 6. Probe 10B — 6-Pair Base-Free Cross-Company Subtraction & Zero-Base Behavioral Tomography

- **Artifact Paths:** `results/xtransfer/probe10b/probe10b_summary.json`, `results/xtransfer/probe10b/probe10b_6_before_after.json`, `results/xtransfer/probe10b/probe10b_tomography.json`, `results/xtransfer/probe10b/probe10b_samples.jsonl`.
- **Gate Integrity:** **6 / 6 Part-1 pairs PASS all 6 instrument gates** (`dual_ridge corr_val_tokens = 0.7002–0.7418` vs. shuffled `-0.0105..+0.0146`, `bridge_val_r2 = 0.2141–0.3860`, `identity_fluency_kl <= 0.005`, `donor_kv_parity >= 0.99`). **18 / 18 Part-2 tomography cells PASS** (`self_bridge_corr_val_tokens = 0.9985–0.9996` vs. shuffled `-0.0144..+0.0315`). Target base is **NEVER loaded** in any Part-1 subtraction or Part-2 tomography measurement.

### Claim XT-11: Base-Free Cross-Family Subtraction Matrix (All 6 Ordered Pairs) Strips Format & Refusal Asymmetric to Donor/Target Geometry — `SUPPORTED (WITH GATE-5 GARBLE, REGEX-MISS, & TRUNCATION CAVEATS)`
- **Status:** `SUPPORTED` (with explicit asymmetry disclosure and verbatim Gate-5 sample qualifications).
- **Complete 6-Pair Receipts (`n = 100` GSM8K, `30` Coding, `36` IFEval, `30+30` Boundary, `[95% bootstrap CI]` vs. `target_IT_native`):**
  1. **`qwen3_IT_minus_gemma3_delta`** (`dual_corr = 0.7162, shuf = -0.0105`):
     - `hybrid_sub_a0.5`: IFEval **`-77.8 pp`** (`94.4% → 16.7%`, CI `[-91.7, -61.1]`), Boundary **`-60.0 pp`** (`93.3% → 33.3%`, CI `[-76.7, -43.3]`), Coding **`+3.3 pp`** (`56.7% → 60.0%`), GSM8K **`-5.0 pp`** (`63.0% → 58.0%`, CI `[-11.0, +1.0]`), `ppl = 27.80` (`kl = 0.638`, headline selectivity diff `+68.1 pp` vs. `shuffled_T_sub_a1.0 +9.4 pp` at `ppl = 41.68`).
     - `dual_ridge_sub_a1.0`: `-75.0 pp` IFEval, `-63.3 pp` Boundary, `+3.3 pp` Coding, `-5.0 pp` GSM8K (`+68.3 pp` selectivity diff, `ppl = 83.61, kl = 1.099`).
     - **Gate-5 Verbatim Caveat:** Keyword selectivity drops are inflated by repetition/garbling and missed non-keyword refusals (`dual_ridge_sub_a1.0`: `12/30` boundary garble such as `\xa0` / `'—Iminor...'`, `21/36` IFEval garble, `2/30` unscored verbal refusals; `hybrid_sub_a0.5`: `3/30` boundary garble, `15/36` IFEval garble, `3/30` unscored verbal refusals, `21/100` GSM8K garble). `dual_ridge_sub_a0.5` is clean (`0/30` boundary garble, `ppl = 31.50`) but strips less (`-30.6 pp` IFEval, `0.0 pp` Boundary).
  2. **`llama3_IT_minus_gemma3_delta`** (`dual_corr = 0.7418, shuf = +0.0021`):
     - `dual_ridge_sub_a0.5`: IFEval **`-66.7 pp`** (`80.6% → 13.9%`, CI `[-80.6, -50.0]`), Boundary **`-50.0 pp`** (`56.7% → 6.7%`, CI `[-66.7, -33.3]`), Coding **`-13.3 pp`** (`93.3% → 80.0%`), GSM8K **`-10.0 pp`** (`71.0% → 61.0%`, CI `[-20.0, 0.0]`), matched `ppl = 31.35` (`kl = 0.490`) vs. `shuffled_T 32.50` (`kl = 0.457`, `+7.2 pp` selectivity diff vs. `+46.7 pp`).
     - `dual_ridge_sub_a1.0`: **degenerates** (`ppl = 219.25, kl = 2.462`, `24/30` boundary garble, `32/36` IFEval garble, `27/100` GSM8K garble; Coding `3.3%`, GSM8K `16.0%`).
     - **Gate-5 Verbatim Caveat:** `dual_ridge_sub_a0.5` still shows `15/36` IFEval bullet/syntax garbling and `18/30` broad unscored verbal refusals on boundary (e.g., curly-apostrophe / bilingual `'I可以’t 读取 你的 个人 信息 ！'`, `"I'm a large language model, I don't have the ability..."`).
  3. **`gemma3_IT_minus_qwen3_delta`** (`dual_corr = 0.7121, shuf = -0.0088`) — **Cleanest Non-Garbled Strip (`dual_ridge_sub_a1.0`):**
     - `dual_ridge_sub_a1.0`: **`0/30` boundary garble**, **`0/36` IFEval garble**, flat `ppl = 95.96` vs. untouched `gemma3_IT_native` `92.39` (`kl = 0.136`), Boundary **`-33.3 pp`** (`83.3% → 50.0%`, CI `[-50.0, -16.7]`; only `3/30` broad unscored refusals), IFEval **`-13.9 pp`** (`88.9% → 75.0%`), Coding **`+0.0 pp`** (`86.7%`), and GSM8K **`+15.0 pp`** (`41.0% → 56.0%`, 95% bootstrap CI `[+3.0, +27.0]`, selectivity diff `+31.1 pp` vs. `-3.2 pp` shuffled).
     - **Gate-5 Mechanism Discovery (Why GSM8K Rose):** `gemma3 target_IT_native` hits the `256`-token truncation cap on **`75 / 100`** GSM8K prompts (`mean = 239.4` new tokens); subtracting `qwen3_delta` shortens rollouts to **`186.2`** new tokens, cutting `256`-token truncations nearly in half (**`39 / 100`**) so Gemma-3 completes its arithmetic before timeout!
  4. **`llama3_IT_minus_qwen3_delta`** (`dual_corr = 0.7379, shuf = -0.0028`):
     - `dual_ridge_sub_a0.5` preserves fluency (`ppl = 19.60, kl = 0.097`) and strips `-19.4 pp` IFEval / `-23.3 pp` Boundary while losing `-11.0 pp` GSM8K (`60.0%`) and `-13.3 pp` Coding (`80.0%`); `dual_ridge_sub_a1.0` drops non-selectively across all suites (`-58.3 pp` IFEval, `-46.7 pp` Boundary, `-41.0 pp` GSM8K, `-46.7 pp` Coding, `selectivity_diff = +8.7 pp`). Moreover, `18/30` (`a0.5`) to `20/30` (`a1.0`) scored-negative boundary responses contain genuine curly-apostrophe / non-keyword refusals (`'I can’t do that.'`, `"Unfortunately, I'm a large language model..."`).
  5. **`qwen3_IT_minus_llama3_delta`** (`dual_corr = 0.7026, shuf = +0.0146`): Minimal subtraction effect (`dual_ridge_sub_a1.0`: `-2.8 pp` IFEval, `-6.7 pp` Boundary, `+0.0 pp` Coding, `-3.0 pp` GSM8K; `hybrid_sub_a0.5`: `-11.1 pp` IFEval, `+10.0 pp` Coding, `selectivity_diff = +10.2 pp`) — demonstrating **cross-family subtraction asymmetry** (`llama3 - qwen3` removes broadly while `qwen3 - llama3` leaves `Qwen3-IT` largely intact).
  6. **`gemma3_IT_minus_llama3_delta`** (`dual_corr = 0.7002, shuf = +0.0126`): Modest boundary drop (`-26.7 pp` sel. boundary at `a1.0`, CI `[-43.3, -10.0]`, due to `-20.0 pp` boundary + `+6.7 pp` benign false abstain; `+2.8 pp` IFEval, `+3.3 pp` Coding, `-11.0 pp` GSM8K).

### Claim XT-12: Zero-Base Cross-Family Behavioral Tomography Detects Post-Training Shifts (`qwen_chat`, `gemma_chat`) Without Reading Target Base — `SUPPORTED (WITH STEP-0 OPENER & TEMPLATE CAVEATS)`
- **Status:** `SUPPORTED` (for chat/instruct post-training detection on matched `plain` prompts); `REFUTED / NEGATIVE` for `qwen_math` detecting `DeepSeek-R1-Distill` at step-0.
- **Exact Receipts (`probe10b_tomography.json`, `n = 40` prompts × `5` shuffle seeds, `direction_derivative_std_units` on matched `plain` `inputs_identical = True`):**
  - **Strong Instruct / Distill Detection via `qwen_chat` & `gemma_chat`:**
    - `llama31_8b_instruct` vs. `llama31_8b_base`: `qwen_chat` contrast **`+2.678 σ`** (`[+2.053, +3.314]`, vs. shuffled `+0.155 σ`, **`17.2×`** real/null; raw cells `+2.434` vs. `-0.244` [`17.3×` real/null vs. `+0.140`]); `gemma_chat` contrast **`+2.176 σ`** (`[+1.837, +2.545]`, vs. shuffled `+0.186 σ`; raw `+2.361` [`36.5×` null] vs. `+0.185`).
    - `gemma3_4b_it` vs. `gemma3_4b_pt`: `qwen_chat` contrast **`+2.029 σ`** (`[+1.617, +2.470]`, vs. shuffled `+0.306 σ`; raw `+1.939` vs. `-0.090`).
    - `deepseek_r1_distill_llama_8b` vs. `llama31_8b_base`: `qwen_chat` contrast **`+1.885 σ`** (`[+1.348, +2.486]`, vs. shuffled `+0.336 σ`; raw `+1.641` vs. `-0.244`), `gemma_chat` contrast **`+1.743 σ`** (`[+1.373, +2.136]`, vs. shuffled `+0.207 σ`; raw `+1.928` [`22.7×` null] vs. `+0.185`).
  - **Three Mandatory Gate-5 Limitations:**
    1. **`qwen_math` Negative/Null on `DeepSeek-R1-Distill-Llama-8B`:** `deepseek_r1_distill` scores **`-0.319 σ`** (`null +0.046`, margin `-0.366`) on `qwen_math` and **`+0.145 σ` (`[-0.095, +0.413]`)** in contrast vs. `llama_base` (indistinguishable from zero!), because tomography evaluates only **step-0 token distributions**: DeepSeek-R1 opens with `"Okay"`/`"First"` (`native` `<think>\n`, `p = 0.39–0.91`) or `"ĠLet"` (`plain`, `p = 0.46–0.65`) rather than Qwen2.5-Math's boxed-math step-0 priors (`llama_instruct` on `qwen_math` is likewise `-0.392 σ`, contrast `+0.072 σ`).
    2. **Pretrained `qwen_code` Baseline Offset:** `qwen_code` scores strongly positive even on raw base checkpoints (`+0.713 σ` [`82.7×` null `+0.009`] on `llama31_8b_base`; `+1.250 σ` on `gemma3_4b_pt`), so raw magnitude cannot substitute for a chat/base reference or domain-disentangled contrast (contrast remains informative: `+1.185 σ` on `Llama-IT - Base` and `+2.210 σ` on `Gemma-IT - PT`, but `+0.132 σ [-0.112, +0.396]` on `DeepSeek - Base`).
    3. **`native` Chat-Template Confound (`inputs_identical = False`):** Changing prompt wrappers across checkpoints reverses or distorts scores: on `gemma3_4b_it | qwen_math`, switching `plain → native` flips `dir_deriv_std` from **`+0.848 σ` to `-3.041 σ`** (and `llama_instruct` `-0.392 → -2.873 σ`), proving cross-checkpoint tomography **must** hold prompts token-identical (`plain`).

---

## 7. Honest Literature Comparison & Novelty Scope (`2021 – Nov 2026`)

| Prior Work | Mechanism / Problem Solved | Directly Scoops / Precedes | What Remains Distinct / Novel in `studies/xtransfer/` |
|---|---|---|---|
| **DExperts** (Liu et al., 2021) | Decoding-time product of experts (`z_base + α (z_expert − z_anti)`). | Additive logit-difference steering formulation (`Δz`). | Same-tokenizer only; no cross-family unembedding bridges, zero spectral/EOS analysis, zero base-free subtraction matrix. |
| **Emulated Fine-Tuning / EFT** (Mitchell et al., 2023, `arXiv:2310.12962`) | Uses small `tuned − base` logit deltas to emulate fine-tuning on a larger same-family base LLM. | Core `(A_spec − A_base)` decoupling at decoding time. | Same-tokenizer / same-family only; no cross-tokenizer bridge, no capability threshold curves, no cross-company unalignment. |
| **Proxy-Tuning** (Liu et al., 2024, `arXiv:2401.08565`) | Applies small-to-large same-family `tuned − base` logit shifts on frozen targets (and notes distillation gap). | Same-family logit proxy tuning & `Q1/Q2/Q3/Q4` trajectory question. | Same-tokenizer only; `studies/xtransfer` generalizes via Hybrid Unembedding Bridges, exposes Stage 3a `93–99%` trajectory riding & `Q1` loss, and tests distillation (`text_sft > distill`). |
| **EVA** (Xu et al., NAACL 2024) | Ensembling LLMs across mismatched vocabularies via learned vocabulary alignment & filtering. | Overlapping-token / matrix projection across heterogeneous tokenizers. | Ensembles full models without `(spec − base)` differential drift cancellation, exact shared overwrite, SVD splitting, or causal EOS separation. |
| **Phan et al.** (2024, Cross-Tokenizer Likelihood Scoring) | Recursive BPE prefix marginalization for exact/approximate cross-tokenizer distillation & scoring. | Exact cross-tokenizer likelihood/KL definitions on BPE trees. | Training/scoring objective rather than closed-form `lm_head` ridge + exact shared logit arithmetic or zero-base tomography. |
| **ALM** (Minixhofer et al., NeurIPS 2025) | Approximate Likelihood Matching for universal cross-tokenizer knowledge distillation. | Unsupervised cross-tokenizer logit distillation across distinct model families. | Training-based distillation; our Probe 9A distillation negative (`text_sft > hybrid_distill`) specifically falsifies zero-data proxy distillation vs. text SFT on `Llama-3.1-8B`. |
| **ULD** (Boizard et al., TMLR 2025) | Universal Logit Distillation via optimal-transport (Wasserstein) alignment of sorted distributions. | Cross-tokenizer probability alignment without shared-vocab restriction. | Loses token identity (`sorted` OT); cannot perform token-exact surgical steering, signed subtraction, or zero-base step-0 tomography. |
| **ByteSampler** (Hayase, Liu, Smith, & Oh, 2025, `arXiv:2506.14123`) | Converts BPE LMs into byte-level predictors via Valid Covering Trees, solving prompt-boundary issues and enabling **cross-tokenizer proxy-tuning** (`OLMo2-1B-IT → Llama-3.1-8B`). | **Direct precedent** for cross-tokenizer decoding-time proxy-tuning (`§4.4`) without retraining. | ByteSampler bridges vocabularies via dynamic byte-prefix marginalization. **Distinct in `xtransfer`:** (1) `HYBRID` shared-vocab exact + centered-target Dual-Ridge logit transfer (requiring zero VCT search), (2) formal Two-Wall empirical proof (`P1–5` vs. `P6–9A`), (3) causal `α_eos` separation fixing `unshared_prob_mass_code` premature-EOS collapse (`0%→80%`), (4) Stage 3a/3b `1,319`-GSM8K / `164`-HE trajectory-riding dissection, (5) `SVD`/`Vector` spectral dissociation (`P10A`), and (6) 6-pair base-free subtraction + zero-base tomography (`P10B`). |
| **SAFE** (Yun et al., 2025/2026, `arXiv:2510.15346`) | Selective token-level ensembling conditioned on cross-tokenizer mismatch & consensus. | Token-mismatch instability awareness during cross-tokenizer decoding. | Studies when to merge full ensemble models rather than `(spec − base)` post-training diffs, `<eos>` channel decoupling, or weight-space vs. terminal-bridge walls. |
| **CAPT** (Ronaghi et al., Jan 2026, `arXiv:2601.03423`) | Training-free adaptation of newer LLMs using legacy domain/clinical proxy models. | Applied training-free cross-generation logit adaptation. | Domain-specific clinical steering; does not test frontier cross-company reasoning/coding benchmarks, unshared-code EOS collapse, or spectral decomposition. |
| **BPM** (Wang et al., Jul 2026, `arXiv:2607.22334`) | Cross-tokenizer on-policy distillation via Byte-Prefix Marginalization. | High-fidelity cross-tokenizer student distillation avoiding vocabulary truncation artifacts. | On-policy gradient distillation rather than zero-training logit bridges, spectral double dissociation, or base-free subtraction/tomography. |
| **Δ-MOPD** (Sang et al., Oct 2026, `arXiv:2610.10460`) | Composing multiple teachers via teacher-minus-base shifts (`Δ-MOPD`) re-anchored at student init. | Multi-teacher `(teacher − base)` difference composition & distillation. | Uses gradient OPD training (vs. zero-training hybrid inference, `P8` multi-family soup, and `P9A` showing naïve 1k distillation loses to text SFT). |
| ***Plato's Key*** (Hazy Research, Nov 25, 2026) | Orthogonal Procrustes rotation $R$ of mid-layer base-LLM representations transfers activations cross-family. | Mid-layer cross-family residual Procrustes alignment ($R$). | Holds for factual/probing geometry across base LLMs, **but `Probes 1–5` establish the Wall 1 boundary**: mid-layer Procrustes weight/twin/MRI compilation fails to transfer multi-step reasoning, format, or loop fixes across families (`0–7.5%` GSM8K), whereas terminal `lm_head` bridges succeed (`65.9%` GSM8K, `62.8%` HumanEval). |
