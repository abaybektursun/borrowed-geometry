# KEYGRAFT

Cross-family mechanistic anatomy of *Plato's Key* and zero-gradient weight-level MLP transplantation across base LLMs (dense and MoE).

`KEYGRAFT` unifies *Plato's Key* (Hazy Research, Nov 25, 2026), *Returning to the Neuron Basis, Part 1* (Anthropic, Finding 3 & App. D), `SCALEREGIME` (`Q_{2\Pi}`, write-rank physics, `S_off`), and `jmech` (Jacobian-lens signed counterfactual attribution) into a single pre-registered 3-phase protocol ([`SPEC.md`](SPEC.md)).

## Pinned Ungated Base Model Roster

All models are **base** (non-instruct) checkpoints to avoid chat-template and post-training overconfidence confounds:

| Role | HF Model ID (Ungated) | Width $d$ | Layers $L$ | Arch |
|---|---|---:|---:|---|
| Primary Dense Anchor A | `NousResearch/Meta-Llama-3.1-8B` | 4096 | 32 | Dense SwiGLU (BOS) |
| Primary Dense Anchor B | `Qwen/Qwen2.5-7B` | 3584 | 28 | Dense SwiGLU (no BOS) |
| Same-Width Dense Contrast | `Qwen/Qwen3-8B-Base` | 4096 | 36 | Dense SwiGLU (no BOS) |
| Same-Width Cross-Family Contrast | `allenai/Olmo-3-1025-7B` | 4096 | 32 | Dense SwiGLU |
| Sparse MoE Recipient 1 | `allenai/OLMoE-1B-7B-0924` | 2048 | 16 | MoE ($E=64, K=8$) |
| Sparse MoE Recipient 2 | `Qwen/Qwen3-30B-A3B-Base` | 2048 | 48 | MoE ($E=128, K=8$) |

*(Optional asymmetric/post-FFN-norm pairs: `Qwen/Qwen2.5-14B`, `NousResearch/Llama-3.2-3B`, and `google/gemma-2-9b` when gated access is configured.)*

## Dataset & Strict Disjointness (`lib/data.py`)

- **Benchmark:** PopQA-16-Cloze (`akariasai/PopQA`, plus optional Hernandez-LRE loader and offline synthetic CPU fixture).
- **16 Relations Stratified into 2 Mechanistic Classes:**
  - **Type-I (10 subject-enriched early-mid relations):** `capital`, `capital of`, `country`, `place of birth`, `occupation`, `sport`, `religion`, `color`, `father`, `mother`.
  - **Type-II (6 creative-work / late associative relations — Anthropic Part 1 App. D contrast):** `author`, `director`, `composer`, `producer`, `screenwriter`, `genre`.
- **4 Cloze Templates (`T0`–`T3`):** Every template has a non-empty prefix and space-delimited suffix (`prompt == prompt.rstrip()`, exact `[c0, c1)` subject span from template substitution, `p >= 1` even on BOS-less Qwen tokenizers, and `len(ids) > p + 1`). `T0` is used for fit/selection; `T1` is the primary held-out paraphrase test; `T2`/`T3` serve as dark-memory checks.
- **Deterministic Subject-Disjoint Splits:** `SHA256("keygraft_v1|" + str(subj_id))` → 40% `POOL_FIT` / 15% `POOL_VAL` / 45% `POOL_TEST`, verified by `assert_zero_subject_overlap()`. All 3-shot ICL exemplars come strictly from `POOL_FIT`. Mandatory `ans_seen_in_fit` vs `ans_unseen_in_fit` subgroup tagging prevents answer-direction memorization confounds.
- **Fact Stratification:** `TEST_BOTH_KNOWN`, `TEST_DARK_MEM`, `TEST_TRULY_ABSENT` (fails all 4 checks: direct `T0`, 3-shot ICL, `T1`/`T2`/`T3`, and 50-way within-relation candidate rank-1; flags ultra-pure `rank > 5`), plus falsifier stratum `TEST_NEITHER_KNOWN` and per-relation majority-answer baseline.

## Engineering & Numerical Invariants

- **Precision:** Load model weights in `bf16`; execute **all** Procrustes SVDs, centering/scaling (`s_PK`, `s_pull`, `s_push`), `Q_{2\Pi}` transforms, J-lens gradients, hook math, teacher-forced log-probs, KL/NLL, and bootstrap statistics strictly in `fp32`.
- **VRAM Budget (Single 80–96 GB GPU):** Donor and recipient are **never** co-resident in VRAM — Pass 1 exports donor keys, J-lens attributions, and sparse weight slices to disk; Pass 2 mounts them into the recipient.
- **Strict JSONL I/O:** All sample dumps are written and read strictly on `\n` (immune to Unicode `U+2028`/`U+2029` line separators).

## Run Order

1. **Weight-Free CPU Verification (<30s on laptop):**
   ```bash
   python -m studies.keygraft.dryrun
   ```
   Verifies `align.py` (square & semi-orthogonal Procrustes + `Q_{2\Pi}`), `models.py` (`build_planted_rotated_twin` square & padded), `fork_engine.py` (KV-cached fork parity), `hooks.py` (`G0_PLANTED` end-to-end graft, `svd_matched_rank_share`, iso-energy matching), and `data.py` (splits, alignment, grading, strict JSONL).

2. **Phase 0 — Calibration & Hard Stop-Gates (~2 GPU-h):**
   - `G0_REPRO`: Plato's Key anchor reproduction (`NousResearch/Meta-Llama-3.1-8B` → `Qwen/Qwen2.5-7B`).
   - `G0_IDENT`: Exact identity hook parity (`< 1e-5` max abs logit diff).
   - `G0_PLANTED`: Exact gauge-rotated twin positive control (both square $d_A=d_B$ and padded semi-orthogonal $d_B = d_A + 512$; $\ge 90\%$ recovery vs $\le 3\%$ random rotation).
   - *Hard stop: Phase 1 & 2 do not run unless all 3 Phase 0 gates pass.*

3. **Phase 1 — Inside Plato's Key: Neuron & MoE Router Anatomy (~6–8 GPU-h):**
   - `E1.1`: Downstream recipient MLP alignment (`cosine`, `Top-k Jaccard`, `WAO`, `FCNR@64`).
   - `E1.2`: MoE router vs. within-expert decomposition (`OLMoE-1B-7B-0924`, `Qwen3-30B-A3B-Base`).
   - `E1.3`: Nested M1 vs. M0 predictive $\Delta\text{AUROC}$ on `TEST_BOTH_KNOWN` and `TEST_DARK_MEM`.
   - `E1.4`: Causal missing-neuron restoration rescue (`restore_native_k` vs energy-matched `Q_{2\Pi}`/random/no-key controls).
   - `E1.5`: Cross-family `W_down` dictionary alignment under $R$ vs. subspace-preserving $Q_{2\Pi}$ null (Hungarian matching).
   - `E1.6`: $2 \times 2 \times 2$ Type-I vs. Type-II $\times$ Position $\times$ Depth disaggregation.

4. **Phase 2 — Zero-Gradient Weight-Level Transplantation (~8–12 GPU-h):**
   - Evaluated strictly on `TEST_TRULY_ABSENT` (`G2_N_ABSENT`: $n \ge 300$ per direction) on held-out `T1` (plus `T0` and `TEST_NEITHER_KNOWN` falsifier).
   - Regimes `2A` ($m=1$ per-fact) and `2B` ($m \in \{10, 50\}$ batch transplant) across all arms (`native_topk_jlens`, `native_topk_act`, `rot_hidden_q2pi`, `svd_matched_rank_share`, `svd_matched_k`, `full_mlp_graft_add/replace`, and controls `random_k_neurons`, `wrong_subject_same_rel`, `shuffled_R`, `random_orth_R`, `platos_key_act_swap`).
   - Simultaneous 3-axis viability checks: `Acc_multi(T1)`, `Ret_known >= 0.90` (`Ret_same_rel >= 0.85`), `KL_wiki <= 0.15` nats, and `S_off`.

## Directory Layout

- [`SPEC.md`](SPEC.md) — Pre-registered math, hypotheses, gates, and Outcome A/B/C decision table.
- [`requirements_colab.txt`](requirements_colab.txt) — Pinned Colab GPU environment dependencies.
- [`dryrun.py`](dryrun.py) — Weight-free CPU verification suite.
- `lib/` — Core modules (`align.py`, `attrib.py`, `cache.py`, `data.py`, `fork_engine.py`, `gates.py`, `hooks.py`, `models.py`, `stats.py`).
- `scripts/` — Phase 0 / Phase 1 / Phase 2 runners and analysis scripts.
