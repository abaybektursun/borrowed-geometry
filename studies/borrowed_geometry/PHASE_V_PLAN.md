# Phase V Master Research Plan — Exp 17: *The Law & The Machine*

> **Single Flagship Thesis (*Platonic Operators*, Phase V Closure):**
> Causal autoregressive pretraining compiles a universal, mathematically characterizable, finite-temperature Fock/K-composition **Platonic Operator** governed by a **2D $(\Phi_{\text{Platonic}}, \beta_{\text{eff}})$ phase diagram** inside the `~3%` attention spine, strictly factorized from the `~97%` FFN/MoE semantic ROM. Phase V (1) **closes the exact mathematical physics and preemptively fixes every Phase-IV vulnerability** (`Exp 17A`), (2) **turns that law into a working, hot-swappable compositional von Neumann `CPU × ROM` Language Machine** (`Exp 17B`, gated on a 25-min Stage-0 carving curve), and (3) **tests the Zero-Text Test-Tone Gauge vs. *Plato's Key* (`2612.33762`) and Gauge-Exact Cross-Architecture Cartridge Teleportation vs. `Cross-LoRA` (`2508.05232`)** (`Exp 17C`, gated on a 25-min Stage-0 probe).

*Plan audited and reconciled across 6 parallel specialist subagents (Gate-1 Frontier Literature Cartography, Metal Artifact & Blind-Spot Audit, First-Principles Physics Stress-Test, Exp 17A Physics Spec, Exp 17B/17C Architecture Spec, and Gate-1.5 Adversarial Trap Audit verified live on `torch 2.16.0` / `transformers 5.27.1`).*

---

## 1. Strategic Decision & Gate-1 / First-Principles Elimination Matrix

Before choosing Phase V, we audited all 6 candidate directions against live Dec 2026 arXiv literature, raw Phase I–IV disk artifacts, `fp64` numerical proofs, and the 7 Iron Rules of [`meta/HARNESS.md`](../../meta/HARNESS.md):

| Candidate Direction | Verdict | Decisive Evidence (Gate-1 Literature + Metal / `fp64` Proof) |
|---|---|---|
| **Exp 17A — Exact Physics Closure & Mathematical Theorem of Platonic Operators** | **PRIMARY MUST-DO (#1)** | Wide-open theory white space (dual to Chlon & Chlon `2610.36138`, transcends $\beta\to\infty$ tropical papers `2604.14727`/`2601.09775`), reuses all 27 warm S3 Exp 16A ckpts + 58 Exp 16B Pythia ckpts, and **defuses all 5 lethal referee vulnerabilities** caught at the metal (`Pythia-6.9B` slice miss, Exp 16A/16B midpoint bypass leakage, `Mixed Integers` negative-QK false-positive order parameter, `10M` Frenet–Serret `P2` shortcut, missing `Proteins` `C2` knockout). |
| **Exp 17B — Working von Neumann Split-Brain Language Computer (`CPU × ROM`)** | **CO-FLAGSHIP (#2, Stage-0B Gated)** | Uncontested white space vs. Apple `MemoryLLM` (`2602.00398`, from-scratch token lookup), UvA `KOFF` (`2605.29075`, keeps 80–88% FFN), KAIST LoRA-memory (`2603.01097`, intact LLM), and Stanford `Cartridges`/`CAS` (`2506.06266`/`2606.04557`, KV-cache only). Fixes Exp 15C's 1-hop calibration overfitting (`two_hop 20.3% → 0.0%`) and tests compositional `ROM_A × CPU` & never-jointly-trained `ROM_A × ROM_B` on carved `Qwen3-30B-A3B` (`10–20B` MoE deleted) + `Qwen2.5-7B`. |
| **Exp 17C — Zero-Text Test-Tone Gauge vs. *Plato's Key* & Cartridge Teleportation** | **HIGH-UPSIDE BRIDGE (#3, Stage-0C Gated)** | Directly leapfrogs *Plato's Key* (`2612.33762`, requires `<5k` shared English prompts) and fixes the $O(d)$ residual-gauge blindness of `Cross-LoRA` (`2508.05232`). Win-win Gauge Showdown (`R_test_tone` vs `R_platos_key` on `Intact` & `Attn-Only`) + exact `RMSNorm`-folded rectangular (`3584 ↔ 2048`) cartridge teleportation. Strict 1-probe kill bar (`~25 min`). |
| **Optional Add-On — `MusicGen-medium` 5th Pure-Audio Modality (`17A.5`)** | **SURGICAL ADD-ON (+25 min)** | Extends Pouw et al. (`2604.06356`, SpeechLM induction heads) into a 6-node rigid Procrustes Hexagram (`Text + Protein + Audio AR + Pythia + Qwen3 + 0-SGD Feynman v2`). |
| **Platonic Epitaxy / Analytical Induction Seeding** | **PASS / DEFER (SCOOPED)** | **Directly scooped** by Fittschen et al. (`2611.35333`, Nov 2026: zero-language hand-built induction circuit recovers 100% of 30M-word pre-pretraining gain and fades by 300M words) and Yamaguchi et al. (`2609.39827`, 7B/100B synthetic PPT). |
| **Recursive Causal Newton-Looping & SciML SOTA Race** | **KILLED BY MATH** | Verified in `fp64`: strictly causal (lower-triangular, nilpotent) prequential residual feedback hits a **hard Volterra floor (`0.1181` vs Bayes `0.0121`)** on `C1a`, mathematically explaining Exp 13A's `K=4 (0.1295)` plateau! Absorbed as a theorem into `17A.3`; do not race `Walrus`/`Chronos-3` (Tan et al., NeurIPS 2024). |

---

## 2. Five Critical Metal Catches Already Solved Before Writing Code

Every single one of these was verified directly against persisted JSONs and `torch 2.16.0` / `transformers 5.27.1`:

1. **Exp 16B `Pythia-6.9B` & `410M` Slice-Location Confound:** Exp 6B (`results/exp6_full/probes/pythia_6p9b_step143000_full_english_probe.json`) proves `Pythia-6.9B` retains `maxInd = 0.900 (L5H1)` and `Intact C1a = 0.2340` at `step143k` with ALL top-5 PrevToken heads in **`L1..L6`**, whereas Exp 16B sliced `mid50 = L8..23` (cutting off 100% of PrevToken heads!). Meanwhile, `Pythia-70M (L1..4, step143k)` degrades standalone (`0.258 → 0.958`) yet **still stitches rigidly into `Qwen3-30B` at `0.648 (+44.9σ, b1=0.931, b2=0.999)`** — pointing to residual gauge drift + high-$\beta$ freeze-out rather than circuit death.
2. **Existing `GPTNeoX` Interleaved-QKV Bug (`lib/exp12_platonic_ops.py:143–145`):** `GPTNeoXAttention.query_key_value` is per-head interleaved `[n_heads, 3, head_dim]`, NOT contiguous `[Q; K; V]`. Plus `Pythia` has `rotary_pct = 0.25` (75% unrotated channels!) and `nn.LayerNorm` mean-centering + bias.
3. **False-Positive Single-Head Order Parameter (`Mixed Integers` `max|QK_id| = -0.6713`):** `Mixed Integers 1000M` has `mean_ov = +0.419 (max +0.820)` and **negative** `qk_id = -0.671` (1-layer bag-of-context unigram boost + anti-self-attention repulsion), while `Feynman v2`'s orthogonal-slot induction heads have zero same-layer trace (`4.1e-12`). Only the **2-layer signed K-composition Wilson loop $\Phi_{\text{Platonic}}$** cleanly scores `1.0000` on `Feynman v2` and `0.0089` on `Mixed Integers`.
4. **Silent `q_norm` Annihilation & `bf16` Overflow in $\beta$-Hooks:** Hooking `q_proj` is a silent no-op on `Qwen3Moe` (`8.75e-7` diff) and cross-contaminates other heads on `OLMoE` (`6.46e-6`), while scaling `q` in `bf16` at $\beta \ge 10$ produces `2.4–4.3` SDPA error. All $\beta$-hooks MUST intercept **post-`q_norm`, post-`clip_qkv`, post-`RoPE` inside `fp32` SDPA**.
5. **Phase III–IV Bypass Leakage, `step0` False-Positive Z-Scores, & `normalized_skill` Pole:** Blind midpoint cuts (`6|6`, `Feynman v2 split=2`) leaked `byp1`/`byp2` on headline Procrustes edges; `n_perm=10` has `p_min = 0.0909` (cannot reach `p < 0.05`) and non-derangements; `step0` random Pythia hit `z = +20.02σ` at chance MSE `0.997`; and `max(intact_a, intact_b)` blew up `normalized_skill` to `+69,587%`. All fixed via topological splits (`Feynman v2 split=1`), `n_perm=50` true derangements, empirical `mse_zero`, bounded `R²_task` + `skill_to_dst`, and a 4-part alignment PASS gate.

---

## 3. Exp 17A — Exact Physics Closure & The Mathematical Theorem of Platonic Operators

**Code modules:** `lib/exp17_schema.py`, `lib/exp17a_physics.py`, `experiments/exp17a_physics_closure.py`, `run_exp17a_{aws,colab}.py`, `tests/test_exp17a.py`, `report_exp17.py`.

### 17A.1 — Exact 2D $(\Phi_{\text{Platonic}}, \beta_{\text{eff}})$ Phase Diagram (95 Warm Checkpoints)
- **Canonical `fp64` Weight Extraction (`extract_canonical_attn_layer`):**
  - Handles `TinyCompilerLM`, `FeynmanV2Operator`, `Qwen2`, `Qwen3Moe` (**explicit `config.head_dim = 128`, NEVER `H // n_heads`**!), `OLMoE`, `Llama-3`, `GPTNeoX` (interleaved `[n_heads, 3, hd, d]` + LayerNorm mean-centering $P_c = I - \frac{1}{d}\mathbf{1}\mathbf{1}^\top$ + bias), and `MusicGen` (`out_proj`).
  - Expands GQA (`repeat_interleave`), folds pre-attn norm $\gamma_\ell$ into $W_Q, W_K, W_V$, and folds `q_norm`/`k_norm` (per-head RMS $\sigma_q^{(h)}$ for `Qwen3Moe`, full-width RMS $\sigma_q$ for `OLMoE`).
  - Low-frequency RoPE projector $P_{\text{low},\ell} = \operatorname{diag}(\mathbf{1}[\omega_{\ell,c} \le \pi/128])$ reading exact per-layer `rotary_emb.inv_freq` / `layer_rope_thetas[l]` (auto-handles `Pythia` `rotary_pct=0.25`, `Qwen` `θ=1M`, `Feynman v2` `L0 θ=16 → 0` low-freq channels, `L1..3 θ=1M → 22/32`).
- **Exact $O(d \cdot d_h^2)$ QR-Factored 2-Layer Signed K-Composition Wilson Loop:**
  $$M_{\text{K-comp}}^{(h_2 \leftarrow h_1)} = \widehat{W}_{Q,\ell_2}^{(h_2)\top} P_{\text{low},\ell_2} \widehat{W}_{K,\ell_2}^{(h_2)} W_{O,\ell_1}^{(h_1)} \widetilde{W}_{V,\ell_1}^{(h_1)} = Q_{\text{low}}^\top C V_1, \quad C = K_{\text{low}} O_1 \in \mathbb{R}^{r \times d_h}$$
  $$\phi_{\text{raw}}(h_2 \leftarrow h_1) = \max\!\left(0, \frac{\operatorname{tr}(M)}{\|M\|_F \sqrt{r_{\text{low},\ell_2}}}\right), \quad \tau_K = \frac{\|K_{\text{low}} O_1\|_F}{\min(\|K_{\text{low}}\|_F\|O_1\|_2,\, \|K_{\text{low}}\|_2\|O_1\|_F)}$$
  $$\Phi_{\text{Platonic}} = \max_{\ell_1 < \ell_2,\; h_1, h_2} \; \phi_{\text{raw}}(h_2 \leftarrow h_1) \cdot \tau_K(h_2 \leftarrow h_1) \cdot P_{\text{prev}}^{\text{probe}}(h_1) \in [0, 1]$$
  *(Also log unweighted $\Phi_{\text{K-comp}} = \max \phi_{\text{raw}}\tau_K$ and $\Phi_{\text{top4}}$; `P_prev_probe(h_1)` is computed data-free on a deterministic anchor+Gaussian synthetic sequence so bias-driven `Feynman v2 L0` [`Wq0=Wk0=0`] and weight-driven pretrained heads are measured on an identical scale!)*
  - **Already verified in `fp64`:** `Feynman v2 (fp32) = 1.000000` (`bf16 = 0.9991`), `RowShuffle = 0.0328`, `RandomInit = 0.0089`, `Anti-Identity (Mixed Integers) = 0.0089`.
- **Effective Inverse Temperature $\beta_{\text{eff}}$:** $\beta_{\text{QK}}^{(h_2)} = \frac{1}{\sqrt{d_h}}\|R_{\overline{Q}} R_{\overline{K}}^\top\|_F$ ($\phi$-weighted mean over top-4 receiver heads), cross-checked against empirical logit-RMS on 15 anchor checkpoints (Spearman $\rho \ge 0.85$).
- **95 Checkpoints:** 27 Exp 16A S3 + 58 Exp 16B Pythia + 5 anchors (`Qwen3-30B-A3B L16..23`, `Qwen2.5-7B L10..17`, `OLMoE-1B-7B L0..15`, `ar_assoc_d512`, `Feynman v2`) + 5 `RowShuffle` nulls.
- **PASS / KILL:** `Feynman v2 = 1.000 ± 1e-6`, `Integers 1000M < 0.08`, all `RowShuffle < 0.08`, **AUROC $\ge 0.95$** ($p < 10^{-8}$) separating functional `C1a/C2 < 0.35` crystals from nulls (KILL if `< 0.85`), and 2D $(\Phi_{\text{Platonic}}, \beta_{\text{eff}})$ separates tropical `Proteins 1000M` from Fock `English 1000M` (`β_Prot / β_Eng >= 1.5×`, macro-F1 $\ge 0.88$).

### 17A.2 — $\beta$-Thermometer Unlock of `UniRef50 Proteins 1000M` (`C1a`) + Missing `C2` Head Causality
- **`BetaScalingContext` (Post-`q_norm`, Post-`RoPE`, `fp32` SDPA):** Intercepts inside custom `ALL_ATTENTION_FUNCTIONS` / `TinyLM` SDPA wrapper, scaling `q_fp32[:, head_indices] *= beta` in `fp32`. Zero weight mutation; active during **both** adapter training (`lr=1e-2`, `1,200` steps, `L=16`) and eval (`L=16, 32, 64`).
- **Part A (`Proteins 1000M` Cooling + `English 1000M` Reverse Heating):**
  - Sweep $\beta \in \{0.05, 0.1, 0.25, 0.5, 1.0, 2.0\} \times \{\text{top8\_ind\_L6\_8}, \text{all\_L0\_11}\} \times \text{pre\_readout\_rmsnorm} \in \{\text{False}, \text{True}\}$ (24 cells) on `Proteins 1000M C1a` + `RowShuffle(Proteins 1000M)` at best $\beta^*$ + `C2` check at $\beta^*$.
  - Reverse heating of `English 1000M` ($\beta \in \{0.25, 0.5, 1.0, 2.0, 4.0\}$) to verify sharpening freezes `English C1a` while `C2` stays intact!
- **Part B (Missing `C2` Induction-Head Knockout):** Top-$k$ ($k \in \{1, 2, 4, 8\}$) induction head zero-ablation on `Proteins 1000M` & `English 1000M` (`C2 L64`) vs. **10 layer+entropy-matched random draws**.
- **Part C (Reverse `Qwen3-30B ↔ Proteins(cooled β*)` Stitch on `C1a`):** Topological splits, Ridge + Procrustes, `n_perm=50` true derangements, `byp1/byp2`, vs uncooled `β=1.0` control.
- **PASS / KILL:** Cooling $\beta$ drops `Proteins 1000M C1a L64` from `~0.985 → < 0.40` ($\Delta > 0.50$, `RowShuffle > 0.90`); heating `English` degrades `C1a` by $\Delta > 0.25$ while `C2 < 0.35`; `C2` knockout $k=8$ hits $\Delta \ge 0.25, z \ge 3.5$ on BOTH universes; reverse `Qwen3 → Proteins(β*)` passes 4-part alignment gate (`st < 0.45`, beats `byp1/byp2`, `p_perm < 0.05`).

### 17A.3 — Two-Species Classification (`Shuffled-P2` vs `Ordered-P2`) & Nilpotent Causal Floor
- **`ShuffledHaarLorenz63Task`:** Permutes `(xs, ys, y_clean)` jointly via per-episode $\pi_b \sim \operatorname{Uniform}(S_L)$ **before** `_pack_paired_sequence` AND **before** `L=16` pool slicing (preventing single-lobe contiguous-window shift!). Evaluate Protocol A (train+test `Shuffled-P2`) and Protocol B (zero-shot `Ordered → Shuffled`).
- **Verified Analytical Reference Ceilings (`L=64` 2nd-half, `fp64`):**
  - `Local-Frenet-Lag1 (21 O(3)-invariants)`: Ordered **`0.1598`** → Shuffled **`0.9884`** (kills local moving-frame cheat!).
  - `Global 1-NN`: `L=16: 0.652`, `L=32: 0.405`, `L=64: 0.227`.
  - `RBF-Global`: Ordered `0.1766` vs Shuffled `0.1712`.
- **22 Models:** `{0, 10, 30, 100, 1000}M × {English, Proteins, Integers}` (+ cooled `Proteins`), `ar_noisy_majority`, `OLMoE L4..11`, `Qwen3-30B L16..23`, `Feynman v2`, + 3 `RowShuffle` nulls.
- **PASS / KILL:** All `10M` checkpoints + `Integers 1000M` collapse **`> 0.85`** on `Shuffled-P2` (**Species I: Local Moving-Frame**); `English 1000M`, `Qwen3-30B`, `Feynman v2` stay **`< 0.40`** at `L=64` and strictly improve `L16 → L64` by $\ge 0.10$ (**Species II: Global Non-Local Crystal**).
- **Nilpotent Causal Prequential Floor (`verify_nilpotent_causal_floor`):** Persists the exact `fp64` proof that strictly causal lower-triangular $(K_{\text{causal}})_{t,s}$ ($\|K^L\|_F = 0$) saturates at **`0.1111–0.1181`** (`K=4..16`, continuous flow `0.1126`) vs Bayes `0.0122` and symmetric batch GD `0.0132` — closing Exp 13A's `K=4 (0.1295)` plateau mathematically.

### 17A.4 — Pythia `70M→12B` 3-Way Causal Autopsy & Exact RRR RKHS Completeness Test
- **Part A (Pythia `70M→12B` 3-Way Autopsy):** Full-depth English head probes at `step143k` across all 7 scales + `select_circuit_slice(..., min_frac=0.0, max_frac=0.95)` (specifically comparing `6.9B L1..10` vs `mid50 L8..23`, and `410M L4..9` vs `mid50 L6..17`). Run 4 matched arms across `step ∈ {0, 1k, 4k, 8k, 16k, 64k, 143k}` (`lr=1e-2` matched stats on `C1a + C2`):
  1. `Intact` (`zero_mlp=False`) + `ind_intact`
  2. `Attn-Only` (`zero_mlp=True`, `InputStatsMatcher` + `ScalarRMSMatcher`) + `ind_attn_only`
  3. `Attn-Only + Rung-1` (unfrozen `input_layernorm` + per-layer `ResidualBiasMLP`, **SHA-256 frozen-attention lock**, + mandatory kill-switch `RowShuffle + Rung-1 > 0.90`)
  4. `Attn-Only + β-Cooling` ($\beta \in \{0.1, 0.25, 0.5\}$ via `fp32` SDPA wrapper).
  Cleanly classifies each scale's degradation into **(H1) Slice Misalignment**, **(H2) LayerNorm/Bias Gauge Drift**, **(H3) High-$\beta$ Freeze-Out**, or **(H4) True Parallel-MLP Entanglement**.
- **Part B (Exact `fp64` RRR vs `SVD(S)` RKHS Completeness):** Bidirectional `Qwen3-30B ↔ Qwen2.5-7B` and `Mamba-7B ↔ Qwen2.5-7B` across `C1a` dimensions $d \in \{2, 4, 8, 16\}$ (`L_train = L_cal = 24 → L_test = 64`), comparing exact Reduced-Rank Regression $W_r^{\text{RRR}}$ vs unweighted `SVD(S)` over $r \in \{1..256, \text{full}\}$, measuring minimal 90%-skill rank $r_{90}^*(d)$ and eager downstream attention-weight KL divergence $\operatorname{KL}(A_{\text{full}} \| A_{\text{rank-}r})$.

### 17A.5 — Airtight Topological-Cut Pentagram (+ Optional `MusicGen-medium` 6th Audio Node)
- **Topological Split Rule:** `Feynman v2` hard-set **`split = 1` (`L0 | L1..3`)**; all pretrained models use `find_topological_split` (`L_prev | L_ind`).
- **4-Part Gate-2 Alignment PASS (`n_perm = 50` true derangements, empirical `mse_zero`):**
  1. **Bypass dominance:** `st < min(byp1, byp2) - 0.05`
  2. **Absolute task skill:** $R^2_{\text{task}} = 1 - \text{st}/\text{mse}_{\text{zero}} \ge 0.25$ (kills `step0` chance-MSE variance-inflation z-scores!)
  3. **Exact non-parametric permutation test:** $p_{\text{perm}} = \frac{1 + \sum \mathbf{1}[m_k \le \text{st}]}{51} < 0.05$ AND `st < perm_min`
  4. **Explicit null contrast:** report `gain_over_step0` & `gain_over_byp1`; all `0M/step0/RowShuffle` nulls MUST fail `airtight_pass`.
- **5 Core Nodes (20 directed pairs × `{C1a, C2}` × `{Ridge, Procrustes}`):** `Feynman v2 (split=1)`, `Qwen3-30B-A3B`, `English 1000M`, `Proteins 1000M (cooled β* on C1a / β=1.0 on C2)`, `Pythia-410M (step143k circuit_slice)`.
- **Optional 6th Pure-Audio Node (`--include-musicgen`, +25 min):** `FrozenMusicgenAttnSlice` on `facebook/musicgen-medium` (`48L, d=1536, 24H`), deleting text/audio encoders + `fc1/fc2` + `encoder_attn`, explicitly fixing `transformers 5.27.1`'s `inputs_embeds` `seq_len=1` positional bug via direct `embed_positions.weights[:T]` indexing, probed on synthetic 4-codebook repeating audio tokens (zero text!).

---

## 4. Exp 17B — The Working von Neumann Language Machine (`CPU × ROM` Compositional Hot-Swapping)

**Code modules:** `lib/exp17b_von_neumann.py`, `experiments/exp17b_von_neumann.py`, `run_exp17b_{aws,colab}.py`, `tests/test_exp17b.py`.

### 17B.0 — Zero-Copy Streaming Loader & Verified VRAM Budget
- **`load_carved_causal_lm_streaming`:** Instantiates `AutoModelForCausalLM` on `meta` device, uses `_SafetensorsCheckpoint` + `_load_single_layer(..., zero_mlp=(li in strip_set))` to replace stripped MoE layers with `_ZeroMLP(return_tuple=False)` **before reading disk tensors**, explicitly passes **`needed_prefixes=["lm_head."]`** (fixing untied `lm_head` omission!), forces **`config.output_router_logits = False`** (preventing `load_balancing_loss_func` crash), pins `_experts_implementation = "grouped_mm"`, and reconstructs `rotary_emb` strictly in `fp32`.
- **Verified `Qwen3-30B-A3B` (`48L, H=2048, head_dim=128, 128E, 61.06 GB` bf16) Carving VRAM (`~2.9 GB` non-weight overhead via bottom-shell `no_grad` + upper-shell `use_reentrant=False` grad checkpointing):**
  - `K=0 (Intact)`: `61.06 GB` (`Colab G4 96GB` / `A100 80GB` — 1 single pass for ceiling + teacher cache!)
  - `K=8 (L20..27)`: `51.40 GB` (`-4.83B`, `G4/A100`) · `K=16 (L16..31)`: `41.73 GB` (`-9.67B`, `G4/A100`)
  - **`K=24 (L12..35)`**: **`32.06 GB`** (`-14.50B`, peak `~35.0 GB` → **`1× AWS L40S 48GB`**)
  - **`K=32 (L8..39)`**: **`22.39 GB`** (`-19.34B`, peak `~25.3 GB` → **`1× AWS L40S 48GB`**)
  - **`K=40 (L4..43)`**: **`12.72 GB`** (`-24.17B`, peak `~15.6 GB` → **`1× L40S / L4`**)
- **`Qwen2.5-7B` (`28L, H=3584`):** Intact `15.23 GB`, `K=8 (L10..17)` `11.97 GB`, `K=12 (L8..19)` `10.34 GB`.

### Stage 0B (~25 GPU-min GO/NO-GO Gate) — 100% Task-Agnostic Distillation Calibration & Carving Curve
- **Zero Symbolic Prompts in Calibration:** Pre-cache Intact teacher targets ONCE on `256` WikiText-2 passages (`id 0..255`, `T=256`, strictly disjoint from `256..319` eval): exact **tail-preserving top-128 sparse KL** (`topk_ids` in `int32` for `V=151,936 > 65,535`, `topk_logprobs` & `tail_prob` in `fp16` → **`50.2 MB`**) + lazy per-`K` exit hidden states + 48L `Qwen3-30B-A3B` English induction probe.
- **Composite `fp32` Loss (with `logits_to_keep`/micro-batching + `fp32` master AdamW):**
  $$\mathcal{L}_{\text{cal}} = \mathcal{L}_{\text{KL}}^{\text{top-128}} + 0.2\,\mathcal{L}_{\text{CE}}^{\text{WT2}} + 1.0\,\Big[(1 - \cos(h_{\text{end}}^S, h_{\text{end}}^T)) + (\log\text{RMS}(h_{\text{end}}^S) - \log\text{RMS}(h_{\text{end}}^T))^2\Big]$$
  training ONLY `ResidualBiasMLP` + carved/boundary RMSNorms (`0.0005%–0.0012%` params; secondary ablation `StrictlyLinearBridgeMLP r=16`, `0.0056%–0.013%`). Frozen core verified via `_param_sha256`.
- **Stage-0B Clean Benchmark Suite (fixing all Exp 15C tokenizer/leak traps):**
  - *Mandatory hygiene:* Base checkpoints only; consistent per-tokenizer BOS; right- & newline-boundary BPE verifier intersected across tokenizers; full multi-token teacher-forced Trivia grading (fixing `" Hg" == " H"` collision!); demo symbols drawn **strictly disjoint** from `ctx_indices` (killing `20% → 33.3%` process-of-elimination leak!).
  - *ROM (must drop):* Held-out `WikiText-2 PPL`, `CURATED_ROM_TRIVIA_100`, `STEM_MCQ_60`.
  - *CPU (must hold):* `assoc_copy`, `sub_cipher`, **`two_hop_syllogism`**, `in_context_contradiction`, **`mquake_context_2hop`** (+ real `hotpot_qa` single-token bridge subset on GPU), and **`babilong_2hop`** (`400–600` tokens held-out WikiText-2 haystack).
- **Frozen Stage-0B GO/NO-GO Gate:**
  - *VOID Check:* Intact `Trivia >= 50%`, `assoc_copy >= 50%`, finite PPL `< 100`.
  - *Gate 0B-1 (`Qwen2.5-7B K=8`):* `two_hop >= Intact - 5 pp` (fixing Exp 15C's `0.0%` collapse!), `assoc_copy/sub_cipher >= 85%`, `contradiction >= 80%`, prose 2-hop `>= 85%` of Intact.
  - *Gate 0B-2 (`Qwen3-30B-A3B` Carving Curve `K ∈ {0, 8, 16, 24, 32, 40}`):* Exists `K* >= 16` (`>= 9.67B` MoE deleted!) retaining **`>= 80%` Intact CPU mean** (`two_hop >= Intact - 5 pp`, `RowShuffle(Attn) < 25%`) while dropping **`CURATED_ROM_TRIVIA_100` by `>= 50%`** (`PPL >= 2×`). Auto-selects largest passing `K*` (preferring `24/32`).
  - *If Stage 0B FAILS:* Cleanly report the exact **BPE Outer-Shell Depth-Carving Phase Boundary** and stop (Rule 6) — zero wasted hours.

### Full 17B (Gated on Stage-0B PASS) — Compositional Dual-Cartridge von Neumann Machine
- **Strict 5-Way Disjoint BPE-Clean Entity Partition (`1,692` tokens):** `cal (96)`, `eval (96)`, `E1 (500)`, `E2 (500)`, `E3 (500)` scaling `N ∈ {50, 200, 500}` (`d_ff ∈ {128, 256, 512}`, `6–25 MB`).
- **`SparseGatedRomCartridge` inside `MultiCartridgeSlot`:** Zero-init `down_proj`, scalar trigger gate (`bias = -3.0`), bit-exact `unplug_all()` (`max_abs_logit_diff == 0.0`).
- **Crucial Depth Placement (Strictly BEFORE Top Induction Heads):** `L10..13` before `L14.H6/H0` on `Qwen2.5-7B` (+ explicit `early vs late vs staggered` depth ablation!); `L_start..min(L_start+7, L_ind_peak-1)` on `Qwen3-30B-A3B`.
- **Strictly Isolated Training (`Cartridge A` never sees World B; `Cartridge B` never sees World A):** `8` diverse phrasing templates (+ `2` held-out unseen eval templates + context-embedded distractor augmentation) + `"Entity: {s} :"` subject-binding CE + off-domain background silence regularizer (`1.0 KL + 0.1 L1_gate + 0.05 L2_delta` on `cal_wikitext + cal_pool`), using `logits_to_keep=1` + 2-pass KL grad accum.
- **4 Decisive Evals across `[None, A, B, A+B, A+B_shuffled, None_again]`:**
  1. Direct ROM recall (`>= 80%` seen, `>= 65%` unseen templates, `<= 5 pp` `A+B` cross-talk, gate selectivity audit).
  2. Bit-exact unplug amnesia (`unplug_max_abs_logit_diff == 0.0`, `cpu_forgetting == 0.0`, `SHA-256` lock).
  3. Hybrid 2-Hop (`ROM_A × Context CPU` AND `Context CPU × ROM_A`, latent zero-CoT + 1-step fetch-execute).
  4. **Cross-Cartridge Compositional 2-Hop (`ROM_A × ROM_B`, never jointly trained!)** across full 2×2 plug matrix (`None`, `A_only`, `B_only`, `A+B`, `A+B_shuffled`), both 1-step fetch-execute (`>= 65%` vs `0%` single/unplugged) and zero-CoT latent + logit-lens intermediate `E2` rank!
- **Rule-3 Hardest Baselines:** `Intact (K=0)` ceiling, **Matched-VRAM Dense + LoRA** (`Qwen3-4B-Base` `8.04 GB` + `Qwen2.5-7B Intact` `15.23 GB`, measuring multi-LoRA cross-talk, CPU drift, and un-deleted trivia leakage), and **In-Context RAG** at `N ∈ {50, 200, 500}` (measuring prompt tokens, `B=1` prefill `ms`, KV-cache `MB`, and accuracy).

---

## 5. Exp 17C — Zero-Text Test-Tone Gauge vs. *Plato's Key* & Cross-Architecture Cartridge Teleportation

**Code modules:** `lib/exp17c_gauge_teleport.py`, `experiments/exp17c_gauge_teleport.py`, `run_exp17c_aws.py`, `tests/test_exp17c.py`.

### Stage 0C (~25–30 GPU-min, Strict 1-Probe Gate)
1. **17C.1 Gauge Showdown (`Qwen2.5-7B L10..17 ↔ Llama-3.1-8B L12..19` & `Qwen2.5-7B ↔ Qwen3-30B-A3B L16..23`):**
   - Fit 4 gauges at midpoint (`split=4`): `R_test_tone` (`64 C1a + 64 C2` on `Attn-Only`), `R_platos_key_intact` (PopQA `2,000/500` + Repeated WikiText-2 on Intact), **`R_platos_key_attn_only_slice`** (slice MLPs muted), and **`R_platos_key_attn_only_full`** (`L0..L_mid` MLPs muted).
   - Measure **active-subspace-restricted** (`k ∈ {32, 64, 128, 256}`) Frobenius cosine + Grassmannian principal angles vs 20-draw Haar null (eliminating nullspace dilution!).
   - **`2×2` Functional Cross-Eval:** Evaluate all 4 gauges on BOTH `C1a/C2/P2` (`L=64`, `n_perm=50`) AND *Plato's Key* PopQA factual self-swap retention + WikiText-2 KL — cleanly deciding **Outcome A (Unified Gauge)**, **Outcome B (Orthogonal Dual-Manifold)**, or **Outcome C (ROM-Masking Asymmetry)** (win-win after VOID check!).
2. **17C.2 Gauge-Exact Rectangular Cartridge Teleportation (`3584 ↔ 2048` Bidirectional) vs. `Cross-LoRA` (`2508.05232`):**
   - **Exact Reconciled `fp64` Conjugation (`rel_L2_err = 1.40e-15` verified live!):**
     - Uses **isometric RMS scale** $s_{\text{iso}} = \|Y_c\|_F / \|X_c R\|_F$ (eliminating OLS $\rho^3$ SwiGLU attenuation!),
     - **Separate input & output-delta gauges** (`R_in` on pre-cartridge inputs at the exact injection site, `R_delta` on centered cartridge writes — Lesson 45!),
     - **Exact Pythagorean `inv_rms_A(h_B)`** incorporating $\|\mu_{A,\perp}\|_2^2$ and $d_A$ (fixing $\sqrt{d_B/d_A} = 0.7559$ dilution!),
     - **Folded source `gate_norm`/`mlp_norm` $\gamma_A$**, exact affine mean-shift biases $b_{\text{eff}}$, and tangent-only output pushforward (zero $\mu_B$ contamination!).
   - **Two Protocols:** Protocol 1 (100% task-blind full-package `(W_in, Cartridge, W_out)` via `C1a + C2 + C_iso(d=16)` test tones, 0 billiards data on B) + Protocol 2 (pure cartridge-only isolation onto fixed `Target Attn-Only` lens via 64 unlabeled trajectories, 0 labels & 0 grads on B).
   - **5-Arm Head-to-Head on `t1_billiards` (`L=64`):** `Target Attn-Only` vs `Test-Tone Teleported Cartridge (0 grads)` vs faithful `Cross-LoRA` (`2508.05232` raw-weight SVD, best $r \in \{64, 256, d_{\min}\}$) vs Haar `R_rand` control vs `5/50`-step few-shot calibration curve.
   - **2-Head Weight-Space Verification (`Feynman v2 ↔ ar_assoc_d512`):** Exact Grassmannian $\text{mean}\cos^2\theta$ of $\mathcal{K}, \mathcal{V}$ subspaces & $M_{QK}, M_{OV}$ conjugation under $R_{\text{TT}}$ vs 50-draw Haar null.
- **Frozen Stage-0C PASS / KILL:** Zero-shot teleported cartridge beats `Cross-LoRA` & `R_rand` by `>= 20%` rel MSE AND beats `Target Attn-Only` by `>= 10%` rel MSE (`gate selectivity > 5×`) + `Feynman ↔ AR` `z > +5σ` → unlocks **Full 17C** (`ContactHopperFault` closed-loop robotics teleportation + 3rd pair `Llama-3.1-8B ↔ Qwen3-30B-A3B`). Otherwise **KILL Full 17C** and publish 17C.1 Gauge Showdown + layer drift diagnostic + 2-head verification!

---

## 6. Two-Speed Execution Schedule, Hardware Allocation, & Gate-2 Verification

All cloud compute prioritizes **Free Colab Ultra (`3,459 CU`)** + **AWS `g6e.2xlarge` (L40S 48 GB, `fuelos`)** with zero Vast.ai spend, atomic stage checkpoints (`--resume`), and zero-leak `0`-instance teardown verification after every wave.

| Wave | Scope | Hardware Allocation | Est. GPU-Time | Wall-Clock | Gate / Decision |
|---|---|---|---:|---:|---|
| **Wave 0 (Local CPU)** | Implement `exp17_schema.py`, `exp17a`, `exp17b`, `exp17c`, `report_exp17.py` + run **37 Gate-2 CPU unit tests** (`22` in `17A` + `8` in `17B` + `7` in `17C`) | Local halo-cloud CPU (`0` GPU) | `0 min` | ~1–2 min test runtime | **100% Gate-2 CPU PASS** before touching any GPU |
| **Wave 1 (Stage-0 Kill/Go Gates — Parallel!)** | **Stage 0A** (17A mini-validation: 15 min) + **Stage 0B-1** (`Qwen2.5-7B`: 8 min) + **Stage 0B-2** (`Qwen3-30B-A3B` `K∈{0..40}` + teacher cache: 22 min) + **Stage 0C** (17C.1 Showdown + 17C.2 `t1_billiards` + `Feynman↔AR`: 27 min) | `1× Colab G4/A100` (0B-2) + `2× AWS L40S` (0A+0B-1, 0C) | **`~72 GPU-min`** | **`~27 min`** | **Hard GO/NO-GO Decision** on Full 17A / 17B / 17C |
| **Wave 2 (Full Phase V — Parallel!)** | **Full 17A** (all 5 physics closure modules: ~3.3–4.2 hr, +25m optional `MusicGen`) + **Full 17B** (if 0B PASS: `Qwen2.5-7B` + `Qwen3-30B K*` dual-cartridge `N∈{50,200,500}` + LoRA + RAG: ~2.7 hr) + **Full 17C** (if 0C PASS: `ContactHopperFault` teleport + 3rd pair: ~30 min) | `1× Colab G4/A100` + `2× AWS L40S` | **`~6.8–7.6 GPU-hrs`** | **`~3.0–3.5 hrs`** | Metal inspection + `report_exp17.py` + `RESULTS.md` + Gate-5 4-Model Clean-Context Panel |

### Mandatory Gate-2 CPU Invariants (37 Tests, Zero Network, `< 75s`)
- **`tests/test_exp17a.py` (22 tests):** Interleaved `GPTNeoX` QKV extraction; `Qwen3` `head_dim=128` + per-head `q_norm` & `OLMoE` full-width `q_norm` folding; QR vs dense `fp64` match (`<1e-12`); `Feynman v2 Φ = 1.000`, `Anti-Identity < 0.05`, `RowShuffle < 0.05`; post-`q_norm`/post-`RoPE` `fp32` SDPA `BetaScalingContext` non-degeneracy (`|Δ(β=10)| > 1e-3`, `β=1` exact `0.0`) across all 6 architectures; entropy-matched knockout; `ShuffledHaarLorenz63Task` pre-slice permutation & local-Frenet collapse (`0.16 → 0.99`); Nilpotent Volterra floor; `min_frac=0.0` Pythia slice recovery; Rung-1 SHA-256 frozen-attention lock; RRR optimality over `SVD(S)`; `Feynman v2 split=1` `byp2` seal; bounded metrics & `n_perm=50` true derangements; `FrozenMusicgenAttnSlice` pos-embed fix; `--dry` E2E + `report_exp17.py`.
- **`tests/test_exp17b.py` (8 tests):** Zero-copy spy verifying **0 `get_tensor` calls** on stripped MoE layers + `lm_head.weight` loaded + `output_router_logits=False` + exact `fp32` `inv_freq`; tail-preserving top-128 KL exactness with `int32` IDs `> 65535`; task-agnostic calibration core SHA-256 lock + `bf16` master-weight norm updates; 5-way right/newline-boundary BPE verifier + demo-disjoint context pools + full multi-token trivia grading (rejecting `" Hg" == " H"`); `SparseGatedRomCartridge` step-0 identity + bit-exact `MultiCartridgeSlot.unplug_all()` (`max_abs_logit_diff == 0.0`); isolated dual-cartridge training; LoRA/RAG smoke; `--dry` E2E + `--resume`.
- **`tests/test_exp17c.py` (7 tests):** Exact `< 1e-4` (`~1e-15` in `fp64`) algebraic invariance of `RMSNorm`-folded Pythagorean + `s_iso` cartridge teleportation on BOTH square (`64→64`) AND non-square (`64→96`, `96→64`) gauge-conjugated twins; regression test asserting naive unfolded `W R` fails (`> 0.1`); `Cross-LoRA` heterogeneous GQA SVD + matched-scale `R_rand`; nullspace-dilution-free active-subspace Grassmannian overlap (`rho_k > 0.999` vs full `< 0.45`); 3-mode midpoint extractor immutability; `Feynman ↔ AR` synthetic $\mathcal{K}/\mathcal{V}$ conjugation recovery (`z > +10σ`); `--dry` E2E + `--resume`.
