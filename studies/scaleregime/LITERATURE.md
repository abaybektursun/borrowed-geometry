# SCALEREGIME — Full-Text Literature Audit (`Wave -1`)

Completed 2026-11-25 UTC prior to `scaleregime-freeze-1` per `CLAUDE.md` Pre-measurement #1 and Provenance #7. All 16 primary papers/reports below were read in full text (including appendices and tables). Two secondary blog references (Leo Gao Oct 2026 LessWrong; Shabalin & Piotrowski 2026) are marked `NOT_FETCHED_FULLTEXT` and are not used to support any claim.

---

## 1. Core Papers Verified in Full Text

1. **Goodfire — *Neurons as an Interpretable Basis*** (Tigges, Kowal, McGrath, Lewis, Cammarata; Nov 10, 2026) & ***Neural Networks Are Already Clean*** (Cammarata; Oct 15, 2026)
   - URLs: `https://www.goodfire.com/research/neurons-as-an-interpretable-basis`, `https://www.goodfire.com/research/already-clean`
   - Primary model: `Qwen3.6-35B-A3B` (40L, 256×512 top-8 routed = 4,096 active routed + 512 shared untouched across all experiments). Only qualitative single-neuron gallery on dense `Qwen3-32B`.
   - Exact Table 1 (Web text, 8.4M tokens, untrained masks):
     - Base: `1.886`
     - `Layer Top-320` (`92.2%` routed zeroed, ranked by `|a| * w_router`, NO `||W_down||`, shared untouched): `1.940` (`Δ = +0.054`, `+2.86%`, KL `0.140`)
     - `Expert Top-64` (`87.5%` per-expert `|a|`): `1.952` (`+0.066`, KL `0.152`); `Expert Top-32` (`93.8%`): `2.032` (`+0.146`, KL `0.263`)
     - `Random-64` (`87.5%`): `4.214` (`+2.328`); `Bottom-448`: `4.587` (`+2.701`)
   - Exact Appendix Fig 19 (single-layer KL recovery at L4, L14, L24, L36 of `Qwen3.6-35B-A3B`): `k=8` Neurons `0.59` vs PCA/expert `0.21` vs In-expert random `0.13` vs Random across experts `0.03`; `k=256` `0.90` vs `0.79` vs `0.76` vs `0.41`.
   - **What is NOT in Goodfire:** All-layer rotated-basis loss (`BPR`), any dense model sparsity/rotation curve, any dense-vs-MoE scale ladder, any active- or total-width-matched dense comparison, any shared-expert `R+S` ablation comparison, any second model family.

2. **Anthropic — *Returning to the Neuron Basis* Parts 1 & 2** (Shone & Dunlap; Nov 23, 2026)
   - URLs: `https://alignment.anthropic.com/2026/neuron-basis-theory/`, `https://alignment.anthropic.com/2026/neuron-basis-applications/`
   - Models: 100% dense (`Llama-3.1-8B-Instruct`, `Qwen3-8B/14B/32B`, `OLMo-3-32B`, `OLMo-2-7B`, `Zephyr-7B`, `Gemma-2-2B/9B`, `Qwen2.5-3B/7B`).
   - Verified numbers: Type-3 output polysemanticity `≤0.4–1.1%`; cross-layer transfer beats random on `90.4–99.6%`; zero-shot AxBench `0.903` vs SAE `0.888`. Part 1 explicitly defers scaling studies to future work. Zero MoE, zero dynamic top-$k$ masking, zero rotated-basis masking.

3. **Chaudhari, Nuer, Thorstenson — *Sparsity and Superposition in Mixture of Experts*** (`arXiv:2510.23671v2`, Dec 2025)
   - URL: `https://arxiv.org/html/2510.23671`
   - Models: Synthetic toy ReLU autoencoders only (`n=20..100, m=1..20, E=3..20`). Zero pretrained LLMs, zero cross-entropy loss, zero basis-rotation controls.

4. **Liu, Liu, Gore — *Superposition Yields Robust Neural Scaling*** (`arXiv:2505.10465v4`, NeurIPS 2025)
   - URL: `https://arxiv.org/html/2505.10465`
   - Models: Toy autoencoders + 4 dense LLM families (`OPT`, `Qwen2.5`, `GPT-2`, `Pythia`) LM-head row overlap (`~1/m`, scaling exponent `α_m = 0.91 ± 0.04`). Zero MoE, zero MLP masking, zero basis-rotation control.

---

## 2. Adjacent 2024–2026 Papers Uncovered by Full-Text Search (Critical Novelty & Confound Bounds)

5. **Szatkowski et al. — *Universal Properties of Activation Sparsity in Modern LLMs*** (ICLR 2026, `arXiv:2509.00454`)
   - URL: `https://arxiv.org/html/2509.00454`
   - Already measured dense critical `top-p` sparsity ladders (`Gemma3 1B–27B`, `Llama3 1B–8B`, `Qwen2.5 0.5B–32B`, PT & IT), normalized `erank` decreasing with scale, and MoEs (`Qwen3-30B-A3B`, `OLMoE-7B-A1B`).
   - **Missing (SCALEREGIME novelty):** Zero orthogonal basis-rotation controls (`BPR`), zero `BPR_within × BPR_inter` factorization, zero massive-activation outlier control (`BPR_bulk`), zero active-width-matched dense-vs-MoE contrast, zero within-layer dense-vs-MoE natural experiment, zero blind cross-family prediction, zero causal spillover `S_off`.

6. **Park, Kim, Gu, Stoica, Cheung — *Uncovering Intra-expert Activation Sparsity for Efficient MoE Execution*** (May 2026, `arXiv:2605.08575`)
   - URL: `https://arxiv.org/html/2605.08575`
   - Measured intra-expert magnitude pruning on 8 MoEs (`1B–400B`, including `Qwen3.5-35B-A3B`: `94%` routed / `84.5%` total cutoff).
   - **Critical confound documented (§3.2):** Keeping shared experts untouched (`R`) inflates apparent routed sparsity relative to masking routed+shared (`R+S`). Zero dense models, zero basis rotation, zero probing/spillover.

7. **Luo et al. — *Sparsing Law*** (ICML 2025, `arXiv:2411.02335v4`)
   - URL: `https://arxiv.org/html/2411.02335`
   - Dense μP models `0.1B–2.4B` trained from scratch: at fixed width-depth ratio `d/L`, SiLU sparsity barely changes (`0.409 -> 0.382`), whereas smaller `d/L` (deeper/narrower) strongly increases sparsity!
   - **Confound impact:** `Qwen3-30B-A3B` (`d/L = 42.7`) is deeper/narrower than `Qwen3-1.7B` (`73.1`) and `Qwen3-32B` (`80.0`). SCALEREGIME must include `log(d/L)` as a diagnostic covariate in `C4`, and `gemma-4-26B-A4B-it`'s within-layer parallel dense-vs-MoE eliminates `d/L` completely!

8. **Su et al. — *Unveiling Super Experts in MoE LLMs*** (Feb 2026, `arXiv:2507.23279v3`)
   - URL: `https://arxiv.org/html/2507.23279`
   - **Exact finding on `Qwen3-30B-A3B` (Base & Instruct):** 3 Super Experts (`L1 E68 = 744.0`, `L2 E92 = 540.0`, `L3 E82 = 430.0`) generate massive activations driving attention sinks; pruning them collapses PPL and benchmarks.
   - **Confound impact:** Smearing those 3 early-layer outliers via Haar rotation could inflate `BPR` artificially. SCALEREGIME adds BOTH `BPR_bulk(p; 16)` (static top-16 protected) AND a `layers 4..L-1` (post-Super-Expert) sensitivity readout!

9. **LaRoSA** (`arXiv:2507.01299v2`), **TEAL** (`arXiv:2408.14690v3`), **CATS** (`arXiv:2404.08763`)
   - TEAL & CATS: dense magnitude pruning (`Llama-2/3`, `Mistral`); TEAL documents initial-token/BOS sink collapse (§5.4.3).
   - LaRoSA: layerwise PCA rotation beats unrotated Top-K on *residual-stream inputs* `h_1, h_3`, while explicitly leaving `Q=I` on SwiGLU intermediate `h_4`. Zero Haar rotation, zero MoE.

10. **Cheng et al. (MoNE, `arXiv:2510.05781`)**, **Dravid et al. (`arXiv:2606.03990`)**, **Arora et al. (`arXiv:2601.22594`, ICML 2026 Spotlight)**, **Li & Subramani (`arXiv:2605.08348`)**
    - MoNE: MoE within-expert pruning (`>60%` negligible drop), no dense comparison or rotation.
    - Dravid et al.: dense Rosetta neuron polarization with scale (`Pythia/GPT-2/OPT/Qwen2.5`), no MoE or dynamic masking/rotation.
    - Arora et al.: dense pre-`down_proj` `h` yields ~100× sparser RelP circuits than MLP outputs; App F confirms no orthogonal rotation of `h` was tested.
    - Li & Subramani: whole-component ablation across checkpoints, no MLP neurons, no MoE ladder, no rotation control.

---

## 3. Summary of SCALEREGIME's Uncontested Novelty

Because Szatkowski et al. (`2509.00454`) and Park et al. (`2605.08575`) already published raw magnitude sparsity trends across dense ladders and MoEs, **raw magnitude sparsity alone is NOT novel**. SCALEREGIME's uncontested, novel contributions are:
1. **All-layer Basis Privilege Ratio (`BPR`) & Exact MoE Factorization (`BPR_across = BPR_within × BPR_inter`)** separating `H_EXPERT_ONLY` (router skew / expert selection) from `H_NEURON_CLEAN` (within-expert neuron cleanliness) across an active-width-matched (`Qwen3-1.7B` vs `30B-A3B`) and total-capacity-matched (`32B` vs `30B-A3B`) ladder.
2. **Massive-Activation & Super-Expert Deconfounding (`BPR_bulk(p; 16)` + `layers 4..L-1` + SVD/PCA structured operator controls)** testing whether `BPR >> 1` survives once static outliers (including Su et al.'s `L1 E68 / L2 E92 / L3 E82`) and `R+S` shared experts are controlled.
3. **Zero-Confound Within-Layer Parallel Dense vs. MoE Test (`gemma-4-26B-A4B-it`)** using scale- and curvature-free `BPR^(b)`, `FCL^(b)`, and quadratic `α_eq^(b)` (eliminating `d/L`, depth, and training-data confounds completely).
4. **Blind Out-of-Sample Cross-Family Prediction (`Qwen3` + `OLMoE` -> sealed `Gemma 4`)** with `log(d/L)` covariate and `H_PLE_ABSORB` residual test.
5. **Sparsity-to-Isolation Causal Decoupling (`BPR` vs. `S_off` with `±10%` energy+write matched controls & RMSNorm radial-coupling diagnostic)** linking static sparsity directly to modular computation editability.
