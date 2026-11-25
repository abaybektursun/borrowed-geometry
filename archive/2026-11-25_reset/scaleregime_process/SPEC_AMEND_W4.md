# SCALEREGIME — Wave 4 Exploratory Amendment (`SPEC_AMEND_W4`)

- **Status:** Dated exploratory mini-freeze (`2026-11-25 UTC`), strictly separate from frozen confirmatory `SPEC.md` (`scaleregime-freeze-1`). Never modifies any frozen Wave 1–3 threshold, arm, or sealed `Gemma 4` prediction rule.
- **Runner:** `studies/scaleregime/run_w4_adaptive.py` (22 arms per model, 128 `confirm` windows, 10,000-draw paired bootstrap CIs, exact gates `G_IDENT`, `G_POS_I1`, `G_ORTHO`, `G_BUDGET_W4B`, `G_SAMPLES`).
- **Motivation:** Wave 0 and Wave 1 confirmed two unexpected laws across both dense (`0.6B–14B`) and MoE (`OLMoE`, `30B-A3B`, `35B-A3B`) models:
  1. **Law 2 (Middle-Layer Anti-Privilege):** `BPR_mid` is strictly below `min(BPR_early, BPR_late)` on every tested model (`FPR_mid < 0.45`, dropping to `BPR_mid = 0.88–1.07` on `30B-A3B` and `0.41` on `35B-A3B`), while early/late bands exhibit extreme basis privilege (`BPR = 4–110×`, occasionally negative native `ΔNLL`).
  2. **Law 3 (Angular-vs-Radial Perturbation Dominance):** Pure radial shrinkage (`isotropic_shrink_matched`) causes `1.4×–3.0×` less loss than native magnitude masking at matched $\|\delta h\|_2^2$ across `Qwen3` dense (`1.7B–14B`) and `35B-A3B`, and matches `rand_energy_matched` to `~1e-4` nats.

---

## Experiment W4-A — Angular-vs-Radial Causal Dissection of `BPR_mid < 1.0`

**Mechanism tested:** Under `rot_within` (`Q^T M_{0.90} Q h = (1 - \eta_{\text{Gauss}}) h + \varepsilon_\perp`), expected output preserves the exact direction of $W_{\text{down}} h$ (radial shrinkage absorbed by downstream RMSNorm) while perpendicular isotropic noise dilutes through $W_{\text{down}}$. Native magnitude masking in polysemantic middle layers zeroes the distributed low-magnitude tail while leaving high-magnitude neurons untouched, creating coherent **angular distortion** that RMSNorm cannot cancel.

**Four matched arms per depth band (`early`, `mid`, `late`, exact thirds) at `p = 0.90`:**
1. `band_{b}_native_p0.90`: standard 90% native magnitude masking.
2. `band_{b}_rot_within_p0.90`: 90% `Q_{2\Pi}` rotated masking.
3. `band_{b}_iso_shrink_p0.90`: pure radial shrinkage at identical $\|\delta h\|_2^2$ (`write_cos_sim = 1.0000`, zero angular distortion).
4. `band_{b}_rescaled_native_p0.90`: norm-rescaled native masking $\tilde{h} = \frac{\|h\|_2}{\max(\|Mh\|_2, 10^{-8})} Mh$ (zero activation radial shrinkage, 100% native angular distortion).

**Pre-registered falsifiable predictions (`W4-A`):**
1. **`P_W4A_RADIAL`:** On `Qwen3` middle bands, `band_mid_iso_shrink_p0.90` causes strictly less loss than `band_mid_native_p0.90` (ratio `< 0.75`, upper 95% CI `< 1.0`).
2. **`P_W4A_ANGULAR`:** Removing activation radial shrinkage from native masking (`band_mid_rescaled_native_p0.90`) does **not** eliminate the middle-layer penalty (retaining `>= 70%` of native loss, or worsening it via amplified directional bias), proving angular distortion—not radial shrinkage—drives `band_mid` loss.
3. **`P_W4A_GEMMA_NORM`:** On `Gemma 4` (which applies `post_feedforward_layernorm` after every MLP/MoE write), `band_{b}_iso_shrink_p0.90` yields near-zero loss (`|ΔNLL| < 1e-3` nats) because post-FFN RMSNorm is strictly scale-invariant (`RMSNorm(c y) = RMSNorm(y)`).

---

## Experiment W4-B — Zero-Training Depth-Adaptive Sparsity at Exact Matched 90.0% Global Budget

**Hypothesis:** Reallocating the **exact same global 90.0% pruned-neuron budget** (`kept_neuron_frac_diff == 0.0`, enforced via Hamilton apportionment and `G_BUDGET_W4B < 1e-4`) away from high-privilege early/late layers (`p = 0.93–0.96`) toward low-privilege middle layers (`p = 0.78–0.84`) slashes masked NLL loss with zero training, zero fine-tuning, and zero extra active FLOPs.

**Six arms at exact matched global `p_mean = 0.9000`:**
1. `native_uniform_p0.90`: uniform `p = 0.90` baseline.
2. `adaptive_mild_93_84_93`: early `0.93`, mid `0.84`, late `0.93`.
3. `adaptive_strong_95_80_95`: early `0.95`, mid `0.80`, late `0.95`.
4. `adaptive_bell_96_78_96`: smooth cosine schedule peaking at early/late (`0.96`) and dipping in mid (`0.78`).
5. `adaptive_reversed_80_95_80`: **Negative control** (opposite of Law 2: prune middle band harder at `0.95`, protect early/late at `0.80`).
6. `adaptive_rescaled_strong_95_80_95`: `adaptive_strong_95_80_95` plus middle-band norm rescaling.

**Pre-registered falsifiable predictions (`W4-B`):**
1. **`P_W4B_WIN`:** At least one Law-2-aligned schedule (`mild`, `strong`, or `bell`) reduces `ΔNLL` by **`>= 20%`** relative to uniform `p = 0.90` (lower 95% CI `> 10%`) at identical active neuron count (`G_BUDGET_W4B = PASS`) across BOTH Dense (`Qwen3-4B`, `14B`, `32B`) and MoE (`OLMoE`, `Qwen3-30B-A3B`) AND sealed `Gemma 4`.
2. **`P_W4B_NEGCTRL`:** The reversed schedule (`adaptive_reversed_80_95_80`) is strictly WORSE than uniform `p = 0.90` (`ΔNLL_reversed > ΔNLL_uniform`, lower 95% CI `> 0`) on every tested model.
