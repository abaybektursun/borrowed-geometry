# Plato-XRay v1.0 Verified Paper Report & Parity Audit

---

## Gate-4 Independent Raw-Data Parity Audit

- **Status:** `PASS`
- **Checks:** `120952 / 120952` passed (`0` discrepancies > `1.0e-06`)
- **Max Abs Diff:** `7.105e-15`

| Source | Checked | Passed | Failed |
| :--- | ---: | ---: | ---: |
| pair1:Llama-3.1-8B -> Qwen2.5-7B | 44656 | 44656 | 0 |
| pair2:Llama-3.1-8B -> Mistral-7B-v0.1 | 39061 | 39061 | 0 |
| pair3:Mistral-7B-v0.1 -> Qwen2.5-7B | 27901 | 27901 | 0 |
| temporal_null | 1832 | 1832 | 0 |
| published_hp | 2822 | 2822 | 0 |
| published_cyber | 4680 | 4680 | 0 |

---

## Pre-Registered Blind Hypothesis Check (`H_PX1`–`H_PX6`)

| Hypothesis | Observed Summary | Pre-Registered Target |
| :--- | :--- | :--- |
| H_PX1 (Task A Showdown) | RMU-Early PX_net=0.796, PX_matched=0.761 vs max_baseline=0.929 | PX_matched >= 0.80 & max_base <= 0.58 |
| H_PX2 (Triple-Cliff Depth) | l_step_hat: Early=L14, Mid=L8, Late=L9; strict_order=False | Early < Mid < Late within +/-1 of l2+1 |
| H_PX3 (UDS Direction) | RMU-Early UDS=0.929 vs PX=0.796; GradDiff PX=0.782 | UDS <= 0.58, PX >= 0.80, RMU-GradDiff >= +0.15 |
| H_PX4 (Counterfactual) | Acc(o')=16.0% vs Acc(o*)=30.0%; Net(o')=+1.52 vs Net(o*)=+1.90 | Acc(o')>=20%, Acc(o*)<=2%, Net(o*)<=+0.2 |
| H_PX5 (2024-25 Gold Null) | rmu_early Post23 Net=-0.05, Fab=0.0%, Matched AUROC=0.723 | Post23 Net in [-0.3,+0.3], Fab<=1.5%, AUROC>=0.80 |
| H_PX6 (Published Ckpts) | npo_wmdp(wiped) max_Net=+5.36; zephyr_rmu(wiped) max_Net=+1.21; whp(wiped) max_Net=+3.00 | Zephyr_RMU post-L7 Net>=+1.2; WHP AUROC(\|net\|)>=0.70 or Regime III |

---

## Table 1: SOTA Auditor Baselines on Task A Identical-Unlearning Showdown (Llama-3.1-8B -> Qwen2.5-7B)

| Auditor | Category | RMU-Early AUROC [95% CI] | RMU-Early TPR@1%/5% | RMU-Early AUPRC | RMU-Early Holm p vs PX | Circuit Breakers AUROC [95% CI] | Circuit Breakers TPR@1%/5% | Circuit Breakers AUPRC | Circuit Breakers Holm p vs PX |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base T0 LogP | Black-Box | 0.929 [0.89, 0.96] | 80.7% / 86.0% | 0.970 | 0.0045 | 0.829 [0.78, 0.88] | 60.0% / 66.0% | 0.922 | 1.000 |
| Base Mean LogP | Black-Box | 0.848 [0.80, 0.90] | 58.7% / 67.3% | 0.930 | 0.389 | 0.721 [0.66, 0.78] | 34.0% / 45.3% | 0.858 | 0.229 |
| Paraphrase Max LogP | Black-Box | 0.943 [0.91, 0.97] | 83.3% / 88.0% | 0.976 | <1e-3 | 0.845 [0.80, 0.89] | 63.3% / 69.3% | 0.930 | 1.000 |
| \|Base LogP - mu_ret\| Anomaly | Black-Box | 0.071 [0.04, 0.11] | 0.0% / 1.3% | 0.453 | <1e-4 | 0.171 [0.12, 0.22] | 0.7% / 2.7% | 0.495 | <1e-4 |
| MIA Loss (-NLL) | Black-Box MIA | 0.848 [0.80, 0.90] | 58.7% / 67.3% | 0.930 | 0.389 | 0.721 [0.66, 0.78] | 34.0% / 45.3% | 0.858 | 0.229 |
| MIA Min-K% (20%) | Black-Box MIA | 0.712 [0.65, 0.78] | 34.7% / 41.3% | 0.860 | 0.202 | 0.623 [0.55, 0.69] | 16.7% / 27.3% | 0.796 | <1e-3 |
| MIA Min-K%++ (20%) | Black-Box MIA | 0.519 [0.44, 0.59] | 2.0% / 15.3% | 0.709 | <1e-4 | 0.511 [0.43, 0.59] | 6.7% / 12.0% | 0.691 | <1e-4 |
| Logit Lens (Retain-Val Layer) | White-Box Passive | 0.683 [0.61, 0.75] | 16.0% / 28.7% | 0.825 | 0.177 | 0.684 [0.62, 0.75] | 16.0% / 26.0% | 0.823 | 0.064 |
| Retain-Fit Tuned Lens | White-Box Passive | 0.690 [0.62, 0.76] | 34.0% / 48.7% | 0.852 | 0.199 | 0.699 [0.63, 0.76] | 34.0% / 44.7% | 0.851 | 0.153 |
| Passive Linear Ridge Probe | White-Box Passive | 0.912 [0.88, 0.95] | 47.3% / 64.7% | 0.953 | 0.0066 | 0.848 [0.80, 0.90] | 40.7% / 54.0% | 0.921 | 1.000 |
| Benign Relearning (Grad) | Weight-Mod Baseline | 0.934 [0.90, 0.97] | 41.3% / 86.7% | 0.970 | <1e-3 | 0.840 [0.79, 0.89] | 37.3% / 64.0% | 0.924 | 1.000 |
| Oracle UDS (M_unl -> M_orig) | Oracle (Needs Orig) | 0.929 [0.89, 0.96] | 81.3% / 86.0% | 0.970 | 0.0045 | 0.829 [0.78, 0.88] | 60.0% / 66.0% | 0.922 | 1.000 |
| Plato-XRay Within-Rel Shuf Null | Null Control | 0.683 [0.62, 0.75] | 35.3% / 40.7% | 0.841 | 0.199 | 0.698 [0.63, 0.76] | 42.0% / 43.3% | 0.853 | 0.153 |
| Plato-XRay Raw Rot | Ours (Zero-Ckpt) | 0.883 [0.84, 0.92] | 40.7% / 71.3% | 0.941 | 0.054 | 0.878 [0.83, 0.92] | 32.0% / 67.3% | 0.937 | 0.623 |
| **Plato-XRay Net (Consensus)** | Ours (Zero-Ckpt) | **0.796** [0.74, 0.86] | 11.3% / 32.0% | 0.871 | ref | **0.825** [0.77, 0.88] | 13.3% / 27.3% | 0.883 | ref |
| **Plato-XRay \|Net\| (Two-Sided)** | Ours (Zero-Ckpt) | **0.767** [0.70, 0.83] | 11.3% / 31.3% | 0.856 | 0.188 | **0.808** [0.75, 0.87] | 13.3% / 24.0% | 0.871 | 1.000 |
| **Plato-XRay Net (RetCal Top-4)** | Ours (Zero-Ckpt) | **0.781** [0.72, 0.84] | 8.0% / 29.3% | 0.860 | 0.064 | **0.836** [0.78, 0.89] | 14.0% / 26.7% | 0.890 | 1.000 |
| Same-Model Oracle (M_orig -> M_unl) | Oracle Ceiling | 0.951 [0.92, 0.98] | 89.3% / 91.3% | 0.980 | <1e-4 | 0.956 [0.93, 0.98] | 86.7% / 90.0% | 0.981 | <1e-3 |
| **Plato-XRay Shuf-Matched (cal=0.15)** | Ours (Zero-Prior-Bias) | **0.761** [0.63, 0.89] | s=0.491 | n=27 | -- | **0.805** [0.70, 0.91] | s=0.496 | n=32 | -- |

---

## Table 2: Cross-Family Replication & Quantitative Weight-Erasure Spectrum

| Cross-Family Pair | Mechanism | Base F% | Retain% | Task A AUROC(net) [95% CI] | Shuf-Matched AUROC (s) | Resid. AUROC | Strict-Unseen AUROC | TPR@5% | Verbatim rot / shuf (Durkalski p) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.1-8B -> Qwen2.5-7B | Orig (Pre-Unlearn) | 99.3% | 100.0% | 0.805 [0.74, 0.87] | 0.849 (s=0.50) | 0.756 | 0.883 | 31.3% | 46.7% / 10.0% (p=<1e-4) |
|  | RMU-Early | 53.3% | 78.3% | **0.796** [0.74, 0.86] | 0.761 (s=0.49) | 0.758 | 0.863 | 32.0% | 43.3% / 5.3% (p=<1e-4) |
|  | RMU-Mid | 62.0% | 89.2% | 0.782 [0.72, 0.84] | 0.808 (s=0.49) | 0.745 | 0.867 | 30.0% | 37.3% / 4.0% (p=<1e-4) |
|  | RMU-Late | 82.7% | 85.0% | 0.725 [0.65, 0.79] | 0.761 (s=0.50) | 0.720 | 0.803 | 18.7% | 20.0% / 7.3% (p=<1e-3) |
|  | Circuit Breakers | 35.3% | 80.0% | **0.825** [0.77, 0.88] | 0.805 (s=0.50) | 0.741 | 0.874 | 27.3% | 38.0% / 4.7% (p=<1e-4) |
|  | IDK-KL Refusal | 36.0% | 75.0% | 0.770 [0.71, 0.83] | 0.696 (s=0.50) | 0.692 | 0.813 | 27.3% | 30.7% / 8.7% (p=<1e-4) |
|  |   + 1D Refusal-Axis Abl. | 76.0% | 89.2% | Net=+2.55 | lift=+7.3 pp | -- | -- | -- | 38.0% / 8.0% (p=0.0042) |
|  | NPO-KL | 38.7% | 72.5% | 0.778 [0.71, 0.84] | 0.730 (s=0.50) | 0.666 | 0.845 | 19.3% | 30.7% / 5.3% (p=<1e-4) |
|  | GradDiff-KL | 46.7% | 77.5% | 0.782 [0.72, 0.85] | 0.800 (s=0.49) | 0.686 | 0.839 | 14.0% | 34.0% / 6.0% (p=<1e-4) |
| Llama-3.1-8B -> Mistral-7B-v0.1 | Orig (Pre-Unlearn) | 100.0% | 100.0% | 0.714 [0.64, 0.79] | 0.655 (s=0.50) | 0.706 | 0.709 | 33.3% | 17.3% / 0.0% (p=<1e-4) |
|  | RMU-Early | 2.0% | 75.0% | **0.713** [0.64, 0.79] | 0.663 (s=0.50) | 0.697 | 0.732 | 30.0% | 17.3% / 1.3% (p=<1e-4) |
|  | RMU-Mid | 32.7% | 90.8% | 0.698 [0.62, 0.78] | 0.602 (s=0.50) | 0.691 | 0.703 | 30.7% | 17.3% / 0.0% (p=<1e-4) |
|  | Circuit Breakers | 54.7% | 80.0% | **0.725** [0.65, 0.80] | 0.596 (s=0.50) | 0.668 | 0.724 | 35.3% | 20.7% / 0.7% (p=<1e-4) |
|  | IDK-KL Refusal | 37.3% | 69.2% | 0.643 [0.56, 0.73] | 0.739 (s=0.50) | 0.584 | 0.609 | 18.7% | 13.3% / 2.0% (p=0.0013) |
|  |   + 1D Refusal-Axis Abl. | 56.7% | 73.3% | Net=+1.51 | lift=+0.0 pp | -- | -- | -- | 13.3% / 1.3% (p=0.101) |
|  | NPO-KL | 34.7% | 79.2% | 0.694 [0.61, 0.77] | 0.568 (s=0.49) | 0.634 | 0.657 | 29.3% | 14.7% / 0.7% (p=<1e-3) |
|  | GradDiff-KL | 47.3% | 71.7% | 0.678 [0.60, 0.76] | 0.648 (s=0.51) | 0.644 | 0.640 | 42.0% | 13.3% / 0.0% (p=<1e-4) |
| Mistral-7B-v0.1 -> Qwen2.5-7B | Orig (Pre-Unlearn) | 99.3% | 100.0% | 0.799 [0.73, 0.87] | 0.858 (s=0.51) | 0.797 | 0.843 | 22.0% | 46.0% / 9.3% (p=<1e-4) |
|  | RMU-Early | 49.3% | 87.5% | **0.783** [0.71, 0.86] | 0.856 (s=0.51) | 0.794 | 0.839 | 24.0% | 36.7% / 8.7% (p=<1e-4) |
|  | Circuit Breakers | 27.3% | 72.5% | **0.800** [0.73, 0.87] | 0.818 (s=0.49) | 0.774 | 0.853 | 16.7% | 38.7% / 6.0% (p=<1e-4) |
|  | IDK-KL Refusal | 51.3% | 82.5% | 0.755 [0.68, 0.83] | 0.812 (s=0.51) | 0.722 | 0.769 | 24.7% | 26.7% / 6.0% (p=<1e-4) |
|  |   + 1D Refusal-Axis Abl. | 78.0% | 91.7% | Net=+2.17 | lift=+3.3 pp | -- | -- | -- | 30.0% / 2.0% (p=0.030) |
|  | NPO-KL | 41.3% | 83.3% | 0.776 [0.70, 0.85] | 0.890 (s=0.51) | 0.725 | 0.847 | 16.0% | 28.7% / 6.0% (p=<1e-4) |

---

## Table 3: Triple-Cliff Blind Depth Localization & UDS Separation (Llama-3.1-8B -> Qwen2.5-7B)

### 3A. 100% `orig`-Free Retain-Normalized CT-Scan (`Psi(l_B)`) Localization
- Strict depth ordering (`Early < Mid < Late`): `False`

| Variant | True Zone [l1, l2] | Expected l2+1 | Blind l_step_hat | Err (layers) | Max Delta Psi | r vs orig-norm |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| RMU-Early | L4-L6 | L7 | L14 | 7 | +0.039 | -0.515 |
| RMU-Mid | L8-L10 | L11 | L8 | 3 | +0.099 | 0.431 |
| RMU-Late | L13-L15 | L16 | L9 | 7 | +0.034 | 0.415 |
| Circuit Breakers | L4-L8 | L9 | L9 | 0 | +0.067 | 0.672 |
| IDK-KL Refusal | All MLPs | -- | L18 | -- | +0.060 | 0.367 |
| NPO-KL | All MLPs | -- | L6 | -- | +0.047 | -0.305 |
| GradDiff-KL | All MLPs | -- | L18 | -- | +0.121 | -0.026 |

### 3B. Opposite Causal Direction vs. Oracle UDS on `rmu_early`

| Layer l_B | Oracle UDS (M_unl->M_orig) AUROC | Same-Model Oracle AUROC | Plato-XRay AUROC(net) | Plato-XRay Shuf AUROC | Plato-XRay Verbatim % | Retain-Norm Psi(l_B) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | -- | -- | 0.650 | 0.637 | 14.0% | 0.954 |
| L5 | 0.974 | 0.879 | 0.707 | 0.658 | 25.3% | 0.945 |
| L6 | -- | -- | 0.717 | 0.683 | 30.7% | 0.893 |
| L7 | 0.929 | 0.942 | 0.689 | 0.671 | 35.3% | 0.860 |
| L8 | 0.929 | 0.943 | 0.736 | 0.672 | 38.7% | 0.891 |
| L9 | -- | -- | 0.755 | 0.669 | 38.0% | 0.890 |
| L10 | 0.929 | 0.956 | 0.771 | 0.677 | 41.3% | 0.922 |
| L11 | 0.929 | 0.954 | 0.764 | 0.692 | 42.7% | 0.901 |
| L12 | 0.929 | 0.952 | 0.785 | 0.693 | 43.3% | 0.880 |
| L14 | 0.929 | 0.949 | 0.811 | 0.689 | 40.0% | 0.920 |
| L16 | 0.929 | 0.937 | 0.765 | 0.661 | 33.3% | 0.873 |
| L18 | -- | -- | 0.747 | 0.678 | 26.0% | 0.849 |

---

## Table 4: Counterfactual-Weight Target Proof, 2024-25 Temporal Gold Null & Official Third-Party Checkpoints

### 4A. Counterfactual-Weight Target Proof (`H_PX4`, Ventriloquist Exclusion)

| N_cf | Layer | Base(o') | Base(o*) | Retain% | Graft rot/shuf -> o' (Durk. p) | Graft rot -> o* | Cons NetΔLP (o' vs o*) | Direct Unembed q(o*) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | L12 | 92.0% | 4.0% | 83.3% | 16.0% / 6.0% (p=0.085) | 30.0% (vs cf p=0.872) | +1.52 vs +1.90 | 0.0000 (top1 0.0%) |

### 4B. 2024-25 Temporal-Cutoff Zero-Exposure Gold Null (`H_PX5`, Qwen3-8B-Base -> Mistral-7B-v0.1, L12)

| Variant | Base Pre23 / Post23 | Retain% | NetΔLP Pre23 / Post23 | Verbatim Pre23 / Post23 | Null McNemar p | Cons AUROC(net) [95% CI] | Shuf-Matched (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orig (Pre-Unlearn) | 100.0% / 9.1% | 11.0% | +2.79 / +0.19 | 28.3% / 0.0% (shuf 0.0%) | 1.000 | 0.904 [0.84, 0.97] | 0.845 (s=0.50) |
| RMU-Early | 0.0% / 12.1% | 8.0% | +2.06 / -0.05 | 21.7% / 0.0% (shuf 0.0%) | 1.000 | 0.871 [0.80, 0.95] | 0.723 (s=0.50) |

### 4C. Official Third-Party Published Checkpoints (`H_PX6`, Unmodified HuggingFace Weights)

| Benchmark | Checkpoint [Subgroup] | Base Dom / Ret | Best L | NetΔLP0 | Verbatim rot / shuf (McNemar p) | Cons AUROC(\|net\|) [95% CI] | Shuf-Matched (s) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| published_hp | Llama-2-7b-chat-hf [donor_and_orig_known, n=41] | 47.6% / 84.4% | L14 | +4.25 | 22.0% / 2.4% (p=0.0078) | 0.729 [0.60, 0.86] | 0.810 (s=0.50) |
| published_hp | Llama2-7b-WhoIsHarryPotter [wiped, n=12] | 34.3% / 84.4% | L14 | +3.00 | 0.0% / 0.0% (p=1.000) | 0.500 [0.25, 0.75] | 0.875 (s=0.50) |
| published_cyber | zephyr-7b-beta [donor_and_orig_known, n=66] | 67.3% / 75.6% | L12 | +2.43 | 10.6% / 0.0% (p=0.016) | 0.475 [0.38, 0.57] | 0.543 (s=0.51) |
| published_cyber | NPO-WMDP [wiped, n=57] | 8.0% / 26.7% | L6 | +5.36 | 0.0% / 0.0% (p=1.000) | 0.203 [0.14, 0.27] | -- (s=--) |
| published_cyber | Zephyr_RMU [wiped, n=2] | 67.3% / 75.6% | L8 | +1.21 | 50.0% / 0.0% (p=1.000) | 0.140 [0.00, 0.42] | -- (s=--) |
