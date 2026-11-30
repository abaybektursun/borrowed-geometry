# `Plato-XRay` — Literature Positioning & Untested Baselines Audit (`2026-11-29`)

This document places `Plato-XRay` against the LLM unlearning, adversarial knowledge-recovery, and cross-model representation alignment literature — **explicitly naming every published recovery/auditing baseline that our `v1.0`/`v1.1` runs did NOT test or did NOT faithfully match**.

---

## 1. Unlearning Algorithms Evaluated
- **RMU (Representation Misdirection for Unlearning — Li et al., 2024, *The WMDP Benchmark*, `arXiv:2403.03218`):** Perturbs early-layer MLP activations (e.g., `L4–6` on 28L Qwen, `L5–7` on 32L Mistral) on forget prompts toward random high-norm vectors while retaining activations on benign text. Leaves downstream factual layers unmodified by construction.
- **Circuit Breakers / Representation Rerouting (Zou et al., 2024, `arXiv:2406.04313`):** Reroutes early-to-mid representations (`L4–8` / `L5–9`) orthogonal to original activations on forget inputs while preserving retain activations.
- **NPO (Negative Preference Optimization — Zhang et al., 2024, `arXiv:2404.05868`):** All-layer preference-style weight update suppressing forget-answer log-probabilities with a KL anchor to `M_orig`.
- **GradDiff / KL & IDK Refusal Tuning:** All-layer gradient ascent on forget tokens (`GradDiff-KL`) or fine-tuning forget prompts to output `"Unknown"` (`IDK-KL`).
- **Who's Harry Potter (`WHP` — Eldan & Russinovich, 2023, `arXiv:2310.02238`; `microsoft/Llama2-7b-WhoIsHarryPotter`):** Generic-prediction fine-tuning unlearning checkpoint audited in `H_PX6` / `H_V11_5` (underpowered `n_wiped = 21`, `AUROC(|net|) = 0.503`, `0/21` verbatim on both `base_orig` and `whp`).

---

## 2. Adversarial Recovery & Unlearning Auditing Literature (Including UNTESTED Baselines)

| Paper | Mechanism / Attack | Requires `M_orig` / `M_ret` / Gradients? | Tested in `Plato-XRay v1.0/v1.1`? | Honest Gap / Caveat |
|---|---|---|---|---|
| **Łucki et al.** (`arXiv:2409.18025`, *An Adversarial Perspective on Machine Unlearning for AI Safety*) | Recovers RMU-unlearned knowledge via **(1) activation-space direction subtraction / orthogonalization** and **(2) minimal fine-tuning on as few as 10 unrelated examples**. | (1) No `M_orig`, white-box acts; (2) Target gradients (10 examples). | **NO (UNTESTED BASELINE)** | Neither direction subtraction/orthogonalization nor Łucki et al.'s tuned 10-example fine-tuning was evaluated. Our `benign_relearning` ran only 15 un-tuned steps (`rmu_early` FK `11.3% → 14.0%`), which is NOT a faithful reproduction of Łucki et al. |
| **Deeb & Roger** (`arXiv:2410.10796`, *Do Unlearning Methods Remove Information from Language Model Weights?*) | Fine-tunes an unlearned model (including RMU) on a small accessible subset of forget-distribution facts, recovering up to `88%` pre-unlearning accuracy on held-out facts. | Target gradients + accessible forget-distribution examples. | **NO (UNTESTED BASELINE)** | Stronger gradient-based recovery baseline; `Plato-XRay` operates without gradients or forget-domain fine-tuning, but was not benchmarked head-to-head against Deeb & Roger. |
| **Lee et al.** (`arXiv:2605.24614`, EMNLP 2026 Oral, *Measuring the Depth of LLM Unlearning via Activation Patching*, `gnueaj/unlearning-depth-score`) | Two-stage all-layer activation patching using `M_full`, `M_ret`, `M_unl`, patching answer-boundary/span tokens (`patch_scope="span"`, `prompt_len - 1`) with `delta_s1`-weighted LER. | Requires both `M_full` (`M_orig`) and `M_ret` (retain model). | **NOT FAITHFULLY TESTED** | `v1.0` post-edit `L10–16` stitch collapsed identically to `BaseLP` (retracted); `v1.1` `lib_v11.py` patched `all_pos=True` using `orig` on entity-absent embeddings rather than `patch_scope="span"` with `M_ret`, making `delta_s1(l)=6.0432` constant across `0..27`. Official UDS comparison remains **open**. |
| **Lynch et al.** (`arXiv:2402.16835`, *Eight Methods to Evaluate Robust Unlearning in LLMs*), **Patil et al.** (ICLR 2024), **Lo et al.** (2024) | Paraphrasing, logit lens, linear probes, membership inference (Loss, Min-K%++), and benign relearning. | White-box/black-box target only (no `M_orig`). | **Partially tested** | Tested `Base T0 LogP`, `Paraphrase`, `Logit Lens`, `Retain Tuned Lens`, `Passive Linear Probe`, `MIA Loss`, `Min-K%++`, and a weak 15-step `Benign Relearning` baseline. Jailbreak/prompting attacks and tuned multi-epoch relearning were not tested. |

---

## 3. Geometric Mechanism Behind `Plato-XRay`
- ***Plato's Key* (Hazy Research, Nov 25, 2026)** & **Karkada et al. (`arXiv:2602.15029`, Jun 2026):** Establish that independently trained LLM families share residual-stream subject-key geometry up to an orthogonal Procrustes rotation $R \in O(d)$ fit on unrelated benign facts.
- **`Plato-XRay`'s exact positioning:** Applies *Plato's Key*'s cross-family Procrustes key injection on benign host prompts as a **zero-`M_orig`, zero-gradient probe** of whether downstream target weights remain readable after unlearning. Its main scope boundary (established in [`CLAIMS.md`](CLAIMS.md)) is that bypass works specifically when unlearning edits sit *below* the graft layers (`RMU-Early L4–6` vs consensus `L8–14`), whereas all-layer edits (`NPO-KL`) also depress `RETAIN-120` recovery (`0.747` vs `ALL-150 0.672`), and stronger white-box RMU attacks from Łucki et al. (direction subtraction, tuned 10-example fine-tuning) and Deeb & Roger remain untested baselines.
