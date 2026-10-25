# Literature sweep: steering single neurons (2026-10-25, Opus agent; full texts read unless marked snippet only)

I found no paper showing that amplifying one MLP neuron chosen by its input-side label makes a 4B–7B base model produce the labelled behaviour in coherent text. The closest test is Gur-Arieh 2025 on Llama-3.1-8B-Instruct neurons. A judge matched input-based labels to steered text 36.9% of the time, against 33.3% chance. The deliverable below is about 1,170 words; the source list after it is outside that count.

**(A) Verdict.** Every 2026 single-neuron success picks its neuron from the output side, by gradient or by dose screening. Most are in instruct models, and all use doses far outside the natural range.
- Kazemi et al. pin one refusal neuron to a constant between −80 and +40. That gives 91.7% JailbreakBench attack success and costs 8.8 MMLU points.
- Park et al. move Qwen3-8B buy/sell bias from +0.575 to −0.010 with one additive shift, Δ = −11.44.

Groups of neurons do work. Setting about 1% of neurons to their in-concept mean or median switches output language. Patching about 5% of neurons from a DPO model into its SFT model restores over 90% of the DPO model's safety (arXiv 2406.14144).

The only neuron-versus-SAE comparison I found is Zwirner 2026, on Gemma-2-2B. Kojima-style language neurons reach 0–14% target-language accuracy there; SAE features reach 92–98%.

For directions and SAE features, AxBench ranks prompting first, then fine-tuning, then DiffMean, then SAE. SAE features get close to LoRA when chosen by output score.

Direction steering for comparison:
- On many datasets almost half the inputs move the wrong way under the steering vector (Tan 2024).
- Many of 36 models show no gain (Da Silva 2025).
- Random directions raise harmful compliance from 0% to 1–13% (Korznikov 2025).

**(B) Load-bearing papers**

| Paper | Model | Unit | Intervention | Readout | Effect vs control | Caveat |
|---|---|---|---|---|---|---|
| Tang 2024 ACL | LLaMA-2 7–70B, BLOOM-7B | ~1% of FFN neurons (LAPE) | zero; or set to language mean | langdetect, GPT-4 score | ablate: zh 4.30→2.46 (random 4.18); steer: id 0.40→0.99 | no random control for steering |
| Kojima 2024 NAACL | XGLM/BLOOM ≤3B, Llama-2 7/13B | top+bottom 1,000 neurons (AP) | set to target-language median | FastText target-language fraction | XGLM-564M 9.3→88.3%; Llama-2-7B 14.5→35.7% | text collapses past ~10k neurons; no random control |
| Suau 2022 ICML | GPT-2 M/L | expert units (AP) | set top-k to E[z\|concept] | she/he probability, perplexity | gender parity with a median of 15 units; random-subset control | k=200 gives "bird bird bird…" |
| Dai 2022 ACL; Niu 2024 ICLR | BERT-base | ~4 neurons (integrated gradients) | zero; ×2 | correct-answer probability | ×2: +31.17%, vs −1.27% for neurons picked by activation | Niu: edits flip ≤5.2% of BLiMP items |
| Huang 2023 BlackboxNLP | GPT-2 XL | neurons with GPT-4 explanations | interchange intervention | IIA | explanations ≈ random; no single neuron changed behaviour | older model |
| Gur-Arieh 2025 ACL | Llama-3.1-8B-Instruct | MLP neurons | clamp at KL 0.25/0.5 | judge picks steered set vs 2 random-neuron sets (chance 33.3%) | MaxAct labels: input 85.6%, output 36.9%; VocabProj 45.8% | 25-token outputs; noisy |
| AxBench, Wu 2025 ICML | Gemma-2-2B/9B-it | SAE latent, DiffMean, … | add α·v | judge score, 0–2 | Prompt 0.894, LoRA 0.615, DiffMean 0.239, SAE 0.165 | neurons not tested |
| Arad 2025 EMNLP | Gemma-2-9B-it | SAE latents with output score ≥0.1 | AxBench protocol | AxBench | 0.546 vs 0.191 (L20) | residual-stream SAEs only |
| Zwirner 2026 EACL-SRW | Gemma-2-2B/9B, Llama-3.1-8B | language neurons vs SAE features | Kojima override vs α·feature | target-language accuracy | 2B: 0–14% vs 92–98% | workshop paper |
| Kazemi 2026 | Qwen3 1.7–32B, Llama-3.1 instruct | 1 neuron at the down-proj input | pin to constant m* | JailbreakBench ASR | 91.7%, vs 93.1% for refusal-direction ablation | no random-neuron control |
| Liu 2026 | Qwen3-4B, Gemma-3-4B, Llama-3.1-8B, +5 more | one W_down column | r + t·W_down[:,i] | LLM judge | selected neurons 1.0 vs 0/10 budget-matched random neurons | hand-picked set; 11/15 held-out correct vs 10/15 majority baseline |

**(C) What α·W_down[:,i] should do**

1. **In Gemma-3 and Olmo-3 the norm after the MLP caps the dose.**
   - I checked the Hugging Face modeling code. Both models apply `post_feedforward_layernorm` to the MLP output before the residual add. Qwen3 does not.
   - So in those two models your hook computes RMSNorm(y + α·W_down[:,i]). As α grows this approaches a fixed vector of ordinary MLP-output size.
   - Liu pinned four Gemma-3 refusal neurons this way. Their cosine with the steering direction stopped at ≤0.19; adding to the residual directly reached about 0.9.
   - **Prediction:** the Gemma and Olmo dose curves go flat at small α; the Qwen curve rises until the text collapses.
   - A null at this hook in Gemma or Olmo does not count against sufficiency. Repeat it by adding to the residual after the norm.
   - The Olmo part is my inference from the code. Liu tested Gemma only.

2. **Input-side labels predict output effects at about chance.**
   - Gur-Arieh: 36.9% against 33.3% chance.
   - Dai: doubling neurons picked by activation does nothing.
   - Huang: explanations do no better than random.
   - Arad: high input scores and high output scores rarely occur in the same feature. Output features sit at 66–100% of depth.
   - **Prediction:** on-label effects will be rare. They will come from late-layer poles whose top tokens under W_U·W_down[:,i] overlap the label. That token overlap will predict success; the explainer's confidence will not.

3. **The low-dose effect is linear and small, and control only works in a narrow dose range.**
   - Zhao 2025 (NEG): the change in output probability is linear in one neuron's shift (r ≥ 0.95 within ±2). This holds for 92–97% of Llama neurons and 65% of Qwen2.5-7B neurons.
   - The successful cases used extreme doses: m* up to −80, and a Qwen3-1.7B neuron at "multiplier 500" whose maximum activation is 279.8 (Kazemi).
   - Heimersheim & Nanda 2024: ablating a component and restoring it "are usually not complements", so a necessity null says little about sufficiency.
   - Self-repair explains why ablations are small. McGrath 2023 found about 70% of the logit loss restored, measured on whole layers, not single neurons.
   - **Prediction:** at α near a pole's typical activation, loss changes by about ±0.005 nats, equal in both signs. Use that as an instrument check.
   - Visible text changes will appear only near collapse: first repetition of the pole's top projected tokens, then incoherent text.

**(D) What nobody has done yet**
- Measured single-neuron sufficiency across a large set of LLM-labelled neurons in base models. Prior work uses 15 hand-picked held-out neurons (Liu), groups of ≥1,000 neurons, or SAE latents.
- Measured necessity (ablation Δloss) and sufficiency (a dose curve in units of ‖r‖/‖W_down[:,i]‖) on the same neurons, and tested whether one predicts the other.
- Compared, on held-out poles, which of these predicts steering success: explainer confidence, vocabulary-projection overlap, layer depth, or ablation Δloss.
- Compared one neuron against a DiffMean direction of equal norm for the same concept. AxBench left neurons out.
- Compared models with a norm only before the MLP against models with a norm after it, at both the down-proj hook and the residual.
- Checked whether poles with the same label in three models also have the same steering effect.

**(E) Searches** (✗ = nothing useful)
- "steering neurons" language model amplify neuron activation 2025
- neuron-level intervention LLM 2025 amplify individual MLP neurons control behavior
- amplifying language-specific neurons steering output language LLM
- safety neurons large language models activation patching refusal neuron-level
- knowledge neurons critique "knowledge neuron thesis" amplify suppress Dai 2022 later work
- monosemantic neurons steering generation LLM single neuron clamp (returned SAE work only)
- AxBench steering benchmark sparse autoencoders difference-in-means prompting results
- SAE feature steering evaluation 2026 sparse autoencoder steering versus neurons versus difference of means
- "output-centric" feature descriptions Gur-Arieh input-based descriptions fail to capture causal effect
- steering vectors unreliable brittle side effects capability degradation "steering tax" 2025 2026 (the phrase "steering tax" ✗)
- necessity versus sufficiency neurons ablation versus amplification same neurons language model causal ✗
- intervention-based evaluation of neuron explanations 2025 2026 steering-based description scoring automated interpretability ✗
- compare steering with individual neurons versus SAE latents versus linear directions benchmark LLM ✗
- Transluce "Scaling Automatic Neuron Description" Llama-3.1-8B neurons steering descriptions evaluation ✗
- "activation editing" neurons LLM ✗
- amplify neuron activation generate text concept LLM ✗
- "neuron steering" language model (found Liu)
- programming language specific neurons code LLM deactivate amplify Python neurons (ablation only, no amplification)

**Not read in full:**
- Golden Gate feature clamped to 10× its maximum activation: snippet only, from link text on Anthropic's news page. The Scaling Monosemanticity page was too large to fetch.
- Bills 2023 ablation scores near 0: snippet only, quoted by Oikarinen & Weng 2024.
- ITI: abstract only. ActAdd and RepE: not read.

---
Sources (outside the word count): Tang [2402.16438](https://arxiv.org/abs/2402.16438), Kojima [2404.02431](https://arxiv.org/abs/2404.02431), Suau [2110.02802](https://arxiv.org/abs/2110.02802), Dai [2104.08696](https://arxiv.org/abs/2104.08696), Niu [2405.02421](https://arxiv.org/abs/2405.02421), Huang [2309.10312](https://arxiv.org/abs/2309.10312), Gur-Arieh [2501.08319](https://arxiv.org/abs/2501.08319), AxBench [2501.17148](https://arxiv.org/abs/2501.17148), Arad [2505.20063](https://arxiv.org/abs/2505.20063), Zwirner [EACL-SRW 2026.43](https://aclanthology.org/2026.eacl-srw.43.pdf), Kazemi [2605.08513](https://arxiv.org/abs/2605.08513), Liu [2606.19831](https://arxiv.org/abs/2606.19831), Park [2608.22852](https://arxiv.org/abs/2608.22852), safety-neuron patching [2406.14144](https://arxiv.org/abs/2406.14144), Tan [2407.12404](https://arxiv.org/abs/2407.12404), Da Silva [2504.04635](https://arxiv.org/abs/2504.04635), Korznikov [2509.22067](https://arxiv.org/abs/2509.22067), NEG [2412.18053](https://arxiv.org/abs/2412.18053), Heimersheim & Nanda [2404.15255](https://arxiv.org/abs/2404.15255), McGrath [2307.15771](https://arxiv.org/abs/2307.15771), Oikarinen & Weng [2405.06855](https://arxiv.org/abs/2405.06855), [Anthropic Golden Gate page](https://www.anthropic.com/news/golden-gate-claude). Norm placement: Hugging Face `modeling_gemma3.py`, `modeling_olmo3.py`, `modeling_qwen3.py` (main branch).