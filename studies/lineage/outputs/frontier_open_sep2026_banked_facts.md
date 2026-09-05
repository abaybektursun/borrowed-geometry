# Banked verified facts — open-weight frontier, fetched 2026-09-02

## Open bases (identity)
| Model | Date | Total/Active | License | Base ckpt public? | Vision | Weights precision | Notes |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4-Pro-0813 | 2026-08-13 | 1.6T / 49B (HF shapes 1.65T) | MIT | YES (DeepSeek-V4-Pro-Base, Apr 22) | no | FP8 + FP4 experts | 384 exp, 6/tok, 1M ctx, DSpark spec-decode module; no R2 exists |
| DeepSeek-V4-Flash-0731 | 2026-07-31 | 284B / 13B (HF 304B) | MIT | YES (V4-Flash-Base) | Vision-Exp variant Aug 31 | FP8+FP4 | 256 exp |
| Kimi K3 | 2026-07-27 weights | 2.8T / 104B | custom Kimi K3 (>$20M MaaS clause) | NO | yes (MoonViT-V2 401M) | MXFP4 QAT only, no BF16 master | 896 exp 16/tok, 1M ctx, 1.56 TB |
| Kimi K2.5 | 2026-01-27 | 1T / 32B | Modified MIT | ? | yes | BF16 | K2.6 (May), K2.7-Code (Jun 15) exist |
| Qwen3.8-2.4T-A95B | 2026-08-12 | 2.4T / 95B | custom Qwen3.8-Max (>$50M MaaS) | not found | no | BF16 4.89 TB / FP8 2.5 TB | 512 exp 10+1, 262K→1M ctx, thinking-only |
| Qwen3.8-27B | 2026-08-14 | 27B dense | Apache-2.0 | ? (agent checking) | YES (image+video) | BF16 55.6 GB | 48 GatedDeltaNet + 16 full attn; 262K ctx |
| Qwen3.8-Flash-Next | 2026-08-26 | 125B / 6B (+51B ngram emb +4B MTP) | qwen-community-1.0 | ? | yes | BF16 | |
| Qwen3.5-397B-A17B | 2026-02 | 397B / 17B | Apache-2.0 | ? | yes | BF16 | |
| GLM-5.3 | API 08-18, weights 08-27 | 753B / ~40B | custom GLM-5.3 (>$10B MaaS review) | no | no | FP8 + BF16 repos | same base as GLM-5.2 |
| GLM-5.3-Flash | 2026-08-26 | 321B / 18B | MIT | no | YES | FP8 + BF16 | first natively multimodal GLM-5 |
| GLM-5.2 | 2026-06-16 | 753B / ~40B | MIT | no | no | BF16 | |
| MiniMax-M3 | weights 2026-06-12 | 427B / 23B | MiniMax Community (>$20M) | no | YES (native ViT) | BF16 854 GB | sparse attn, 1M ctx |
| Nemotron 3 Ultra 550B-A55B | 2026-06-04 | 550B / 55B (HF 560B) | OpenMDW 1.1 | YES (-Base-BF16) + -GenRM | no | BF16 1.12 TB / NVFP4 352 GB | Mamba-2 hybrid, 512 exp 22/tok; native NVFP4 pretrain |
| Nemotron 3.5 Lightning 30B-A3B | 2026-08-11 | 30B / 3B | OpenMDW | ? | ? | BF16 | |
| Inkling 975B (Thinking Machines) | 2026-07-15 | 975B MoE | ? | ? | ? | ? | agent checking; Tinker-tunable |
| Gemma 4 (12B Jun 3; 26B-A4B; 31B) | 2026-06 | | ? | -pt? | ? | | agent checking |
| Muse Glimmer 30B (Meta) | 2026-08-10 | 30B | ? | ? | ? | | agent checking |

## Inference $/1M (in / out), creator API unless noted
- DeepSeek V4-Pro: $1.32 / $3.96 peak (half off-peak); cache hit $0.044. US providers same or lower (DeepInfra fp8 $1.30/$2.60; OpenRouter low $1.115/$3.346)
- DeepSeek V4-Flash: $0.44 / $1.32 peak; DeepInfra $0.08/$0.18; OpenRouter low $0.05/$0.16
- Kimi K3: $3.00 / $15.00 (cache $0.30); DeepInfra $2.85/$14.25; OpenRouter low $2.55/$12.75
- Qwen3.8-2.4T (qwen3.8-max): $2 / $6 (Model Studio, Together, Fireworks, DeepInfra fp4, OpenRouter)
- Qwen3.8-27B: $0.5 / $3 Model Studio; DeepInfra $0.40/$3.00; Groq $0.80/$4.00; OpenRouter low Parasail $0.25/$2.20
- GLM-5.3: $1.40 / $4.40 (Z.ai, Together, Fireworks); DeepInfra fp4 $1.20/$4.00; OpenRouter low ~$1.09/$3.43
- GLM-5.3-Flash: $0.15 / $0.50 regular (promo $0.075/$0.25 to Sep 9)
- GLM-5.2: $1.40/$4.40; DeepInfra fp4 $0.488/$1.56
- MiniMax-M3: $0.30 / $1.20 (MiniMax, Together, Fireworks); OpenRouter low CoreWeave $0.23/$0.96
- Nemotron 3 Ultra: no NVIDIA price; DeepInfra fp4 $0.50/$2.20; Baseten $0.60/$2.40

## Hosted fine-tuning $/1M training tokens (LoRA SFT unless noted)
- Together: DeepSeek-V4-Flash $6 (DPO $15); GLM-5.2/5.1 $40 (DPO $100, $60 min); Kimi K2.6 / K2.7-Code $15 (DPO $37.50); Qwen3.5-397B $8; Qwen3.8-27B ~$1.50 (17-69B band; full FT $3.75); gpt-oss-120B $5; Llama 4 Maverick $8. NOT: V4-Pro, K3, GLM-5.3, Qwen3.8-2.4T, M3, Nemotron Ultra. Serverless LoRA inference discontinued -> dedicated endpoints H100 $3.99/h, B200 $8.99/h. 2026-07-29 purge of Qwen3-235B/480B, DeepSeek V3/R1, Kimi K2/K2.5, GLM-4.x, Llama 405B, Gemma 3.
- Fireworks: size tiers LoRA SFT/DPO/full SFT/full DPO: ≤16B $0.5/1/1/2; 16-80B $3/6/6/12; 80-300B $6/12/12/24; >300B $10/20/20/40. Tunable: Kimi K3 (LoRA SFT/DPO; serverless train $32.55/1M), DeepSeek-V4-Pro-0813 (LoRA only, 8xB300 LoRA / 16xB300 RL), V4-Flash-0731 (LoRA or full; 4xB300 LoRA, 8xB300 full; serverless train $5.20/1M), GLM-5.2 (SFT/DPO/RL; 8xB300 LoRA), MiniMax-M3, Qwen3-235B, Nemotron 3 Ultra (RFT only), Gemma 4 26B/31B, Qwen3.8-27B (serverless train $4.103/1M; 16-80B band $3). NOT: GLM-5.3 (page conflict), GLM-5.3-Flash, Qwen3.8-2.4T. RFT billed per GPU-hour: from Sep 1 H100/H200 $8, B200 $13, B300 $15-20. Fine-tuned inference = base price.
- Tinker (Thinking Machines, LoRA only, $/1M train): Kimi-K2.6 $4.84; GLM-5.3 $14.58; Qwen3.5-397B $6.60; DeepSeek-V3.1 $3.72; gpt-oss-120B $0.74; Nemotron-3-Ultra $10.96 (promo $5.48); Inkling 975B $11.22 (promo $5.61); Qwen3.8-27B $4.10. NOT: K3, V4, Qwen3.8-2.4T, Llama. Sample billed separately.
- W&B Training (ex-OpenPipe): free in preview; GRPO on DeepSeek V3.1/R1, Kimi K2.5, GLM 5, gpt-oss-120b.
- Nebius Token Factory: LoRA+full on Qwen3-235B, Qwen3-Coder-480B, gpt-oss-120b; full-only DeepSeek-V4-Flash, Gemma 4 31B; price login-gated.
- Bedrock: RFT (GRPO) on gpt-oss-20b, Qwen3-32B; Azure: SFT Qwen-32B, Llama-3.3-70B, gpt-oss-20b. Neither tunes frontier open MoEs.

## GPU rental $/GPU-hr (2026-09-02)
- H100: OD Lambda 3.99-4.29, RunPod 3.29/2.69, Nebius 3.85, Verda 3.25, Together 3.99, Vast med 2.39 (min 1.47); spot Vast 1.27, Verda 1.63, Nebius 2.15, CoreWeave 2.46. Trackers: median OD 3.39-3.85; Ornn index 2.83.
- H200: OD 4.5-6.0; spot 2.0-4.0.
- B200: OD Verda 6.11, Lambda 6.69, RunPod 6.79, Nebius 7.15, Together 8.19, CoreWeave 8.60; spot 3.06-4.26. Hyperscaler AWS p6-b200 12.4-14.2.
- B300: RunPod 7.89, Nebius 7.85, Verda 7.50; AWS 14-17.8. GB200 per-GPU ~10.5 (CoreWeave, AWS CB).
- Self-hosted footprints stated by primary sources: Nemotron 3 Ultra LoRA = 16x GB200 (184 GB) or 32x H100 (NeMo); Fireworks V4-Pro LoRA 8xB300, V4-Flash LoRA 4xB300; ms-swift V4-Flash bf16 LoRA 8 GPUs EP8; Qwen3.8-27B QLoRA 24 GB, LoRA >36 GB (Unsloth). No primary footprint for K3, GLM-5.x, Qwen3.8-2.4T (BF16 weights alone 4.89 TB ≥ 62x80GB).

## Hard benchmarks (Epoch-run, independent, read 2026-09-02)
FrontierMath T1-3 v2 (285 private): Fable 5.1 90.2; GPT-5.6 Sol 89.1; GPT-5.5 Pro 87.7; Fable 5 87.0; Opus 5 85.6; Opus 4.8 80.0 | OPEN: Qwen3.8 Max 74.7; Kimi K3 72.2; GLM-5.3 68.8; DeepSeek V4 Pro 64.6; GLM-5.2 59.2; V4 Flash 57.5 (Gemini 3.7 Flash 71.6; Grok 4.6 66.0; Sonnet 5 65.6)
FrontierMath T4 v2 (41 private): Fable 5.1 / Fable 5 87.8; GPT-5.6 Sol 82.9; Opus 5 73.2 | OPEN: Qwen3.8 Max 46.3; Kimi K3 39.0; GLM-5.3 29.3; GLM-5.2 29.3; V4 Pro 26.8
ECI: Fable 5 163.2; Fable 5.1 163.0; Opus 5 162.4; GPT-5.5 Pro 162.1; GPT-5.6 Sol 161.7 ... | OPEN: Kimi K3 157.7 (#10); Qwen3.8 Max 156.6 (#13, listed closed by Epoch but weights open Aug 12); DeepSeek V4 Pro 155.4 (#20); GLM-5.3 155.3 (#22); MiniMax-M3 147 (#61). Epoch: open lags closed ~4 months / ~8 ECI.
METR 50% horizon: Mythos Preview 17.4h; Opus 4.6 12.0h; GPT-5.6 Sol 11.3h (unreliable); Gemini 3.1 Pro 6.4h. No open model measured.
MirrorCode (Epoch/METR): Fable 5 63.9; Opus 4.7 31.1; GPT-5.6 Sol 20.0. EBR-bench: Opus 5 50.0. Mystery Game: Opus 5 59.0, V4 Pro 43.0.

## Release timeline Jun-Sep 2026 (Epoch all_ai_models.csv)
06-01 MiniMax-M3 (open); 06-03 Gemma 4 12B (open); 06-04 Nemotron 3 Ultra (open); 06-09 Claude Fable 5 / Mythos 5; 06-12 Kimi K2.7 Code (open); 06-16 GLM-5.2 (open); 06-29 LongCat-2.0 (open); 06-30 Sonnet 5; 07-06 Tencent Hy3 (open); 07-08 Grok 4.5; 07-09 GPT-5.6 Sol/Terra/Luna; 07-15 Inkling 975B (open) / 07-30 Inkling-Small; 07-16 Kimi K3 (weights 07-27); 07-19 Qwen3.8 Max preview; 07-21 Gemini 3.6 Flash; 07-24 Opus 5; 07-31 DeepSeek V4 Flash 0731; 08-05 Muse Spark 1.2 (closed); 08-08/12 Qwen3.8-2.4T-A95B open weights; 08-10 Muse Glimmer 30B (open); 08-11 Nemotron 3.5 Lightning; 08-12 Grok 4.6; 08-13 Gemini 3.7 Flash; 08-13 DeepSeek V4 Pro 0813; 08-14 GLM-5.3 API, Qwen3.8-27B; 08-26/27 GLM-5.3-Flash, Qwen3.8-Flash-Next; 08-27 GLM-5.3 weights; 09-01 Claude Fable 5.1 / Mythos 5.1; 09-02 Gemini 3.8 Flash.

## Closed reference (Anthropic official pricing page, 2026-09-02)
Fable 5.1 $10/$50 (cache read $0.25); Opus 5 $5/$25; Sonnet 5 $2/$10 (now permanent); Haiku 4.5 $1/$5. Batch 50% off. No Anthropic fine-tuning offering on the pricing page.

## Non-robotics fine-tune chains (config.json diffed by agent; diffs in scratchpad/cfg/)
TIER 1 (public Base + official same-shape post-train, 2026):
1. Nemotron-3-Ultra-550B-A55B-Base-BF16 (Jun 3, OpenMDW) -> -BF16 post (SFT->GRPO->MOPD) -> -GenRM (May 26) -> 5x Nemotron-Labs-Teacher-{General-Reasoning,STEM,Chat,Competition-Coding,Instruction-Following} (Aug 14, MOPD-specialized). Configs byte-identical; all BF16. STRONGEST delta substrate. No 3rd-party major-lab tune.
2. XiaomiMiMo/MiMo-V2.5-Pro-Base (1.02T/42B, Apr 27, MIT, FP8) -> MiMo-V2.5-Pro. Identical config, both FP8.
3. DeepSeek-V4-Pro-Base (fp8 experts) -> V4-Pro (fp4 experts) -> -DSpark -> -0813. CONFOUND: Base->Pro expert delta mixes quant (FP8 vs FP4). Pro->0813 trunk clean (both FP4), 0813 adds +4676 mtp.* tensors (DSpark). No Prover-V3/Math-V3 on V4. V4-Flash-Vision-Exp (Aug 31) adds vision encoder to V4-Flash.
4. Mistral-Large-3-675B-Base-2512 (Apache, Nov 2025) -> Instruct-BF16. Same dims. Mistral-native format.
5. tencent/Hy3-preview-Base (295B/21B, Apr 23) -> Hy3 (Jul 2, Apache). Identical config; continuation not stated explicitly.
6. Nemotron-3-Super-120B-A12B-Base -> post. 7. Qwen3-Coder-Next-Base (80B/3B, Feb) -> Qwen3-Coder-Next (only 2026 Qwen chain with public base). 8. Step-3.5-Flash-Base -> 3.5 -> 3.7 (vocab +81 rows).
TIER 2: GLM-4.5-Base -> 4.5 -> 4.6 -> 4.7 (2025 base; GLM-5.x NO base). Kimi-K2-Base (Jul 2025, FP8) -> K2-Instruct -> K2-Thinking (INT4) -> K2.5 (CPT 15T + MoonViT, INT4) -> K2.6 -> K2.7-Code (trunk dims identical; INT4 confound). OLMo-3-32B full Base->SFT->DPO->RL chain (best provenance; no OLMo 4). Seed-OSS-36B-Base -> Nous Hermes-4.3-36B (clean 3rd-party). Gemma 4 pt/it identical BUT no Google domain tune on Gemma 4 (MedGemma 1.5, TranslateGemma = Gemma 3 arch; DiffusionGemma = new arch). Llama 4 gated; no Llama 5.
FT->FT (no base): gpt-oss-120b -> gpt-oss-safeguard-120b (identical config; no gpt-oss-2). Qwen3.5-27B -> microsoft/Fara1.5-27B (Jul 17, computer-use). Qwen3.6-27B -> allenai/tmax-27b (Jun 21, DPPO RL), tencent/UI-Mate-27B (Aug 14). Qwen3-VL-32B -> nvidia/Cosmos-Reason2-32B (Apr 29). Mistral-Small-4-119B -> Leanstral-1.5.
DEAD ENDS: Inkling 975B/41B (Apache, multimodal, Jul 14) + Inkling-Small 276B/12B: no base, no official tunes. Muse-Glimmer-30B (Meta, 29.6B dense + 1.8B ViT, Apache, Aug 9): distilled from Muse Spark, no base. Qwen3.8-* / Qwen3.6-27B / Qwen3.5-27B/397B: NO -Base (Qwen3.5 bases only ≤9B and 35B-A3B). GLM-5.x, Kimi K3, MiniMax M3, LongCat-2.0 (1.6T/48B MIT): no base. Do not exist: OLMo 4, Phi-5, gpt-oss-2, Llama 5, MedGemma 2.

## Remaining open models (agent 4, fetched 2026-09-02)
- Inkling (Thinking Machines): 975B/41B, 256+2 exp top-6, 66L, text+image+audio, 1M ctx, Apache-2.0, Jul 14; NO base. $0.95/$4.05 OpenRouter; Tinker $1.00/$4.05. Inkling-Small 276B/12B Jul 27, $0.30/$1.20.
- Gemma 4: 31B dense (Mar 11; base+it; $0.09/$0.34 OpenRouter, DeepInfra $0.13/$0.38), 26B-A4B (25.2B/3.8B; $0.042/$0.22), 12B unified encoder-free (May 23 HF; text+image+audio; no paid API), E2B/E4B. All Apache-2.0, 256K ctx, base + -it public. Tech report arXiv 2607.02770 (Jul 2).
- Muse Glimmer 30B (meta-models, Aug 9): 29.6B dense incl 1.8B ViT-G/14, Apache-2.0, base + -assistant, $0.30/$1.10 OpenRouter. Meta's only 2026 open release; no Llama 5.
- gpt-oss-120b/20b: no 2026 successor; $0.03/$0.17 OpenRouter low; Groq/Together $0.15/$0.60.
- Tencent Hy3 (Jul 2): 295B/21B, Apache, no vision, 262K; $0.126/$0.522. Hy4-preview (Aug 27): 770B/49B Apache 1M ctx $0.834/$2.50, no base.
- LongCat-2.0 (Meituan, Jul 3): 1.6T/48B MIT, no base, $0.30/$1.20.
- Kimi K2.7-Code (Jun 11): 1T/32B + MoonViT, Modified MIT, $0.66/$3.40.
- Qwen3.5-397B-A17B: $0.39/$2.34 OpenRouter; DeepInfra $0.45/$3.00.
- Mistral Medium 3.5 128B dense (Mar 31, modified MIT, $1.50/$7.50); Small 4 119B/6.5B (Jan, Apache, $0.15/$0.60); Large 3 675B (Nov 2025, Apache, base public, $0.50/$1.50). No Large 4.
- MiMo-V2.5-Pro (Xiaomi, Apr 27): 1.02T/42B MIT, base public, $0.30/$0.61.
- Step-3.7-Flash (May 23): 198B/11B + 1.8B ViT Apache $0.16/$0.92. ERNIE 5 not open. OLMo 3.1-32B (Dec 2025), no OLMo 4.
- OpenRouter cross-check: V4-Flash $0.065/$0.18; V4-Pro $1.12/$3.35; GLM-5.3 $1.40/$4.40; Kimi K3 $2.55/$12.75.

## Self-hosted LoRA footprint & $/1M train tokens (agent-derived; E=estimate; rule LoRA bf16 ≈2.35 GB/B total, QLoRA ≈0.585 GB/B; H100 OD $3.3-4.3)
- 2-3T MoE (K3, Qwen3.8-2.4T): bf16 LoRA (E) 6.6 TB → ~96 H100 / 40 B200; QLoRA (E) 1.64 TB → 24 H100 / 16 B200. No vendor recipe anywhere. (E) $0.9-2.4/M tok; 50M-tok run ~$50-120 + weight-loading wall clock.
- ~1T MoE (V4-Pro, Inkling, K2.7-Code, MiMo-V2.5-Pro): bf16 LoRA (E) 2.35 TB → 32 H100 (4 nodes) / 16 B200; QLoRA (E) 0.59 TB → 8 H200 / 4 B200. (E) $0.46-1.2/M; 50M run ~$25-60. Vendor anchors: Fireworks V4-Pro LoRA 8xB300; NeMo Nemotron Ultra 16xGB200 or 32xH100.
- 400-750B MoE (Qwen3.5-397B, M3, Nemotron Ultra, GLM-5.3, Hy4): bf16 LoRA 16-24 H100 / 8-16 B200; QLoRA 4-8 H100. (E) $0.3-1.5/M; 50M run ~$16-40. Measured anchor ms-swift Qwen3-235B-A22B LoRA on 8x80GB, 431-1170 tok/s/GPU.
- 120-320B MoE (gpt-oss-120b 210 GB → 3 H100; Qwen3.8-Flash-Next ~400 GB → 6-8 H100; V4-Flash NVFP4 experts-only 2xB200 per Axolotl; Hy3 (E) 690 GB → 8 H200): QLoRA 1 H100 for gpt-oss-120b. (E) $0.15-0.6/M; 50M run ~$8-20.
- 27-31B dense (Qwen3.8-27B, Gemma 4 31B, Muse Glimmer): LoRA 1 H100 (Unsloth 64-76 GB; Qwen3.8-27B ">36 GB"); QLoRA 22-26 GB → one 24 GB GPU. Measured 70B LoRA 2.75k tok/s/GPU H100. (E) $0.13-0.24/M; 50M run ~$7-12. Tinker $4.10/M ≈ 20x self-hosted.
- 3-7B VLA (pi0 3.5B, pi0.5, GR00T N1.7 3B, SmolVLA 0.45B): OpenPI LoRA >22.5 GB (4090), full >70 GB; GR00T ≥40 GB; SmolVLA 20k steps ≈4 h on 1 A100. Per-run $5-17.
- Tinker full price list ($/1M train): Inkling 11.22; Inkling-Small 3.46; Nemotron-3-Ultra 10.96; Nemotron-3-Super 2.55; Nemotron-3.5-Lightning 0.88; GLM-5.3 14.58; Kimi-K2.6 4.84; Qwen3.8-27B 4.10; Qwen3.5-397B 6.60; gpt-oss-120B 0.74; DeepSeek-V3.1 3.72. Not on Tinker: K3, V4, Qwen3.8-2.4T, M3, Gemma 4, Muse.

## VLA chains (agent 5, HF config/safetensors-verified, 2026-09-02)
HEADLINE: NO open VLA on any frontier base (Qwen3.5-27B+/3.6/3.8, Gemma 4, V4, K3, GLM-5.3, M3, Nemotron 3, Muse, Inkling). Largest open manipulation backbone = Qwen3-VL-8B (RLDX-1, non-commercial, only top-4 LLM layers tuned). Dominant 2026 substrate = Qwen3-VL-2B/4B and Qwen3.5-2B. pi*0.6+ closed; Gemini Robotics 2 closed; GR-3 closed; Robostral Navigate 8B not open (unverified). openpi still ships only pi0/pi0-FAST/pi0.5 (Gemma-2B/PaliGemma-3B, 2024 base).
RANKED 3-STAGE CHAINS (LLM -> VLM -> VLA, all public):
1. Qwen3-4B-Instruct-2507 -> allenai/Molmo2-4B -> Molmo2-ER -> MolmoAct2-Pretrain -> MolmoAct2 -> {LIBERO, DROID, BimanualYAM, SO100} (May 4 2026). Apache-2.0 end-to-end; identical 36L/2560 text tower every stage; 5 deltas; safetensors. VLM trained in place (staged: flow expert attached via per-layer KV; fine-tune re-enables VLM grads). LIBERO 97.2; real Franka 87.1%; third-party Cortex eval; Stanford wetlab. BEST STRUCTURAL ANALOG.
2. Qwen3-1.7B -> Qwen3-VL-2B-Instruct -> nvidia/Cosmos-Reason2-2B -> GR00T-N1.7-3B (Feb 25 2026) -> {DROID, LIBERO, SimplerEnv, GR00T-H surgical}. tune_llm=true, tune_visual=true, but only LLM layers 0-15 of 28 kept (select_layer=16). License conflict (README Apache vs card NVIDIA OML). Cosmos gated. Most production (humanoid G1, surgical, LeRobot). 73K dl/mo.
3. Qwen3-4B -> Qwen3-VL-4B-Instruct -> XiaomiRobotics/Xiaomi-Robotics-1-5B (Jul 28 2026, Apache) -> RoboCasa365 FT. Full Qwen3-VL tensor layout kept; 100K h UMI; RoboCasa365 #1 (57.4). VLM-updated status implied not stated; base ckpt DeepSpeed .pt.
4. Hunyuan-1.8B -> tencent/HY-Embodied-0.5 (MoT) -> Hy-Embodied-0.5-VLA-UMI (Jun 11 2026, Apache) -> RoboTwin FT. VLM tuned (freeze_vision_encoder=false); MoT layout messy; RoboTwin 2.0 SOTA 90.9.
5. Qwen3-4B -> Qwen3-VL-4B -> robbyant/lingbot-vla-v2-6b (Ant, Jul 7, Apache, 60K h). VLM-tuned status unknown.
6. Qwen3-4B -> Qwen3-VL-4B -> TeleEmbodied/PRTS-4B (Apr 30; CC BY-NC). Cleanest tensors (bit-identical names). Methodological control.
7. Qwen3-8B -> Qwen3-VL-8B -> RLWRLD/RLDX-1 (NC; top-4 layers only). 8. Qwen2.5-7B -> Qwen2.5-VL-7B -> UnifoLM-VLM-Base -> UnifoLM-VLA (Unitree G1; .pt; NC). 9. Qwen2.5-3B -> Qwen2.5-VL-3B -> WALL-OSS / WALL-OSS-0.5 (May 28 2026, Apache, MoE action experts, company robots). 10. Gemma-2B -> PaliGemma-3B -> pi0/pi0.5 (incumbent). 11. Gemma-2-2B -> PaliGemma2-3B -> GigaBrain-0.7 (Aug 24 2026, Apache); Foundry (TRI) LLM-1.2B -> VLM -> VLA: only single-lab from-scratch chain, sim-only.
2-STAGE (natively multimodal base): Qwen3.5-2B-Base -> Qwen3.5-2B -> OpenGalaxea/G05 (Jun 2026; fully in-place unified AR; strongest 2026 real-robot numbers: DROID 82.5, LIBERO 98.9, BEHAVIOR-1K 31.4; NC license, .pt) / InternVLA-A1.5 (NC) / tau-0-vla (Apache). Gemma-3-4B-pt -> -it -> Dexmal/DM05 (Gemma license). 
FLAGS: GR00T N1.7 license + DiT depth conflicts; Xiaomi/LingBot/Being-H0.5/UnifoLM VLM-update status undocumented (compute delta first); SmolVLA VLM frozen (delta 0); Alpamayo2-Super (NVIDIA driving, 32B Cosmos3-Super reasoner) VLM frozen.
