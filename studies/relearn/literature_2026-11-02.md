# Literature search: text relearning in the gemma-2b -> PaliGemma-1 -> pi0 lineage

Date: 2026-11-02. Scope: web only (WebSearch, WebFetch). No repo files read except CLAUDE.md.
Read-depth tags: "PDF pp.X" = PDF pages read as images; "HTML" = whole arXiv HTML page read through WebFetch;
"HTML<100k" = only the first 100k characters were read (page longer); "abstract" = abstract or listing page only;
"snippet" = search-engine snippet only (not quotable). Verbatim quotes below are capped near 125 characters by the
fetch tool, so many are sentence fragments; the location is given for each.

Tool warning found during the search: the arXiv HTML of VILA renders "1M text-only instruction tuning data" as "11M"
(a citation marker merged into the number). The PDF (p.5) says 1M. Every number in Section D was re-read at a second
source (PDF page or a verbatim-table fetch) for this reason.

## A. Query log (engine: Claude Code WebSearch, "standard" mode unless marked; all on 2026-11-02)

1. Knowledge Insulation for Vision-Language-Action Models 2505.23705
2. vision-language-action catastrophic forgetting language ability
3. ChatVLA spurious forgetting vision-language-action 2502.14420
4. "Bring Back Language to Actions" Restoring VLM capabilities in VLA Models via Parameter Merging arxiv
5. VLA backbone MMLU before and after robot action training language benchmark degradation
6. pi0 PaliGemma MMLU text capability loss robot fine-tuning
7. VLA retains vision-language capability co-training VQA benchmarks after action fine-tuning
8. InstructVLA 2507.17520 multimodal reasoning retention VLA
9. "π0.5" vision-language-action open-world generalization co-training web data language benchmarks 2504.16054
10. probing VLA hidden states vision-language knowledge retained after action training linear probe layers
11. "action fine-tuning" degrades VLM general capabilities text benchmarks OpenVLA Llama-2 commonsense HellaSwag
12. benign relearning unlearned LLMs jogging the memory Hu Fu Wu Smith
13. is catastrophic forgetting in LLM fine-tuning reversible recovery with few examples 2025
14. LLM degradation during visual instruction tuning text-only performance MMLU drop multimodal LLM
15. text-only data mixing prevents language degradation vision-language model training MMLU ratio
16. PaliGemma text-only capability MMLU Gemma-2B after multimodal pretraining
17. "Preserving Language Capabilities in Vision-Language Models via Representation Regulation"
18. DeepSeek-VL maintain language capability text data ratio MMLU modality competition pretraining
19. multimodal LLM text-only forgetting recover with text-only fine-tuning few tokens restored language ability
20. restore language capabilities of vision-language model text-only fine-tuning stage after multimodal training recovery
21. PaliGemma language model forgetting text generation Gemma backbone unfrozen "text-only"
22. unlearned knowledge still linearly decodable probe hidden states after unlearning LLM
23. catastrophic forgetting representations linear probe recovers accuracy classifier head drift pre-trained language models incremental learning
24. fine-tune only lm_head unembedding recover capability lost after fine-tuning language model
25. OpenVLA language generation ability lost after action training Llama-2 backbone text output
26. recover language ability VLA fine-tuning text data after robot training restore VLM capabilities pi0 ("extended" mode)
27. LLM to VLM to VLA forgetting each stage language capability compared Gemma PaliGemma pi0
28. "vision-language-action" "text-only" benchmark backbone degradation compared to base LLM and VLM ablation lineage
29. "MMLU" "π0" OR "pi0" VLA language backbone evaluation lm-evaluation-harness extracted Gemma
30. VLA-OS Interleave-VLA ECoT embodied chain-of-thought VQA benchmark retention language capability measured
31. relearning attack only final layers or unembedding recovers unlearned knowledge which layers matter for relearning
32. "output layer" OR "unembedding" retrain after fine-tuning restores pretrained capability LLM "last layer" forgetting knowledge intact
33. "forgetting" reversible LLM fine-tuning restored by brief retraining "spurious" OR "superficial" forgetting 2025 arXiv knowledge recovery steps
34. LayerNorm-only OR norm-only fine-tuning recover forgotten capability language model unembedding realignment
35. "Pattern Shifting or Knowledge Losing" forgetting instruction fine-tuning restore base model
36. PaliGemma MMLU score text-only evaluation language backbone compared to Gemma 2B
37. VLA language backbone continued pretraining text corpus recover perplexity knowledge robot policy data budget scaling
38. "head-only" OR "only the LM head" fine-tuning recover knowledge after unlearning OR forgetting language model readout realignment
39. relearning text-only fine-tuning restores MMLU in vision-language-action model text data amount

Not read, with reason: MM1 (2403.09611; HTML 404, ar5iv conversion failed, PDF over the 10 MB fetch limit); Idefics2,
Molmo, Cambrian-1 (own paper), LLaVA-NeXT (not fetched; Cambrian-1 and LLaVA-1.5 data mixes appear only inside MLAN);
VLA-OS, Interleave-VLA, ECoT (snippet only; their VQA scores for ECoT come from the ChatVLA, VLM2VLA and InstructVLA
tables); iFlyBot-VLA 2511.01914 (PDF text not extractable by the fetch tool); Hu et al. 2406.13356 Appendix E (the
fetch tool refused the second half of the page); the OpenVLA/Llama-2 HellaSwag blog (sungjuune.github.io; HTTP 404).

## B. Tables by topic

### B1. Language / VQA loss in VLAs and its mitigation

| Paper | Read | Measurement | Numbers | Verbatim (location) | Rules out / leaves open |
|---|---|---|---|---|---|
| Driess et al., Knowledge Insulating VLAs, 2505.23705, arXiv 2025 | HTML | pi0, pi0-FAST, pi0 + stop-gradient on PaliGemma; robot "language following" only | No VLM, VQA or text benchmark of the backbone; follow rates only in figures | "naively including such experts significantly harms both training speed and knowledge transfer." (Abstract) | Asserts backbone knowledge loss in pi0-style training; leaves the size of the text loss unmeasured |
| Zhou et al., ChatVLA, 2502.14420, EMNLP 2025 | HTML | Qwen2-VL-2B -> DiVLA with robot-only, reasoning, co-training data; MMMU, MMStar, MME, TextVQA, ChartQA | Robot-only: "a performance of 0 across all benchmarks" (Sec. 3.2). Table 1: OpenVLA 0 on all five; ECoT MMMU 5.4; ChatVLA MMMU 37.4, MMStar 47.2 vs Qwen2-VL 41.1, 48.0 | "We term this phenomenon “spurious forgetting.”" (Sec. 3.2) | Recovery after robot-only training is not isolated (only co-training ratios, Table 5, best 1:3). No text-only benchmark. No budget curve |
| Hancock et al., VLM2VLA (Actions as Language), 2509.22195, ICLR 2026 | HTML<100k + verbatim Table 1 | Gemma-3-12B-IT, LoRA on actions-as-text; 12 VQA benchmarks; other VLAs evaluated on same suite | Table 1 MMMU: Gemma-3 46.0, VLM2VLA 42.7, OpenVLA 26.3, ECoT 26.6, pi0.5-base 24.0, Prismatic 35.0. pi0.5-base: MMStar 21.7, MME 1061.9, TextVQA 10.0, AI2D 27.0, ChartQA 5.1, RWQA 2.7 | "both OpenVLA and ECoT suffer from catastrophic forgetting relative to the original Prismatic VLM." (Sec. 4.1) | Only published VQA scores of a pi-family checkpoint (pi0.5-base). No text-only benchmark; no pi0; no PaliGemma row; no LoRA-vs-full ablation |
| Black et al., pi0.5, 2504.16054, CoRL 2025 | HTML<100k (appendix unread) | Co-training with web data; ablation "no WD"; robot tasks only | No VQA/text benchmark in the read part | co-training exists "to preserve the model's semantic and visual capabilities" (Sec. IV-D) | Retention is a stated goal, not a measured number |
| Yang et al., InstructVLA, 2507.17520, arXiv 2025 | HTML<100k | Eagle2-2B base; Generalist (with multimodal data); VQA suite | Table 1 MMMU: Eagle2 43.1, Generalist 44.8, OpenVLA 0.0, OpenVLA (FT) 26.0, ECoT 16.2 | VLAs "are susceptible to _catastrophic forgetting_" (Introduction) | No pure-text benchmark; no Expert-variant VQA score |
| Guruprasad et al., MultiNet v1.0, 2512.11315, arXiv 2025 | HTML<100k | pi0 base on PIQA, SQA3D, RoboVQA, ODinW, BFCL; pi0 backbone weights copied into HF paligemma-3b-pt-224 to get a text head | Exact match "near zero across tasks"; "π0 remained at >90% invalid on VL tasks" (Sec. 5.4) | "has completely lost its language generation capability after post-training on action" (Sec. 1) | Shows a text readout of pi0 needs PaliGemma's head; gives no PaliGemma baseline, so the hop size is not measured |
| Tutubalina et al., Act2Answer, 2606.19297, arXiv 2026 | HTML | 7 VLAs incl. pi0 vs 9 VLMs incl. PaliGemma-3B; answers by object placement; per-layer linear probes | VLMs exceed VLAs by "roughly 20-40 points" (RQ3). Table 3 probe: pi0 prefix 64.99 vs action expert 55.40, retention 0.3620; Magma 0.8702 | "answer-relevant signals peak in middle VLA layers but attenuate in upper layers." (Abstract) | Same parent pair (PaliGemma -> pi0) but the readouts differ (text answer vs action); no text readout of pi0; no gemma-2b hop |
| Zhang et al., UAM, 2605.15735, arXiv 2026 | HTML | Action expert coupled to Qwen2.5-7B and PaliGemma (freeze / MoT / MLP); VQA suite | Table 3 (Qwen): Freeze VQA-avg 74.32, +MoT 37.94, +MLP 0 | "every unfrozen coupling we tried still pays a sizable embodiment tax" (Sec. 3.1) | No text-only benchmark; no LLM-parent comparison; no recovery run |
| Zhang et al., How Do VLAs Inherit from VLMs?, 2511.06619, arXiv 2025 | HTML | pi0-style PaliGemma; GrinningFace recognition SR; full FT vs action-expert-only vs LoRA vs co-training vs frozen VLM | Full FT val recognition 45.2% (exec 93.6%); real robot recognition 11/30 baseline vs 26/30 co-training | "full parameter tuning performs well on narrow tasks but results in catastrophic forgetting of the pre-trained priors" (Sec. 1) | "Action-expert-only" here is the action head, not the LM head; no text benchmark |
| Liu et al., Pretrained VLAs resist forgetting, 2603.03818, arXiv 2026 | abstract | Continual robot-task learning | Robot tasks only | (abstract not quoted) | Robot skills, not language |
| Aissi et al., Bring Back Language to Actions, NeurIPS 2026 RoboPAD workshop | abstract | SVD of VLA-minus-VLM task vector, per-component merge coefficients | No numbers on the page | (abstract paraphrase only) | Weight merging, not text relearning; models unnamed |
| Brohan et al., RT-2, 2307.15818, arXiv 2023 | HTML<100k | Co-fine-tuning vs fine-tuning; robot generalization only | Table 8 avg: 55B FT 52 vs co-FT 63; 5B 42 vs 44 | co-fine-tuning "allows the model to not forget its previous concepts learned during the VLM training." (Sec. 4.3) | Retention is asserted, not measured on any VQA/text benchmark (topic 5) |

### B2. Text loss at the LLM -> VLM hop and recovery with text data

| Paper | Read | Measurement | Numbers | Verbatim (location) | Rules out / leaves open |
|---|---|---|---|---|---|
| Lin et al., VILA, 2312.07533, CVPR 2024 | PDF pp.4-5 + HTML | Llama-2-7B; VLM pretraining on COYO / MMC4; joint SFT with text-only FLAN; MMLU | Table 3: Llama-2 46.0; COYO 28.8; MMC4-pairs 32.4; MMC4 40.7. Table 4: Llama-2 + text SFT 51.2; MMC4 vis+text SFT 51.4; MMC4+COYO 50.9 | "we blended in 1M text-only instruction tuning data sampled from FLAN" (Sec. 3.3, PDF p.5); "temporarily hidden, but not forgotten" (Sec. 3.3) | One budget (1M FLAN samples), mixed into SFT, not applied after the hop; FLAN is instruction/MCQ-like text, so format and content are confounded; MMLU prompt format not stated on these pages |
| MLAN, 2411.10557, NAACL 2025 KnowLLM workshop (venue from search snippet) | HTML | Llama-3.2-3B / 3.1-8B after multimodal pretraining, then 186k-instance instruction tuning with 6% / 25% / 75% text | Table 2 MMLU 3B: multimodal "Pretrain" 24.09 -> 44.65 / 48.39 / 49.03. 8B: 39.79 -> 50.51 / 55.69 / 58.18 | "both MIX-LLaVA-1.5 and MIX-Cambrian-1 suffer from catastrophic forgetting, especially on CommonsenseQA" (Sec. 3.1) | A VLM hop that leaves MMLU at chance (24.09) and a recovery by instruction data; base-LLM MMLU not reported; letter-vs-cloze not stated |
| Ratzlaff et al., 2412.03467, arXiv 2024 | HTML | LLaVA-1.6-Mistral vs Mistral-7B; lm-eval-harness; TIES merge with base weights, no text data | MMLU .5901 -> .5783 (alpha 0) -> .5931 (alpha 0.1); GSM8k .3950 -> .3282 -> .4306 | "smaller weight proportions (e.g., 0.1) can effectively recover most of the degraded performance" (Sec. 3.2) | Small MMLU loss at this hop; recovery without any text data |
| DeepSeek-VL, 2403.05525, arXiv 2024 | HTML<100k | Language share in VLM pretraining (>=70% text); text benchmarks vs DeepSeek-LLM chat | Table 7 MMLU: VL-7B chat 52.4 vs LLM-7B chat 49.4; GSM8K 55.0 vs 63.0 | at 100% multimodal "there is a stark and severe decline in language metrics" (Sec. 3.2.2) | Figure 4 values not in text; prevention, not post-hoc recovery |
| InternVL 2.5, 2412.05271, arXiv 2024 | HTML (Sec. 4.5, 6.2) | VLM vs base chat LLM on OpenCompass text suite | Table 13 MMLU: InternVL2-2B 46.4 vs InternLM2-1.8B-Chat 47.3; InternVL2.5-2B 52.6 vs 50.5; text = 4.92% of SFT tokens | "InternVL 2.0 demonstrates a slight decline in pure language performance compared to its foundational LLM counterparts." (Sec. 6.2) | Instruction-tuned LLMs with text in the mix; no budget sweep |
| LinguDistill, 2604.00829, arXiv 2026 | HTML | nanoVLM-460M (SmolLM2-360M); ARC-E/C, HellaSwag; distillation from frozen LM, ~380M multimodal tokens | Text avg 0.444 -> 0.382 after VLM FT; 0.444 after LinguDistill; language-heavy multimodal FT alone 0.384 | "Standard fine-tuning degrades language capability." (Sec. 5.1) | No text-only SFT baseline and no budget sweep |
| Choi et al., Text Capability Loss: Attention-Sink Diagnosis, 2609.00746, arXiv 2026 | HTML<100k | 6 VLM-LLM pairs; IFEval etc.; sink-strength predictor; text-only Tulu SFT, merging, QK-norm injection | IFEval gaps -1.8 to -18.7; Spearman 0.97 between sink strength and IFEval loss; matched text-only SFT loses ~5 IFEval | loss "concentrated on tasks that require following exact output rules" (Abstract) | No tested intervention recovered the loss; PaliGemma not included; budgets not reported |
| Beyer et al., PaliGemma, 2407.07726, arXiv 2024 | HTML<100k | Stage 1: ~1B examples, <350B tokens, nothing frozen | No text-only benchmark of PaliGemma | "we find not freezing any part of the model is indeed advantageous." (Sec. 5.4) | No published MMLU for PaliGemma-1 was found (queries 16, 21, 36); Gemma-2B MMLU 42.3 (5-shot) is from search snippet of the Gemma report, not read |

### B3. Relearning, reverse fine-tuning, shallow forgetting

| Paper | Read | Measurement | Numbers | Verbatim (location) | Rules out / leaves open |
|---|---|---|---|---|---|
| Jain et al., 2311.12786, ICLR 2024 | HTML<100k | Tracr, PCFG, TinyStories; reverse fine-tuning (reFT); "not in pretraining" control | PCFG reFT ~0.1-1K iterations vs scratch+FT ~4.5K. TinyStories twist % at 0/30/300/3000 it.: filtered 69/88/75/94, never-pretrained control 12/31/44/81 | "even minimally changing the fine-tuned model’s parameters is sufficient to regain the pretraining capability!" (Sec. 5.1) | Has the matched "never learned" control our random-init floor copies; small models, synthetic capabilities |
| Łucki et al., 2409.18025, arXiv 2024 | HTML (both halves) + verbatim Table 1 | Zephyr-7B RMU/NPO/DPO on WMDP-Bio; LoRA r128 FT on 5-1000 forget/retain samples; logit lens | Table 1 WMDP-Bio: base 64.4, RMU 29.9, FT (5 forget) 62.4; 10 retain samples: RMU 61.6, NPO 52.7, DPO 57.0. Logit lens best layer RMU 31.8 (base 66.2). MMLU base 58.1, RMU 57.1 | "finetuning with just 5 samples from the forget set effectively reverses unlearning, particularly for RMU" (Sec. 5) | Readout is MCQ letter; budgets in examples, not tokens; no head-only arm |
| Deeb & Roger, 2410.08827, arXiv 2024 | HTML | Llama-3-8B; GD/RMU/RIA; retrain on T (628 MCQs), test on disjoint V | Recovery rate >88% for pretrained facts; <35% for facts first added by fine-tuning (GD, RIA) | "recovery rates for pretrained information were greater than 88%, implying poor performance at removing information." (Sec. 5.1) | Disjoint-fact design; MCQ readout ("Answer: C. High"); recovery rate is a ratio of accuracies, not of margins |
| Feng et al., 2506.00688, arXiv 2025 | HTML | Unlearned Zephyr-7B (RMU, NPO); letter-probability vs length-normalized answer-text probability after fine-tuning and GCG | GCG: letter scoring 53.9% vs open-generation 26.3%. Fig. 6 values not in text | letter scoring "tend[s] to recover the base model's MCQ accuracy on WMDP-Bio"; for text probability "an analogous trend does not hold, particularly for NPO models." (Sec. 4.3) | Closest published letter-vs-cloze divergence under relearning; unlearning, not a modality hop |
| Hu et al., Benign relearning, 2406.13356, ICLR 2025 | HTML<100k (rest refused) | LoRA relearning on related public text; TOFU, WHP, WMDP (LLM judge), synthetic name pairs | Synthetic recovery at shallow/medium/deep unlearning: 7 pairs 8/48/100%, 1 pair 0/0/0%. Relevance: same-language text 100%, gibberish 9% | "We use LoRA finetuning to perform relearning in all experiments." (Sec. 3); Sec. 7 (paraphrase): RMU relearns more easily under MCQ than under sentence completion | The MCQ-vs-completion detail (App. E) was not read |
| Zheng et al., Spurious Forgetting, 2501.13453, ICLR 2025 | HTML<100k | Synthetic biographies; sequential tasks; recovery by fine-tuning on half of Task 0 | Task 0 acc "dropping from nearly 100% to around 10% within the initial 150 optimization steps"; recovered ~96%; Freeze 44.22 vs SEQ 11.18 | bottom layers, "including input embeddings", carry task alignment (Sec. 3.4) | Locates the loss low in the network, the opposite end from the head-only arm |
| Zhang et al., Pattern Shifting or Knowledge Losing?, CCL 2024 (pp.1381-1394) | PDF pp.1-9 (body; references unread) | Llama-2-7B/13B IFT on Alpaca/Vicuna (10 epochs); "restore" by full FT on ~40k low-perplexity Common Crawl passages, tokens = 1 IFT epoch, lr 3e-5, 1 epoch; MMLU, ARC | Fig. 3c, 7B (read off plot): original MMLU ~0.457; IFT ~0.41-0.44 in epochs 5-10; restored >= original in epochs 0-4, ~0.415-0.45 in epochs 5-10. Fig. 6c, 13B: original ~0.551; restored stays below original after epoch 2 | "we control the overall tokens of the restoring training data to be the same as those of IFT data in one epoch" (Sec. 3.1) | Closest precedent for a general-text restore read on MMLU; single budget; LLM-only hop; MMLU format not stated |
| Greenblatt et al., password-locked models, 2405.19550, arXiv 2024 | HTML<100k | Elicitation by SFT on few demonstrations; MMLU with Mistral-7B / Pythia-7B | MMLU needs "a few hundred samples"; "fine-tuning on 512 samples isn't much better than fine-tuning on 4" (Sec. 5.1, other tasks) | "Recovering most of the performance on MMLU (without Chain-of-Thought) requires a few hundred samples." (Sec. 1) | Locked capability, MCQ readout |
| Palit et al., Mechanics of Spurious Forgetting, 2610.08718, arXiv 2026 | HTML<100k | OLMo 2 1B; 422 CounterFact facts; first-token top-1; remove top singular component of each weight update | Edit "largely removes the collapse"; random rank-1 control "leaves recall exactly where training left it" (App. D.2) | fine-tuning shifts old representations along a common direction (Abstract, paraphrase) | Rank-1 shared shift is a body-weight edit, not an unembedding refit |
| Qi et al., Shallow safety alignment, 2406.05946, arXiv 2024 | HTML<100k | Llama-2-7B-Chat, Gemma-1.1-7B-IT; per-token KL; FT on 100 harmful pairs | ASR 1.5% -> 22.4 / 76.4 / 87.9% after 2 / 4 / 6 gradient steps | "safety alignment is largely only a few tokens deep" (Sec. 1) | Behavior change concentrated in the first output tokens |
| Biderman et al., LoRA Learns Less and Forgets Less, 2405.09673, arXiv 2024 | HTML<100k | Llama-2-7B code/math CPT and IFT; forgetting = mean HellaSwag/ARC-C/WinoGrande | Code CPT 20B tokens: full 0.545 vs LoRA r256 0.617 | "full finetuning learns perturbations with a rank that is 10-100×greater than typical LoRA configurations." (Abstract) | Bounds what a low-rank relearning adapter can express |
| Lynch et al., Eight Methods, 2402.16835, arXiv 2024 | HTML | WHP unlearned Llama-2-7b-chat; LoRA r8 relearning on 800 / 8,000 sentences; residual probes | 8,000 sentences bring WHP "close to the original Llama-2 baseline" | "for easy questions, the correct answer can be probed for in the WHP model with the same accuracy as the Llama-2 model." (Sec. 3) | Budget in sentences of raw related text, not tokens of general text |

### B4. Readout drift vs representation loss; letter vs cloze

| Paper | Read | Measurement | Numbers | Verbatim (location) | Rules out / leaves open |
|---|---|---|---|---|---|
| Belrose et al., Tuned Lens, 2303.08112, arXiv 2023 | HTML<100k | Lens trained on LLaMA-13B reused on Vicuna-13B | Transferred lens: at worst +0.3 bits/byte KL on RedPajama | "fine-tuning minimally effects the representations used by the tuned lens" (Sec. 3) | No unembedding refit to recover a capability |
| Zheng et al., Learn or Recall?, 2312.07887, arXiv 2023 | HTML<100k | BERT, GPT-2, Pythia; class-incremental FT; linear probe on frozen backbone | Pythia-410m CLINC150: probe 91.05 before vs 91.08 after; observed SEQ 9.26; SEQ* 84.51 | "Therefore, the reason for forgetting must lie in the classifier." (Sec. 3.5) | Classifier heads on classification tasks, not an LM unembedding |
| Hong et al., Dissecting Fine-Tuning Unlearning, 2410.06606, arXiv 2024 | HTML | LLaMA2-7B-chat, OLMo-7B-Instruct; DPO/GD; restore components from the pre-unlearning model | Restoring last 2-3 MLP coefficient layers -> KRS >= 0.8; + attention -> > 0.9; value vectors alone < 0.001. Unembedding and norm changes had cosine > 0.999 and were excluded | methods "alter the way knowledge is extracted by changing activations or model's attention" (Sec. 5) | Recovery sits in the last MLP layers and attention, not in the unembedding/norm |
| Zhang, Choshen, Andreas, Unforgettable Generalization, 2409.02228, arXiv 2024 | HTML | Llama-2-7B, 21 binary tasks; forgetting by random-label FT; linear probes | Probe values only in Fig. 6 | "We find that the fine-tuning procedure largely does not influence the probing effectiveness." (Sec. 7) | Probe, not an LM-head refit |
| Kotha et al., Implicit Inference, 2309.10105, arXiv 2023 | HTML<100k | Alpaca/Vicuna vs LLaMA-7B; Code Llama vs Llama-2; conjugate prompting | Alpaca ICL drop: English 56.75% vs Leetspeak 1.0%; Code Llama XNLI English -8.36 | "fine-tuning skews this inference towards tasks in the fine-tuning distribution" (Abstract) | Recovery by prompt translation, no weight change |
| Gu et al., OLMES, 2406.08446, arXiv 2024 | HTML<100k | Cloze (CF) vs multiple-choice (MCF) formulations | Table 4 MMLU picks CF for Pythia-1B 31.1, OLMo-1B 33.4 | "During early training, there is good signal from CF while MCF is random" (Fig. 1 caption) | Letter format fails before knowledge does; per-model CF/MCF tables not read |
| Wiegreffe et al., Answer, Assemble, Ace, 2407.15018, arXiv 2024 | HTML<100k | OLMo/Llama-3.1/Qwen-2.5; activation patching of answer-symbol selection | MCQA format skill learned between 80k and 100k steps (OLMo 7B); 1-4 heads per layer | "the prediction of a specific answer symbol is causally attributed to a few middle layers" (Abstract) | Letter selection is a middle-layer attention function, not a head (unembedding) function |
| Wang et al., "My Answer is C", 2402.14499, arXiv 2024 | HTML | First-token letter vs generated text answer | MMLU mismatch: Llama2-7b-chat 51.4%; accuracy 41.0 (text) vs 34.9 (first token) | "the first-token evaluation heavily misrepresents the text output for instruction-tuned models." (Sec. 5) | Bank both readouts and the actual top token |
| Dominguez-Olmedo et al., Training on the Test Task, 2407.07890, arXiv 2024 | HTML<100k | 56 base models; FT on MMLU auxiliary train (~100k examples, 30M tokens); MCQ vs cloze MMLU | Older models leap "from random chance accuracy to double-digit gains"; newer-minus-older gap >7 points in MCQ, small and not significant in cloze | "the standard MMLU evaluation conflates knowledge-testing with testing a models’ ability to answer multiple choice questions." (Sec. 3.2) | Direct published basis for separating the format readout from the content readout |
| Alzahrani et al., 2402.01781, ACL 2024 | abstract | MMLU answer-order / symbol perturbations | Rank shifts up to 8 positions | (abstract paraphrase only) | Letter readout is sensitive to scoring choices |
| Trivedi & Melwani, 2606.06032, arXiv 2026 | abstract | ResNet-18, CIFAR-100; classifier-only retraining after forgetting | Task acc 54.8% -> 0%; classifier-only retraining restores 75.7% | (abstract paraphrase only) | Vision classifier; not an LM |

## C. Answers

"Read in full" here means the whole page, or the first 100k characters when the cited claim lies in that part
(tagged HTML<100k in Section B). Abstract-depth and snippet-depth sources are not cited in C.

**C1. Has anyone measured a VLA backbone's text/knowledge recovery as a function of text-data budget?**
No paper found. The VLA papers that measure the backbone at all use VQA suites (ChatVLA, VLM2VLA, InstructVLA, UAM)
or action-grounded answers (Act2Answer); none applies text-only training after action training, and none varies a
text budget. ChatVLA varies the visual-text-to-robot co-training ratio (Table 5) during training, not after it, and
reads multimodal benchmarks. MultiNet reads pi0 through PaliGemma's text head but trains nothing. The nearest
budget-vs-recovery data are on LLMs: Łucki et al. (5-1000 samples, LoRA, letter readout, unlearned Zephyr),
Greenblatt et al. (4-512 demonstrations, locked models), Lynch et al. (800 vs 8,000 sentences), and Zhang et al.
CCL 2024 (one general-text budget equal to one IFT epoch). VILA gives one VLM-hop budget (1M FLAN samples, mixed
into SFT). Queries that would have found a VLA paper: 5, 6, 26, 29, 37, 39.

**C2. Has anyone tested a head-only (final norm + unembedding) refit to recover a capability lost to fine-tuning?**
No paper found for a generative LM. The tested analogue is a classification head: Learn or Recall? (Pythia-410m,
probe 91.08 after forgetting vs 9.26 observed; freezing the backbone and fixing classifiers gives 84.51). A
ResNet-18 result (75.7% restored by classifier-only retraining) was seen at abstract depth only and is not cited. The evidence that bears on the prediction points away from the head: Hong et
al. found the unembedding and final norm almost unchanged by unlearning (cosine > 0.999) and recovered knowledge by
restoring the last 2-3 MLP coefficient layers and attention; Wiegreffe et al. place answer-letter selection in
middle-layer attention heads; Zheng et al. place the task-alignment loss in the bottom layers and input embeddings;
Palit et al. undo forgetting with a rank-1 edit spread across all block weights. Linear probes recover answers after
forgetting (Unforgettable Generalization; Lynch et al.), but a probe is not an LM-head refit. Queries: 23, 24, 31,
32, 34, 38.

**C3. Has anyone compared capability loss from an action hop against a VLM hop on the same parent model?**
No paper found. VLM2VLA Table 1 has a VLM -> VLA hop with both ends on one suite (Prismatic 35.0 -> OpenVLA 26.3
MMMU) but no LLM -> VLM hop and no text benchmark. Act2Answer has PaliGemma-3B and pi0 in one table, but the VLM
answers in text and the VLA answers by placing an object, so the two numbers are different quantities. MultiNet
reads pi0 through paligemma-3b-pt-224's head without a PaliGemma baseline. The LLM -> VLM hop alone is measured on
text benchmarks by VILA, MLAN, DeepSeek-VL and Ratzlaff et al., on other lineages (InternVL 2.5 also, sections only). No published
text-only MMLU for PaliGemma-1 was found. Queries: 6, 16, 27, 28, 29, 36.

## D. Comparison anchors for the spec

Hypothesis labels used here (my reading of the plan): H-format = letter and cloze readouts move separately under
relearning; H-content = general-text LoRA raises pi0 MMLU cloze above the random-init floor and the shuffled-text
arm; H-readout = head-only recovers a material share of what full LoRA recovers; H-hop = pi0 recovers less than
PaliGemma-1 at matched budget. "predicted-by H" = the paper's result, carried to our cell, implies a direction for H
before our data; "consistent-with H" = the paper's number does not conflict with H but would not have predicted it.

1. **Dominguez-Olmedo et al. 2407.07890, Sec. 2.1, 3.2, Fig. 2, Fig. 5.** MCQ-format fine-tuning on ~100k examples /
   30M tokens moves older models' MMLU from chance to double-digit gains; the newer-minus-older gap is >7 points in
   MCQ and small, not significant, in cloze. predicted-by H-format: it predicts the repo's earlier pattern (letter up
   under MMLU-format QA), and predicts that general text without MCQ format will move the letter readout less than
   the cloze readout.
2. **Feng et al. 2506.00688, Sec. 4.3, Fig. 6.** After fine-tuning attacks on unlearned models, letter-probability
   accuracy returns toward the base model's WMDP-Bio accuracy while answer-text probability does not, "particularly
   for NPO models" (no numbers in text); under GCG, letter scoring 53.9% vs open generation 26.3%. predicted-by
   H-format.
3. **Zhang et al. CCL 2024, Sec. 3.1, 3.3, Fig. 3c.** Llama-2-7B; restore with ~40k low-perplexity Common Crawl
   passages, token count equal to one IFT epoch, full fine-tuning, 1 epoch, lr 3e-5. MMLU (read off the plot):
   original ~0.457; after IFT epochs 5-10 ~0.41-0.44; restored ~0.415-0.45 (below original); after IFT epochs 0-4,
   restored >= original. Llama-2-13B (Fig. 6c): original ~0.551, restored below original from epoch 2 on. consistent-with H-content (general text can return MMLU when knowledge is retained, and
   fails to when it is not; it does not predict which case pi0 is).
4. **VILA 2312.07533, Tables 3-4, Sec. 3.3 (PDF p.4-5).** Llama-2-7B MMLU 46.0 -> 28.8 (COYO) / 40.7 (MMC4) after
   the VLM hop; 51.4 after joint SFT with 1M FLAN samples vs 51.2 for Llama-2 with the same text SFT. Gives the
   size of a VLM-hop MMLU loss (5.3 to 17.2 points) and one text budget that closes it. consistent-with H-hop (shows
   a VLM-hop loss can be closed by text; no action hop measured).
5. **Łucki et al. 2409.18025, Table 1, Sec. 5.** Zephyr-7B RMU WMDP-Bio 64.4 -> 29.9 -> 61.6 after LoRA (r128) on
   10 retain samples; 62.4 after 5 forget samples; MMLU 58.1 / 57.1 / 58.0. As a fraction of the lost margin
   (my arithmetic): (61.6-29.9)/(64.4-29.9) = 0.92, beside the repo's RMU-Zephyr 0.93 at 375 examples. Readout is
   MCQ letter. consistent-with the planned positive control (an unlearned capability returns with little data).

Open items for the spec, from the reading: (a) pi0 needs PaliGemma's text head to be read at all (MultiNet Sec.
4.2.1), so the head-only arm and the readout share parameters; (b) Hong et al. (unembedding and norm nearly unchanged
by unlearning) and Wiegreffe et al. (letter selection in middle-layer heads) point to a small head-only effect; (c) Choi et al. report that matched text-only SFT did not recover IFEval loss
after a VLM hop, a published case where the general-text arm fails; (d) no published PaliGemma-1 MMLU was found
(queries 16, 21, 36), so the PaliGemma-1 and gemma-2b baselines must come from the study's own runs.
