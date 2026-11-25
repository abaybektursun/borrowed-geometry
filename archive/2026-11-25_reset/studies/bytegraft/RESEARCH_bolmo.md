# RESEARCH_bolmo: exact facts for the BYTEGRAFT spec

Date 2026-11-05. Facts only. No spec. Nothing was run. No weights, no tensor bytes.

Tags: `[source]` a named paper or card states it. `[code]` read in pinned code. `[metadata]` read from a config, a
safetensors header, a checkpoint `.metadata` file or the Hugging Face API. `[computed]` computed here from text or metadata.
`[inference]` my reading. `[estimate]` my number, not measured.

**Corrections to earlier study files are in "Facts that change the design".** The first three are urgent. FRAME.md uses CUTE
numbers from an older prompt format.

## Pins

| object | pin |
|---|---|
| `allenai/Bolmo-1B-Stage1` | `c5ac3c1b61f925518a1e5dbb4ea4ee67f38f1050` |
| `allenai/Bolmo-1B` | `452690a8cfab1dd1ec27b74f2667632f17a21b46` |
| `allenai/Bolmo-7B-Stage1` | `36da45293c742c597728e2d0f3498ac10667188b` |
| `allenai/Bolmo-7B` | `11586e083d5f02977045893f3a0f38e41fba1d0a` |
| `allenai/OLMo-2-0425-1B` | `a1847dff35000b4271fa70afc5db10fd29fedbdf` |
| `allenai/Olmo-3-1025-7B` (`main`) | `a81bae42db3975be1671e27b9c9a56da1a9f980f` |
| `allenai/dolma2-tokenizer` | `5292e5d6c0f40b67cc765fe41bec991cf4345b5c` |
| `allenai/bolmo_mix` (dataset) | `5ce37de09e1e755396e720eec16a8c7d3820e2ad` |
| `allenai/bolmo-core` (GitHub) | `2d8178b16ce73cd40ee31a8973d450defa1cdfef` |
| `bminixhofer/olmes` (GitHub, fork head) | `b501f11170b8dff82ce96761be05d16fdf87b993`, 2026-10-07 |
| `Leukas/CUTE` (GitHub) | `4238eaa301abb698d8850f42297564362d4e9032` |

`modeling_bolmo.py`, `configuration_bolmo.py`, `tokenization_bolmo.py` and `utils_bolmo.py` have equal md5 across all four
Bolmo repos. `modeling_bolmo.py` also equals `src/olmo_core/nn/bolmo/hf/modeling_bolmo.py` in `bolmo-core` [computed]. Line
numbers below use that one file.

Papers. arXiv 2512.15586 v2 (9 Feb 2026) is the copy earlier files read. The published version is Minixhofer et al.,
"Retrofitting language models to operate over bytes", Nature 658, 915-922, online 2026-10-07, open access. **The two differ on
character scores.** "Nature" below means the published version, read here for the first time at table level. Extended Data
tables are images, read by eye from `ed_tab1.jpg` to `ed_tab6.jpg`.

Evidence copies. All under
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/bolmo_research/`:
`hf/` (configs, code, READMEs, `.metadata`), `gh/` (bolmo-core, olmes, CUTE, transformers, lm_eval excerpts), `nature/` (text, ED tables, Supplementary, peer-review file),
`ds/cutestyle/` (`train_words.txt`, `train_rand_words.txt`, `train_sentences.txt`, `summary.json`), `headers_1b.json`, `*.dcpkeys.json`, `shapes_*.json`, `paper.txt`. Scripts are in
`scratchpad/bolmo_scripts/`.

---

## Q1. Stage 2, exactly

**Answer: every parameter was trainable in Stage 2, on 39.3B tokens of `bolmo_mix`, with AdamW at half the local learning rate on
the body. No intermediate checkpoint is public.**

### What changed

Final `olmo_core/model_and_optim/.metadata` lists an Adam state (`exp_avg`, `exp_avg_sq`, `step`) for every model parameter:
263 of 263 named tensors at 1B, 439 of 439 at 7B [metadata]. Parsed with `pickletools` and a restricted unpickler; no downloaded code ran.

| group | HF name | OLMo-core name | Stage 2 trainable | peak LR 1B | peak LR 7B | weight decay |
|---|---|---|---|---|---|---|
| body | `model.layers.*` | `blocks.*` | yes | 2.6e-5 | 1.83e-5 | 0.1 |
| subword table | `model.local_encoder.subword_embedding` | `local_encoder.expanded_embeddings` | yes | 5.2e-5 | 3.66e-5 | 0 |
| byte embedding | `model.local_encoder.byte_embedding` | `local_encoder.embedding` | yes | 5.2e-5 | 3.66e-5 | 0 |
| rest of encoder | `model.local_encoder.layers.*`, `post_last_block_norm`, `out_projection` | same stems | yes | 5.2e-5 | 3.66e-5 | 0.1 |
| boundary predictor | `model.local_encoder.boundary_predictor_module.*` | same | **yes** | 5.2e-5 | 3.66e-5 | 0.1 |
| decoder | `model.local_decoder.*` | same stems | yes | 5.2e-5 | 3.66e-5 | 0.1 |
| head | `lm_head` | `lm_head.w_out` | yes | 5.2e-5 | 3.66e-5 | 0.1 |
| final norm | `model.norm` | `lm_head.norm` | yes | 5.2e-5 | 3.66e-5 | 0.1 |

**The boundary predictor was not held fixed during training, although the script tries to fix it.** `train_stage2.py:314-317` sets `freeze_params` to
`boundary_predictor.*` with the comment "temporary". Matching is `fnmatch` on the full name (`nn/transformer/config.py:449-452`).
The real name is `local_encoder.boundary_predictor_module...`, and `fnmatch` returns False on it [computed]. The Adam state for it
exists in both final checkpoints [metadata]. It did start from Stage 1 weights: `swap_param_keys` skips a mapped key that is absent
from the checkpoint (`distributed/checkpoint/__init__.py:734`) [code].

The body LR override `blocks.*` does not match `local_encoder.blocks.*` or `local_decoder.blocks.*` [computed]; those stay at the
local LR.

Stage 1 trained only 87 named tensors, the local parts and head, with the body held fixed (`freeze_params: ['blocks*', 'teacher*']`)
[metadata]. The HF safetensors shards of Stage 1 and final differ by LFS hash on every shard at both sizes [metadata].

### Loss, data, schedule

| item | value | source |
|---|---|---|
| loss | `CE + 4 × boundary BCE` (`losses=[ce,boundary]`, `loss_weights=[1,4]`) | launch scripts; both run configs |
| CE target | fused class `byte + 260·boundary`, using the predicted boundary mask | `model.py:2005-2008` |
| boundaries in Stage 2 | predicted, `teacher_force_boundaries=false`, `boundary_threshold=sample:0` | run configs |
| debiasing, teacher | `do_alm_debiasing=false`, `skip_teacher=true` | run configs |
| start point | Stage 1 checkpoint | `train_stage2.py:517-549` |
| steps | 150,000 | launch scripts; 1B run config; Nature ED Table 4 |
| batch | 64 instances of 4,096 tokens, `global_batch_size=1572864` bytes (24,576 per instance) | scripts, configs |
| tokens | 150,000 × 64 × 4,096 = 39.32B, about 172.9B bytes | [computed], ED Table 4 |
| schedule | `LinearWithWarmup`, warmup_fraction 0.1 (15,000 steps), from 0 to peak, then linear to 0 | run configs |
| optimizer | AdamW, betas 0.9, 0.95, eps 1e-8, weight decay 0.1, `max_grad_norm=0.5` | run configs |
| dtype | stored F32; FSDP `param_dtype=bfloat16`, `reduce_dtype=float32`; flash attention in BF16 (`model.py:2558`) | run configs, code |
| seeds | `init_seed=12536`, `data_loader.seed=1234` (Stage 1 loader seed 0) | run configs |
| data paths | `paths: []`, `data_sources.txt` not public | run configs. Exact data order cannot be rebuilt |

The launch scripts differ between 1B and 7B only in `OLMO_ARCH`, LRs, `rank_microbatch_size` (98304, 49152) and local widths (2048,
2816; 4096, 5504) [computed by diff]. The 7B final `olmo_core/config.json` has an empty `trainer` block, so its steps come from the
script and paper, not its config [metadata].

### `allenai/bolmo_mix`

Card `[source]`, shares `[computed]`. 172.7B tokens in total. Training used 22.8% of it.

| source | tokens | share |
|---|---|---|
| Common Crawl | 121.0B | 70.06% |
| StackEdu | 26.3B | 15.23% |
| olmOCR Science PDFs | 19.9B | 11.52% |
| FineMath 3+ | 4.1B | 2.37% |
| arXiv | 1.3B | 0.75% |
| Character Understanding | 75.5M | 0.044% |
| Wikipedia and Wikibooks | 64.6M | 0.037% |

Files: 6,579, 138.08 GB compressed [metadata]. Expected character tokens seen in Stage 2: about 17M, if sampling is proportional
[computed, assumption].

Compare Olmo 3's mid-training mix: 100B tokens, 20% code, 19% math (`Olmo-3-1025-7B` card). Stage 2 trained a mid-trained body on a
mix with 2.4% FineMath [source]. See fact F9.

### Stage 1 mismatches with the paper

- Nature ED Table 4 and arXiv Table 8 give Stage 1 betas 0.9, 0.95. Both Stage 1 run configs say 0.9, 0.999 [metadata].
- 1B Stage 1 config has `do_alm_debiasing=false` and `max_sequence_length=6144`. The launch script says `true`; the paper says
  24,576 bytes [metadata]. 7B Stage 1 has `true` and 24,576.

### Intermediate checkpoints

None public. All four repos have one branch, no tags [metadata]. `Bolmo-1B` has 17 commits and `Bolmo-7B` has 11. Across the commits
sampled, each shard keeps one LFS hash, including the 2026-10-07 re-export [metadata]. Runs saved every 30,000 steps, but those are
not in any repo found. A Hugging Face search for `bolmo` shows only the four Ai2 repos and third-party fine-tunes.

---

## Q2. Published scores

**Answer: at 1B there is no published trade-off between Stage 1 and final. Final is at or above Stage 1 on all nine shared tasks. The
only 1B trade-off is against token OLMo 2 1B, and the best second skill is DROP (43.1 against 52.7). No source gives any Stage 1
score at 7B.**

### 7B, Nature Table 1 (current) and arXiv v2 Tables 1, 4

| task | format | Bolmo-7B-Stage1 | Bolmo-7B | Olmo 3 7B | Olmo 3 CT |
|---|---|---|---|---|---|
| CUTE, **Nature** | greedy | not published | **80.9** | **54.7** | **74.6** |
| CUTE, arXiv v2 | greedy | not published | 78.6 | 56.9 | 72.9 |
| EXECUTE, **Nature** | greedy | not published | **75.4** | **53.8** | **66.9** |
| EXECUTE, arXiv v2 | greedy | not published | 71.6 | 55.1 | 69.2 |
| Math | generation | not published | 48.9 | 55.3 | 49.8 |
| GSM8K pass@1 | generation | not published | 68.0 | 73.1 | 67.6 |
| MATH pass@1 | generation | not published | 29.8 | 37.5 | 32.0 |
| DROP Gen2MC MC | likelihood | not published | 59.1 | 62.5 | 61.1 |
| DROP GenQA F1 | generation | not published | 65.2 | 71.5 | 65.0 |
| NaturalQs Gen2MC MC | likelihood | not published | 65.9 | 69.6 | 66.6 |
| CoQA Gen2MC MC | likelihood | not published | 90.0 | 92.9 | 90.2 |
| MMLU STEM | likelihood | not published | 57.0 | 59.5 | 57.7 |
| MMLU Humanities | likelihood | not published | 67.2 | 69.2 | 68.2 |
| Lambada | greedy | not published | 71.1 | 68.0 | 69.9 |
| HumanEval pass@1 | generation | not published | 40.6 | 49.0 | 42.4 |
| suite mean, Nature | | not published | 62.5 | 62.3 | 61.9 |

The peer-review file (Nature MOESM2) settles why CUTE moved. The authors state the formatting changed from a chat style to a base-model
style, and "The model is exactly the same across both versions" [source]. DS 1000 pass@1 moved 14.9 to 15.3 for a separate reason.

Byte margin against CT on Nature numbers: CUTE 6.3, EXECUTE 8.5 [computed]. The older figures were 5.7 and 2.4.

Olmo 3's own card disagrees on one relevant row: DROP Gen2MC MC 67.3 against 62.5 here, and Math 54.7 against 55.3 [source].

### 1B, Nature ED Tables 3 and 6

| task | format | OLMo 2 1B | Bolmo-1B-Stage1 | Bolmo-1B | final − token |
|---|---|---|---|---|---|
| **CUTE, Nature** | greedy | **23.6** | **26.2** | **57.2** | +33.6 |
| CUTE, arXiv v2 | greedy | 27.5 | 28.8 | 60.0 | +32.5 |
| ARC | RC | 61.4 | 56.2 | 59.0 | −2.4 |
| MMLU | RC | 40.4 | 34.6 | 37.2 | −3.2 |
| CSQA | RC | 66.0 | 61.9 | 64.2 | −1.8 |
| HellaSwag | RC | 68.9 | 61.4 | 67.0 | −1.9 |
| WinoGrande | RC | 65.2 | 65.0 | 65.7 | +0.5 |
| SocialIQA | RC | 55.1 | 51.7 | 54.7 | −0.4 |
| PiQA | RC | 76.4 | 71.9 | 74.9 | −1.5 |
| Basic Skills | RC | 72.9 | 69.0 | 73.3 | +0.4 |
| **DROP** | RC | **52.7** | not published | **43.1** | **−9.6** |
| Jeopardy | RC | 76.4 | not published | 69.6 | −6.8 |
| NaturalQs | RC | 46.8 | not published | 40.9 | −5.9 |
| SQuAD | RC | 87.4 | not published | 83.4 | −4.0 |
| SciQ | RC | 87.5 | not published | 85.0 | −2.5 |
| SciRIFF | RC | 85.0 | not published | 82.5 | −2.5 |
| MedQA | RC | 28.0 | not published | 26.1 | −1.9 |
| QASPER | RC | 64.0 | not published | 63.0 | −1.0 |
| MedMCQA | RC | 31.1 | not published | 30.5 | −0.6 |
| ProtocolQA | RC | 27.8 | not published | 27.8 | 0.0 |
| DBQA | RC | 25.2 | not published | 26.5 | +1.3 |
| CoQA | RC | 77.4 | not published | 81.7 | +4.3 |
| Lambada | greedy | 60.1 | not published | 65.2 | +5.1 |
| suite mean | | 58.1 | not published | 58.1 | 0.0 |

The Stage 1 column is the row "End, NC(F), learned boundaries". That is the setting of `Bolmo-1B-Stage1`, whose run name ends `fb_1114`.
Whether it is that exact checkpoint is not established. Oracle boundaries give CUTE 27.0 at the same setting.

OLMo 2 1B has no published base-model GSM8K or MATH score in these sources. Its card's GSM8K 68.3 and MATH 20.7 are for the instruct
model [source].

### Is 1B usable as rehearsal?

**Plainly: the 1B pair has no published two-skill trade-off between Stage 1 and final.** On all nine shared tasks final ≥ Stage 1. A
split of Δ at 1B can aim at "above both" only if Stage 1 beats final on some skill, and no published number shows that.

- 1B is a valid one-skill rehearsal now: CUTE 26.2 to 57.2.
- 1B is a two-skill rehearsal only if `Bolmo-1B-Stage1` beats 43.1 on DROP RC with room. This is one measurement.
- Expected room `[inference]`: Stage 1 falls below token by 0.2 to 7.5 points on the nine shared tasks. Applied to 52.7, that gives
  45.2 to 52.5 on DROP, so 2.1 to 9.4 points above final. The same arithmetic gives Jeopardy −0.7 to +6.6 and NaturalQs −1.6 to +5.7.
- DROP RC cost: 251 MB forward bytes, 8,380 items, SE about 0.54 points unpaired [computed].
- If Stage 1 is at or under about 44 on DROP, 1B rehearses the machinery only. Then the second skill must be measured on the token
  parent, which sits in a different interface.

Same risk at 7B `[inference]`: the math loss is shown only against token models. Stage 1 math could lie below final, since Stage 1
at 1B lost 3.6 points of average to boundary errors (58.9 to 55.3, ED Table 6). Then Stage 1 holds no math to give. Stage 1 GSM8K and MATH at 7B are the first
numbers needed.

Extra pairs in Nature Table 1 [source]:

| pair | CUTE byte / source | Math byte / source |
|---|---|---|
| Bwen 8B / Qwen3 8B | 87.2 / 66.9 | 60.2 / 68.2 |
| Blama 8B / Llama 3 8B | 87.9 / 58.3 | 30.4 / 35.8 |

---

## Q3. Evaluation stack

**Answer: published numbers come from OLMES, reachable through the fork `bminixhofer/olmes`. Every 1B task and CUTE, EXECUTE, all MC
tasks, Lambada, HellaSwag, WinoGrande and Basic Skills RC at 7B need no generation. GSM8K, MATH, code and the five GenQA tasks do.**

### Which harness

| path | `model_type` | file | batch | dtype default | use |
|---|---|---|---|---|---|
| HF wrapper | `hf_bolmo` | `oe_eval/models/eleuther_huggingface_bolmo.py` | any | `auto`, so F32 | the documented path |
| baseline wrapper | `byte_level_lms` | `eleuther_byte_level_lms.py` | 1 only, `:248` | BF16 | added at head |
| OLMo-core | `olmo_core` | `eleuther_olmo_core.py` | any | BF16, but forced to F32 when the path holds `hnet` (`TEMP DEBUG`) | needs `bolmo-core` installed |

Fork commits: `cd451e3` adds `hf_bolmo`. `5fe45c5` adds suites. `2e7748c` (2026-03-12) adds CUTE and EXECUTE, and the maintainer writes in
`bolmo-core` issue 6 that this "fully reproduces" the paper's benchmark. `380d7e6` (2026-06-17) adds generation. `b501f11`
(2026-10-07, Nature's date) adds `byte_level_lms` and the base-model CUTE format.

**`b501f11`'s `cute.py` is the Nature format; `2e7748c`'s is the arXiv v2 format `[inference from the peer-review response and commit
dates]`.** Use `b501f11` for Nature numbers.

Nature Methods says completions came from PyTorch 2.8 and vLLM 0.11.0 "whenever available", with byte-model generation in `bolmo-core`
[source]. So the published 7B generation numbers likely came through the OLMo-core path, not `hf_bolmo` `[inference]`. HF generation
was added to the fork four months after arXiv v2.

### Exact commands

```
git clone https://github.com/bminixhofer/olmes; git -C olmes checkout b501f11170b8dff82ce96761be05d16fdf87b993
# 1B full suite, CUTE included
olmes --model allenai/Bolmo-1B --revision 452690a8cfab1dd1ec27b74f2667632f17a21b46 \
  --model-args '{"max_length": 16384, "trust_remote_code": "true", "model_type": "hf_bolmo", "add_bos_token": "true"}' \
  --task bolmo1b --batch-size 32 --output-dir workspace
# one task: --task cute, --task execute, --task "drop:rc::gen2mc:xlarge"
```

Base command is from the `bolmo-core` README and issue 6. I added `--revision`, which the CLI accepts (`launch.py:63`). Suites are at
`oe_eval/configs/task_suites.py:980` (`bolmo1b`) and `:1009` (`bolmo7b`). OLMES does not pin dataset revisions by default; the task
config takes a `revision` key (`default_configs.py:55`). Pin these by sha.

### Tasks

| task | OLMES key | dataset @ sha | split, items | shots | request | generation settings | metric |
|---|---|---|---|---|---|---|---|
| CUTE | `cute` | `leukas/cute` @ `34e3d23` | all 14 dataset splits, 14,000 | 4, inside each prompt | likelihood | none | `greedy_acc` |
| EXECUTE | `execute` | `benjamin/execute` @ `8b1170d` | 14 languages, 172,371 rows, about 167,988 after dropping `extra_*` [computed] | 4, inside | likelihood | none | `greedy_acc` |
| Lambada | `lambada` | `EleutherAI/lambada_openai` @ `900124b` | test, 5,153 | 0 | likelihood | none | `greedy_acc` |
| DROP RC (1B) | `drop:rc::gen2mc:xlarge` | `allenai/drop-gen2mc` @ `33191cc` | validation, 8,380 | 5, `OLMES:drop_mc` | likelihood, 4 choices | none | `acc_per_char` |
| DROP MC (7B) | `drop:mc::gen2mc:xlarge` | same | same | 5 | likelihood, letters | none | `acc_raw` |
| Jeopardy RC | `jeopardy:rc::gen2mc:xlarge` | `allenai/jeopardy-gen2mc` @ `0bbd389` | test, 2,099 | 5 | likelihood | none | `acc_per_char` |
| NaturalQs RC | `naturalqs:rc::gen2mc:xlarge` | `allenai/nq-gen2mc` @ `a7e5537` | validation, 3,293 | 5 | likelihood | none | `acc_per_char` |
| SQuAD RC | `squad:rc::gen2mc:xlarge` | `allenai/squad-gen2mc` @ `e80f601` | validation, 10,205 | 5 | likelihood | none | `acc_per_char` |
| Basic Skills RC | `basic_skills:rc::olmes` | `allenai/basic-skills` @ `faf63e9` | validation, 6 subtasks | 5 | likelihood | none | `acc_per_token` |
| DROP GenQA (7B) | `drop::xlarge` | `EleutherAI/drop` | validation, limit 10,000 | 5, `OLMES:drop` | generation | temp 0, `max_gen_toks` 100, stop `Passage:`, `Question:`, `\n\n` | F1 |
| GSM8K (7B) | `gsm8k::olmo3:n8:v2` | `openai/gsm8k` @ `740312a`, `main` | test, 1,319 | 8, `STD:GSM8k` | generation, 8 repeats | sample, temp 0.6, top_p 0.6, `max_gen_toks` 512, stop `Question:`, `</s>`, `<\|im_end\|>`, `\n\n` | `pass_at_1` |
| MATH (7B) | `minerva_math::olmes:n4:v2` | `EleutherAI/hendrycks_math` @ `21a5633` | test, 7 subtasks, 5,000 | 4, `Minerva:MATH:fixed` | generation, 4 repeats | sample, temp 0.6, top_p 0.6, `max_gen_toks` 1024, stop `Problem:`, `\n\n` | `pass_at_1`, macro over subtasks |

Sources: `oe_eval/configs/tasks.py:491-503, 670, 770, 4709`, `oe_eval/tasks/oe_eval_tasks/*.py`, Nature ED Tables 1, 2.

Notes.
- Temperature and top-p act on all 512 fused classes (ED Table 1 note).
- `pass_at_1` averages over repeats (`metric.py:648-714`) [code].
- `acc_per_token` means per byte on a byte model and per token on a token model. Same task, different unit (`metric.py:233-240`).
- `--batch-size` and `limit` change nothing else; `limit` draws by `random_subsample_seed=1234`.
- `allenai/basic-skills` runs a dataset script (`basic-skills.py`), so `trust_remote_code` is needed. Run on an instance only.
- ARC, CSQA and CoQA are RC (pmi) in ED Table 2, which adds unconditioned requests [inference].
- Fork head also changes Basic Skills choices (adds `\n\n`) and the CoQA prompt (trailing space). Nature's values for those tasks equal arXiv's. Which commit matches them is
  not established.
- The token run's `--model-args` for OLMo 2 1B are not stated in any source.

### CUTE request, byte by byte

From `cute.py` at the fork head, for `spell` on "the":

```
context:      Spell out the word " alphabet ". Answer: " a l p h a b e t "\nSpell out ... tongue ". Answer: " t o n g u e "\nSpell out the word " the ". Answer: "
continuation: ␠t␠h␠e           (no leading space for Yes/No tasks; closing quote is not scored)
```

It strips the instruction, the numbers `1.` to `4.` and `Question:`. `extra_*` categories are skipped.

### How a byte model goes through it

From `eleuther_huggingface_bolmo.py`.

1. `tok_encode` prepends BOS (id 1) when `add_bos_token` is set (`:206`).
2. `continuation_enc` gets two extra newlines (`:417`). After `[:-1]`, one newline stays in the input, so the predictor can look ahead
   past the last answer byte.
3. Right padding with id 0 (`:465`). `_model_call` runs `self.model(inps).logits`, with **no attention mask** (lm_eval 0.4.3
   `huggingface.py:802`).
4. Logits are folded (`:514-518`): `p(byte) = p(byte, no boundary) + p(byte, boundary)`.
5. `greedy_acc` is true if the fold's argmax equals every continuation byte, with true bytes as input. One forward per item.

**Consequence: step 3 lets the boundary mask read the target.** See Q5.

### Forward bytes per item

Sampled 200 rows per CUTE split and 360 DROP rows [computed]. Bytes include prompt, answer, BOS and one newline.

| task | bytes per forward | forwards per item | full set |
|---|---|---|---|
| CUTE | 368 mean (230 `contains_char` to 550 `ins_word`) | 1 | **5.15 MB** |
| Lambada | about 335 | 1 | 1.7 MB |
| EXECUTE | not measured; 370 on English | 1 | about 60 to 120 MB [estimate] |
| DROP RC | 7,488 (few-shot block 6,204) | 4 | **251 MB** |
| GSM8K | prefill about 2,500, then decode | 8 | 26 MB prefill, 3.2 to 6.4 MB decoded |
| MATH | prefill about 2,000, then decode | 4 | 40 MB prefill, 7 to 14 MB decoded |

A 300-item dev read is 110 KB on CUTE and 9 MB on DROP [computed]. That closes the disagreement in FRAME §9: both agents were right,
on different tasks.

**Generation is the cost.** Nature reports about 125 bytes/s greedy decoding for Bolmo 7B at batch 1 on H100 [source]. So at batch 1
[computed from gold lengths, 305 and 358 bytes mean, and up to twice that]: full GSM8K 7 to 14 GPU-h, full MATH 16 to 32 GPU-h. A
200-problem, 1-repeat GSM8K read is about 0.18 GPU-h, SE 3.3 points.

No-generation math proxies that exist in OLMES: `minerva_math_*:bpb::olmes` (gold solution likelihood), `basic_skills_arithmetic:rc::olmes`,
MMLU math subjects. None has a published Bolmo number. Their link to `pass_at_1` is not established.

### Max length and generation behavior

- `max_length: 16384` is in bytes for `hf_bolmo`. No sampled DROP item reaches it (longest context 5,500 + 6,204).
- **`max_gen_toks` in `hf_bolmo` is not the cap it looks like.** `generate` passes only the continuation to `MaxLengthCriteria`
  (`modeling_bolmo.py:1463`), while `max_length` was set to prompt plus new tokens (`:1304-1311`, transformers `utils.py:1667`). So the
  byte cap is about **prompt bytes + `max_gen_toks`**. A GSM8K item may run to about 3,000 bytes before a cap. The README line
  "`max_new_tokens` is the amount of bytes to generate" holds only for an empty prompt.
- In the OLMo-core path the cap is in tokens: "max length *in tokens*, not bytes" (`generation_module.py:1080`), compared on patches at
  `:1192`.
- Stop strings are checked on the continuation only (`eleuther_huggingface_bolmo.py` `_model_generate`).

### Custom tokenizer behavior

- `AutoTokenizer` needs `trust_remote_code`, and at init loads `allenai/dolma2-tokenizer` over the network (`tokenization_bolmo.py`,
  `original_identifier`). For a kernel with no network, snapshot it and set that field to the local path; the code then uses `local_files_only`.
- Byte id = byte + 4. Specials: 0 `<pad>`, 1 `<bos>` (also EOS), 2 `<eos>`, 3 `<bpe_token_end>`.
- Encoding runs Dolma2 BPE, then maps each token to bytes. Literal `<bos>` in text is treated as a special token [inference].
- `padding_side="left"` by default.

---

## Q4. CUTE in detail

**Answer: CUTE's test words are the 1,000 most frequent words of 3+ letters. Bolmo's training words are the next 150,000 of the same
list. The training data is public. Every common real word is used up, so a fresh set must use rare words or strings, and that changes
difficulty.**

### Tasks and items

14 tasks, 1,000 items each. Character: `spell`, `spell_inverse`, `contains_char`, `ins_char`, `del_char`, `sub_char`, `swap_char`. Word:
`contains_word`, `ins_word`, `del_word`, `sub_word`, `swap_word`. Similarity: `orth`, `sem`.

| part | how built | source |
|---|---|---|
| word list | `data_gen/unigram_freq.csv`, 333,333 rows, derived from the Google Web Trillion Word Corpus | CUTE paper App. C, repo |
| character items | first 1,000 words with length ≥ 3 (ranks 0 to 1,068); rule applied | `gen_char_tasks.py` |
| word items | TinyStories validation sentences, 3 to 10 words, ending `.!?`, no `"`, shuffled seed 0 | `gen_word_tasks.py` |
| `orth`, `sem` | fastText plus Levenshtein thresholds | `gen_sem_orth.py` |
| few-shot | 4 fixed examples per task (alphabet, hello, zebra, tongue for character tasks) | dataset rows |
| random variants | `data/*_rand.tsv`, 7 tasks, 1,000 rows, random consonant strings | repo |

CUTE's README warns that regenerating does not give the published files, since an old seeding bug was fixed. `gen_char_tasks.py`
still calls `random.choice(list(set(word)))`, which depends on hash order. Use `sorted(set(word))`, and save the output file.

CUTE paper: random consonant strings use 1.6 characters per token against 5.4 for the word list [source].

### Bolmo's training templates (App. C)

**Public.** `allenai/bolmo_mix`, file `data/cute_style_character/shard_00000000.jsonl.zst`, 56,780,733 bytes, config name
`cute_style_character`. JSONL with `id`, `text`, `source: CUTE` [metadata]. I streamed it once through a counter and kept only derived
word lists. Results [computed]:

| fact | value |
|---|---|
| documents | 2,849,928 |
| tokens | 75.5M by card, 26.5 per document |
| tasks | **19**: the 7 character tasks, their 7 `_rand` versions, the 5 word tasks; about 150,000 each |
| absent tasks | `orth`, `sem` |
| format | zero-shot: `Question: Spell out the word " organization ".\nAnswer: " o r g a n i z a t i o n ".` |
| words | 149,998 distinct, all in `unigram_freq.csv`, ranks 1,069 to 151,701 |
| overlap with test words | 0, confirms the paper |
| `_rand` strings | 150,000 drawn, 144,594 distinct, consonants only, with the word list's length distribution |
| overlap with `spell_rand` test strings | 105 of 1,000 |
| sentences | 133,409 distinct |
| **overlap with test sentences** | **160 of 1,000** on `contains_word` |

Two points the paper does not say. The training set contains random-string tasks, so random strings are a trained class. And word-level
test sentences do overlap training text, unlike test words.

### Exact fresh-word recipe

Pool [computed], from `unigram_freq.csv` minus training and test words, length ≥ 3: 181,633 entries, many typos or foreign words (`gooek`,
`fakultet`). Intersected with `dwyl/english-words` `words_alpha.txt` at `20f5cc9b3f0ccc8ce45d814c532b7c2031bba31c` (370,105 words):
**26,713**. Another 273,801 dictionary words sit outside the unigram list entirely.

Steps.

1. Exclude: CUTE test words, `train_words` (149,998), `train_rand_words`, CUTE `*_rand` strings.
2. Sample with a secret seed held outside the kernel, matching the test length histogram: 3:112, 4:221, 5:207, 6:145, 7:132, 8:93, 9:45,
   10:25, 11:11, 12:5, 13:3, 14:1. The pool holds only 63 words of length 3, so fill length 3 from dictionary words outside the unigram
   list, or state the reweighting.
3. Apply the rules of `gen_char_tasks.py` with `sorted(set(word))`. Random letters come from the same secret seed.
4. Word tasks: fresh sentences under the same filter, excluding the 133,409 training sentences and the 1,000 test sentences. Insert words
   from the held-out word list. `gen_word_tasks.py` needs `sentence_splitter` and `sacremoses`.
5. Use the published prompts: same 4 few-shot examples per task, through the same `_process_doc` transform. Few-shot words are not
   changed.
6. Drop `orth` and `sem`: they need fastText and are not rule-computed. 12 tasks × 1,000 = 12,000 items, about 4.4 MB.
7. Optional third stratum: random consonant strings of length ≥ 5, where the training coverage is under 1% (3 letters 75%, 4 letters 12%).
8. Store items with sha256 outside the kernel. Rescore every reference on these items, and also on the published 14,000.

Registered failing input: a program that memorizes all 14,000 published answers must score 100 on the published set and its base value
on the held-out set.

### Difficulty risks

| risk | size [computed] | effect |
|---|---|---|
| frequency | test words ≥ 75.9M counts; fresh dictionary pool 12,711 to 30.7M, median rank 226,705 | models may know spellings of common words by rote; fresh set removes that |
| token count | rare words split into more tokens | token models see more of the spelling; the token-byte gap can shrink |
| length | test mean 5.68, training 7.25 | match lengths |
| trained class | `_rand` tasks in training | a random-string stratum favors models trained on it, so Bolmo and CT |
| zero-shot against 4-shot | training has no few-shot block | unchanged by this recipe |
| format | the published format change moved scores 1.3 to 3.9 points, in both directions by model | keep one format |
| dropping `orth`, `sem` | 2 of 14 tasks, untrained | rescore the published set on the same 12 tasks for comparison |

SE on 12,000 items at p = 0.6 is 0.45 points. Items cluster by word, so use a word-level bootstrap.

---

## Q5. Forward path

**Answer: boundaries are deterministic and read one byte ahead. A plain forward's logit at t already knows one bit about byte t+1. Correct
code length is the fused 520-way cross-entropy, unfolded.**

All lines are `modeling_bolmo.py` unless named.

### Bytes to patches

1. Input `x_0 = <bos>`, then byte ids.
2. `expand_byte_ids` gives, per position, the longest Dolma2 token that is a suffix of the bytes so far (`tokenization_bolmo.py`). Causal.
   Pure Python, per byte (`:1046-1048`).
3. `e_t = byte_embedding(x_t) + subword_embedding(suffix_t)` (`:655-661`).
4. One `BolmoLocalLayer`: norm, mLSTM, add; norm, MLP, add (`:579-596`). Then `post_last_block_norm` (`:740`). Causal.
5. Boundary score (`:385-400`): `p_t = (1 − cos(q(h_t), k(h_{t+1}))) / 2`. `p_0` forced to 1. The last `lookahead` positions forced to 0.
6. `boundary_threshold="sample:0"`: `z_t = p_t > 0.5` (`utils_bolmo.py`). Lookahead 1 (`config.json`).
7. `_pool` keeps `h_t` where `z_t = 1` (`:663-695`). `out_projection` makes the patch vector (`:767`).
8. Body (`self.layers`), with patch index as position (`:1067-1068`).
9. `_depool` (`:850-880`): `h = in_projection(h_byte) + initial_norm(patch output at cumsum(z)_t − 1)`. Four local layers.
10. `model.norm`, then `lm_head`, 520 outputs (`:1141`, `:1223`).

### Boundary controls

- **Deterministic.** `sample:0` is a threshold, so no seed is used. `sample:1` would be Bernoulli. Floating-point changes near 0.5 can
  flip a boundary, so dtype can change the parse [inference].
- **`boundary_mask`** (`:1034`, passed at `:1053`) replaces the predictor. Bool, [B, L], True at the last byte of each patch, position 0
  True. For a canonical parse: `tokenizer.get_tokens_and_patch_lengths(token_ids, add_bos=True)`, cumulative sum minus 1.
- Decoding uses a second boundary source: the head's fused class (`:1442-1446`). The predictor runs only over the prefill. So there are
  two parses: prefill by predictor, decode by head.
- Stage 2 trained the head to predict the predictor's output, not the tokenizer's (`model.py:2005-2008`, `teacher_force_boundaries=false`).

### Head classes

| class k | meaning |
|---|---|
| 0 to 3 | specials, next symbol, no boundary |
| 4 to 259 | byte k−4, no boundary after it |
| 260 to 263 | specials with boundary |
| 264 to 519 | byte k−264, **a boundary follows it** |

`logits[t]` is the joint over `(x_{t+1}, z_{t+1})` given `x_{≤t}, z_{≤t}` [code; Supplementary "Exactness of the Stage 1 objective"].

### Causal or not

Local models and body are causal in bytes. **The boundary is not.** In a plain forward, `z_t` depends on `x_{t+1}`, and it decides what the
decoder receives at t. So `logits[t]` carries one bit about its own target. This holds in OLMES scoring too. The paper limits this to one
bit by using a hard mask (§3.1.1). It is real but bounded.

In `generate`, the same bit comes from the head at t−1 and the run is causal. The last prefix byte is rolled back and force-decoded to get it
(`:1293-1297`, `:1383-1397`).

### `eval_add_boundary_logp`

**This flag does nothing for these models.** It sits in `student_forward` in the `else` branch taken only when boundaries are not fused
(`model.py:2576-2596`). All four run configs have `fuse_boundaries: true` [metadata]. It is absent from the HF code. BRAINSTORM_attack B4
reaches the right worry for the wrong reason: the term is lost by the fold (`model.py:2579-2583`; OLMES `:514-518`), not by this flag.

### Correct byte-level code length

```
L(x) = − Σ_{t=0}^{n−1} log2 softmax(logits[t])[ x_{t+1} + 260·z_{t+1} ]      # x in model ids, softmax over all 520 classes, no fold
bits per byte = L(x) / n
```

- `z` is any parse sent with the bytes. Use the predictor's, with one extra byte appended for lookahead and not scored.
- It is a valid code: the decoder reads `(x_{t+1}, z_{t+1})` at each step and needs no future. Same as `model.py` `ce_loss`, on 520 classes
  where OLMo-core used 640.
- It equals the token model's token NLL in the same units. The Supplementary shows `Pbyte(x) = Psubword(x)` as a product of these joint
  terms at Stage 1's optimum [source]. So one definition covers both sides: `−log p(x, parse)`.
- It is an upper bound on `−log p(x)`, by the sum over parses.
- The fold is **not** a code length: it drops the boundary cost and keeps the bit about the target. Report it separately as `sum_logits`
  for OLMES parity.

A real arithmetic-coding round trip needs equal probabilities on both sides. Plain forward and `generate` use different mLSTM kernels
(sequence against step), so use the step path on both sides or quantize [inference].

### Per-position next-byte probabilities

- With future bytes, for OLMES parity: `P(b) = softmax(logits[t])[b+4] + softmax(logits[t])[b+264]`.
- With prefix only, for `next_byte_dist(prefix)`: use `generate`'s first step. Get `z` by predictor for all but the last byte. Get the last
  `z` by comparing the two classes of the last byte at the previous step. Then read the next distribution. Specials keep some mass:
  renormalize over 256, or keep EOS as a 257th symbol.
- For whole-text scoring, one forward with the joint formula. Do not call `next_byte_dist` per byte.

### Batching

**A batch changes the logits.** `BolmoModel.forward` shifts patches from right-padded to left-padded (`:1107-1111`) but takes no padding
mask from either caller.

- Row with n patches in a batch of `max_n`: `[p0, p1, p2, x, x]` becomes `[p0, p1, p0, p1, p2]`. The first `max_n − n` patches are duplicated in
  front, unmasked, and real patches get positions shifted by `max_n − n` [code, traced by hand].
- `_model_call` passes no mask. `generate` drops `attention_mask` (it stays in `model_kwargs`, and `:1363` omits it).
- `forward` does not pass `sequence_start_indices` to the encoder (`:1050-1056`). Plain mLSTM ignores it anyway (`:558-560`). So left-pad bytes
  enter encoder state in batched `generate`.
- The OLMo-core path handles this: `prefill_cache_leftpad` from a real mask (`generation_module.py:1139-1147`).
- OLMES sorts by length, so `max_n − n` is usually small. Published `--batch-size 32` numbers would carry this if they came through
  `hf_bolmo`. The size is not established.
- Equal `n` in a batch avoids it. Batch size 1 avoids it.

`pad_to_multiple_of=128` right-pads in the other two paths. Pad bytes go through the predictor. Later patches cannot reach earlier ones.

### Other forward facts

- **Packed attention:** none. `generate_doc_lengths: false` in training; no doc-length argument in HF.
- **dtype:** weights F32. RMSNorm and mLSTM kernels run in F32 (`:83`, `autocast_kernel_dtype="float32"`). Training ran BF16 under FSDP.
- **RoPE:** default, theta 500,000, `head_dim` 128, `rope_scaling: null` on both sizes (`config.json`). Rotation applies after flat q and k
  norm (`:246-259`).
- **Attention:** 16 heads at 1B, 32 at 7B; no GQA, since `num_key_value_heads` equals `num_attention_heads`. 7B: pattern 3 sliding (4,096
  patches) then 1 full, 32 layers. 1B: all full. `sdpa` by default; `flash_attention_2` needs BF16.
- **mLSTM:** 16 heads, `chunk_size=64`. On CUDA uses Triton kernels (`:408-416`), else native. `mode` is `inference` under `eval()` (`:524-527`).

### One MLP neuron

Form (`:298-300`): `down_proj( silu(gate_proj(x)) * up_proj(x) )`. No bias. Layout is post-norm only (`reordered_norm`, `:346-353`):

```
h = h + post_attention_layernorm(attn(h))
h = h + post_feedforward_layernorm(mlp(h))
```

Tensors of layer L, `H = hidden_size`, `I = intermediate_size` (1B 2048, 8192; 7B 4096, 11008):

| tensor | shape | role |
|---|---|---|
| `self_attn.q_proj.weight`, `k_proj`, `v_proj` | [H, H] | input projections |
| `self_attn.o_proj.weight` | [H, H] | output |
| `self_attn.q_norm.weight`, `k_norm.weight` | [H] | RMSNorm gains, before head split |
| `post_attention_layernorm.weight` | [H] | RMSNorm gain on attention output |
| `mlp.gate_proj.weight`, `mlp.up_proj.weight` | [I, H] | **row n** belongs to neuron n |
| `mlp.down_proj.weight` | [H, I] | **column n** belongs to neuron n |
| `post_feedforward_layernorm.weight` | [H] | RMSNorm gain on MLP output |

11 tensors per layer. Neuron n has `3H` weights: 6,144 at 1B, 12,288 at 7B. Neurons: 131,072 at 1B, 352,256 at 7B. Each RMSNorm divides by the
output vector's RMS, so a change in one neuron's output is rescaled by all others.

OLMo-core names (`nn/hf/convert.py:29-45`): `model.layers.{i}` ↔ `blocks.{i}`; `gate_proj` w1; `down_proj` w2; `up_proj` w3; `q_proj` etc. ↔
`attention.w_q`, `w_k`, `w_v`, `w_out`; `post_attention_layernorm` ↔ `attention_norm`; `post_feedforward_layernorm` ↔ `feed_forward_norm`.

**Read an activation.** Forward pre-hook on `model.model.layers[L].mlp.down_proj`. `input[0]` is [B, P, I]; `input[0][b, j, n]` is neuron n at patch
j. To map patch to bytes, take the mask from `model.model.prefill_boundary_prediction_forward(ids, expanded_input_ids=...)`, or pass your own
`boundary_mask`: byte t uses patch `cumsum(mask)[t] − 1`. Use batch size 1, or remember the left shift. `output_hidden_states=True` also records
layer outputs through `_can_record_outputs` (`:959-962`) [code, not run].

---

## Q6. Environment

**Answer: Python 3.11 or 3.12, transformers 4.57.3, torch 2.8.x for OLMES, xlstm with a pinned `mlstm_kernels`. 7B at F32 holds 30.5 GB of weights: it
does not fit 24 GB, but the repo's default GPU is 48 GB.**

| item | value | source |
|---|---|---|
| Python | ≥ 3.11 for xlstm kernels, < 3.13 for OLMES: use 3.11 or 3.12 | `mlstm_kernels` metadata; OLMES `pyproject.toml`; `bolmo-core` README uses 3.12.12 |
| transformers | 4.57.3 (card, `uv.lock`); OLMES `>=4.57.0,<5` | |
| torch | OLMES `>=2.8.0,<2.9`; `bolmo-core` `uv.lock` 2.9.1 | use 2.8.x for OLMES |
| xlstm | card `2.0.4`; `uv.lock` `2.0.5` with `mlstm-kernels 2.0.2` | |
| `mlstm_kernels` | **unpinned by xlstm**: a bare install now gets 2.0.6. Pin 2.0.2 | PyPI |
| triton | `uv.lock` 3.5.1. Needed on CUDA | kernels import it |
| lm_eval | 0.4.3 | OLMES |
| numpy, datasets | `<2`, `>=3,<4` | OLMES |
| custom code | `trust_remote_code=True` for model and tokenizer; 4 `.py` files | repo |

Package install in one environment was not run.

Memory.

| model | F32 weights | BF16 | on 24 GB | on L40S 48 GB |
|---|---|---|---|---|
| 1B | 5.88 GB | 2.94 GB | fits | fits |
| 7B | 30.53 GB | 15.27 GB | **F32 does not fit**; BF16 leaves about 8.7 GB | F32 fits, 17 GB left |

**`infra/aws_pg/config.py:28` says `g6e.2xlarge` is 1×L40S 48 GB with 64 GB host RAM.** The brief's 24 GB does not match that comment; check on the first instance. Repo rule
requires fp32 for residual-stream arithmetic, so run 7B on the L40S. Forward activation memory `[estimate]`: one 7.5 KB sequence at 7B is about
120 MB per byte-rate tensor; mLSTM state about 2 MB per layer per sequence.

Speed.

| measure | 1B | 7B | source |
|---|---|---|---|
| Stage 2 training, bytes/s per H100 | 166.2K | 37.8K | Nature ED Table 4 |
| Stage 1 training, bytes/s per H100 | 207K | 59.4K | same |
| prefill, batch 1, H100 | not published | about 72K bytes/s | arXiv §6.3 |
| greedy decode, batch 1, H100 | not published | **about 125 bytes/s** (source model about 150) | arXiv §6.3 |
| on L40S | not measured | not measured | |

Forward-only on L40S `[estimate]`: 1B 100 to 300 KB/s, 7B 20 to 60 KB/s. The first job must time this.

Batched `generate`: it runs with batch > 1, and the stop bug was fixed 2026-06-16 (`cfdaf2dd`). It is not equal to batch 1. See Q5. For exact generation
use batch 1, or the OLMo-core generation module.

CPU: native kernels work without Triton (`:417-425`, issue 8). Not for this laptop.

---

## Q7. The token-shell cell

**Answer: yes, it is well defined at both sizes. Body keys and shapes equal the token model's. At 7B it needs a stated RoPE and a cast. Rows line up by
index, but Bolmo's table is not used the way a token table is.**

### Tensors

| part | 1B cell | 7B cell |
|---|---|---|
| class | `Olmo2ForCausalLM` | `Olmo3ForCausalLM` |
| `model.layers.*` | 176 tensors from Bolmo final | 352 tensors from Bolmo final |
| `model.embed_tokens.weight` | token repo, [100352, 2048], F32 | token repo, [100278, 4096], BF16, cast to F32 |
| `model.norm.weight` | **token repo** | **token repo**, cast |
| `lm_head.weight` | token repo, [100352, 2048] | token repo, [100278, 4096], cast |

**Do not copy Bolmo's `model.norm` or `lm_head`.** Same names, different objects: Bolmo's run after the local decoder on byte states, and its head has
520 rows.

The layer forward is the same [code]: `Olmo2Attention` applies `q_norm(q_proj(h))` flat, same post-norm order, same SwiGLU
(`modeling_olmo2.py:165-166, 250, 256`). Body key names match exactly.

### Shape checks to assert

1B: 176 body keys equal, shapes equal, F32 on both sides [metadata]. 7B: 352 equal, shapes equal, F32 and BF16 [metadata]. Assert:
`set(body_keys)` equal; each `shape` equal; `embed_tokens.shape[1] == hidden`; `lm_head.shape[0] == embed_tokens.shape[0]`.

Failing input: copying Bolmo's head must raise a shape error. A cell with one layer swapped must fail the identity pair.

### RoPE and windows at 7B

`Olmo-3-1025-7B` has YaRN on full-attention layers (factor 8, `attention_factor` 1.2079). Bolmo has `rope_scaling: null`. Stage 1's teacher also ran
with `rope: default` [metadata], so the distillation target was the checkpoint without YaRN. A body from Bolmo must run with `config.rope_scaling=None`.
`Olmo3RotaryEmbedding` then gives default on both layer types (`modeling_olmo3.py:351-355`). Sliding window 4,096 and `layer_types` stay.

So 7B needs two token references: B1, O7 as published with YaRN; B1′, O7 with `rope_scaling=None`, which is the body's Stage 1 reference. Their gap is
unmeasured.

### What the rows mean

- Dolma2 vocabulary: 100,278 entries, ids contiguous 0 to 100,277 [computed]. `vocab.json` blob `51135344` is the same in `dolma2-tokenizer`, `OLMo-2-0425-1B` and
  `Olmo-3-1025-7B` [metadata]. `merges.txt` is the same too.
- 1B `embed_tokens` has 100,352 rows, which is 100,278 padded to a multiple of 128. **Rows 100,278 to 100,351 belong to no token.** 74 unused rows.
- 7B HF has 100,278 rows. OLMo-core's teacher has 100,352 at both sizes [metadata].
- `subword_embedding` row i = token id i. At Stage 1 start, `expanded_embeddings[:] = target_embeddings[:100278]` (`local_models.py:556`).
- All 256 single-byte tokens exist in Dolma2 [computed]. This closes an open fact in BRAINSTORM_design: `expand_byte_ids` finds a row for any byte.
- Special rows: 100257 `<|endoftext|>` = Bolmo `<bos>`; 100277 `<|pad|>` = byte id 0. Others, such as `<|im_start|>`, are treated as literal ASCII bytes.

**Row index is shared. The coordinate is not.** In a token model the row goes to the body directly. In Bolmo it adds to a byte embedding, passes the mLSTM and
MLP, and only `out_projection(h_t)` reaches the body. So `A2`'s `embed_tokens + α(subword_final − subword_S1)` writes a change measured in encoder input space
into body input space. ℰ Sim 99.8 (ED Table 6) is for Stage 1; it is not measured at final. The token shell may fall because the body's input space moved in
Stage 2, which is what A5 and the failing input are for.

**Stage 1's checkpoint already holds a token interface.** `olmo_core/model_and_optim` of both Stage 1 repos holds `model.teacher.embeddings.weight` ([100352, H]),
`model.teacher.lm_head.w_out.weight` ([100352, H]) and `model.teacher.lm_head.norm.weight` [metadata].

---

## Q8. Delta structure

**Answer: Δ has 7.6B parameters at 7B, 84.8% in the body. All of it was trainable. No metadata gives a norm; a CPU instance reads all of it in minutes.**

Parameter counts, equal for Stage 1 and final by key and shape [computed].

| group | tensors | 1B params | 1B GB F32 | 7B params | 7B GB F32 |
|---|---|---|---|---|---|
| body MLP | 48, 96 | 805,306,368 | 3.221 | 4,328,521,728 | 17.314 |
| body attention projections | 64, 128 | 268,435,456 | 1.074 | 2,147,483,648 | 8.590 |
| body norms | 64, 128 | 131,072 | 0.001 | 524,288 | 0.002 |
| **body total** | **176, 352** | **1,073,872,896** | **4.295** | **6,476,529,664** | **25.906** |
| subword table | 1 | 205,369,344 | 0.821 | 410,738,688 | 1.643 |
| local encoder rest | 18 | 38,348,832 | 0.153 | 151,670,816 | 0.607 |
| boundary predictor | 2 | 8,388,608 | 0.034 | 33,554,432 | 0.134 |
| byte embedding | 1 | 1,064,960 | 0.004 | 2,129,920 | 0.009 |
| local decoder | 63 | 140,800,128 | 0.563 | 556,327,040 | 2.225 |
| head | 1 | 1,064,960 | 0.004 | 2,129,920 | 0.009 |
| final norm | 1 | 2,048 | 0.000 | 4,096 | 0.000 |
| **total** | **263, 439** | **1,468,911,776** | **5.876** | **7,633,084,576** | **30.532** |

Largest single tensor: subword table. Largest body tensors: 2048×8192 (335 MB), 4096×11008 (709 MB).

Repo sizes [metadata].

| repo | total | safetensors | `olmo_core` distcp | files |
|---|---|---|---|---|
| `Bolmo-1B-Stage1` | 16.57 GB | 5.876 GB | 10.693 GB | 128 |
| `Bolmo-1B` | 23.53 GB | 5.876 GB | 17.647 GB | 128 |
| `Bolmo-7B-Stage1` | 73.64 GB | 30.532 GB | 43.102 GB | 256 |
| `Bolmo-7B` | 122.22 GB | 30.532 GB | 91.681 GB | 512 |
| `OLMo-2-0425-1B` | 5.94 GB safetensors | | | |
| `Olmo-3-1025-7B` `main` | 14.60 GB safetensors | | | |

Final's distcp is 3× the model: weights plus `exp_avg` plus `exp_avg_sq` for every parameter [computed, metadata]. Only safetensors are needed for Δ.

### Getting per-tensor norms

- **No metadata path.** Safetensors headers hold dtype, shape and offsets. LFS hashes are per shard. DCP `.metadata` holds shapes and chunk offsets. None holds a statistic.
- **Any tensor-byte read must run on an instance.** A CPU instance is enough, no GPU. Range-read each tensor from both repos at `8 + header_len + data_offsets`.
  Compute `‖Δ‖`, `‖S1‖`, cosine, and per-neuron norms. Transfer 11.75 GB at 1B, 61.06 GB at 7B. Peak RAM about 3.3 GB. Minutes at S3 speed [estimate]. SVD of a Δ
  tensor also needs no GPU: 8192×2048 and 11008×4096 take seconds to minutes [estimate].
- Headers for 1B are saved beside the other evidence; 7B headers are in `attack_meta/headers.json`.
- Bolmo is not in the S3 weight cache (FRAME §10), so seed first with `infra/aws_pg/seed_weights_cpu.sh`.
- A subword row that no token suffix touched gets zero gradient and zero weight decay. It stays at Stage 1's value, and at its teacher value if Stage 1 also missed
  it [inference]. This gives a cheap value check on the source revision.

---

## Facts that change the design

**F1. CUTE numbers in FRAME are from an old prompt.** Use Nature and fork `b501f11`.

| quantity | FRAME | current |
|---|---|---|
| 1B CUTE: token, Stage 1, final | 27.5, 28.8, 60.0 | **23.6, 26.2, 57.2** |
| 7B CUTE: O7, CT, Bolmo | 56.9, 72.9, 78.6 | **54.7, 74.6, 80.9** |
| 7B EXECUTE: O7, CT, Bolmo | 55.1, 69.2, 71.6 | **53.8, 66.9, 75.4** |
| byte margin, CUTE; EXECUTE | 5.7; 2.4 | **6.3; 8.5** |

This changes FRAME §2 items 3 and 4, §8 Program 1, §10, and steps 0 and 2 of the win list. P1's CUTE line of 67.8 stays at 67.8: the new midpoint is (54.7 + 80.9)/2.

**F2. The "above both" target is unproven in the byte shell.** At 1B, final ≥ Stage 1 on all nine published tasks. At 7B, no Stage 1 score exists. Stage 1 lost 3.6 points on
average at 1B to interface error, and Stage 2 repaired that. So Δ holds at least three parts: interface repair, CUTE data, and forgetting. Selecting against forgetting may
still lift math above final, but Stage 1 may not be above final. **The first GPU read must be Stage 1 on DROP RC at 1B, and Stage 1 on GSM8K and MATH samples at 7B.**

**F3. Published CUTE scoring reads one bit of its own target.** A `next_byte_dist(prefix)` scorer cannot equal OLMES on Bolmo by construction. Run both on references: OLMES for
reproduction, prefix-only for held-out scoring. Their gap on Bolmo final and Stage 1 is a required number. A token model's greedy check must also hit the token boundary, since the token id fixes it. The fold does not ask that
of a byte model. So the two greedy checks are not the same event [inference].

**F4. `eval_add_boundary_logp` is dead code here.** Use the fused cross-entropy of Q5. Do not plan around the flag.

**F5. Batch composition changes HF logits.** Register a check: CUTE at batch 1 and batch 32 on Bolmo-1B. Held-out scoring runs at batch 1 or in equal-patch batches, or through
OLMo-core. Any comparison of edits must use one batch recipe.

**F6. Math at 7B is the expensive read.** Decode is about 125 bytes/s. One 200-problem GSM8K read is about 0.18 GPU-h on H100. BRAINSTORM_design's 300 scored passes per run are
affordable on CUTE and impossible on math (about 54 GPU-h per run). The editor's dev loop needs a no-generation math proxy, validated before use, with generation reserved for
check and held-out reads.

**F7. Cost per pass.** CUTE 5.15 MB. DROP RC 251 MB. Forward-only speed on L40S is the remaining unknown.

**F8. Every tensor moved, and the parse depends on the encoder.** Mixing local parts across checkpoints changes `z`, and so patches and positions, under the body. A body-only edit
keeps the parse fixed if encoder and predictor stay from one parent. Editing the encoder is not a neutral act. The boundary predictor was trained in Stage 2, against the script's
stated intent.

**F9. The math loss has a named candidate cause.** Olmo 3's mid-training mix is 19% math; Bolmo's mix is 2.4% FineMath. CT loses math the same way (55.3 to 49.8) [source; link is
inference]. OLMo 2 1B also had a mid-training stage (50B tokens, including math content), but its base math is unpublished. So 1B may or may not show the same loss.

**F10. Fresh real words are nearly used up.** Training covers ranks 1,069 to 151,701, and test covers the top. Fresh real words have far lower frequency. Random strings are a
trained class. 160 of 1,000 test sentences appear in training. FRAME's "fresh words" needs the recipe in Q4.

**F11. Free data found.** Adam moments for all parameters at final. Teacher embedding and head inside Stage 1 checkpoints. The full CUTE-style shard. Held-out Bwen and Blama pairs.

**F12. 7B needs two token references** (with and without YaRN), and the default instance is 48 GB, not 24 GB.

---

## Not established

| item | what I tried |
|---|---|
| Whether fork head reproduces Nature numbers on `hf_bolmo` at batch 32 | maintainer statement covers `2e7748c` only; no recorded run for `b501f11`; nothing run here. Head also edits Basic Skills and CoQA prompts |
| Which path, dtype and batch size made the published numbers | read all three wrappers; `TEMP DEBUG` suggests F32 through OLMo-core; README says `hf_bolmo` batch 32. Not settled |
| `--model-args` for token references | not in README, issue 6 or paper |
| Stage 1 on DROP, Jeopardy, NaturalQs at 1B | arXiv, Nature, ED tables, cards, issues: absent |
| Any Stage 1 score at 7B | arXiv, Nature, ED tables, Supplementary, peer-review file (keyword search), cards, issues: absent |
| Whether ED Table 6's row is the released `Bolmo-1B-Stage1` | run name and settings agree; nothing states it |
| Stage 1 body values equal their sources | needs tensor bytes; Check 0 |
| Size of the fold gap and the batch effect | needs a run |
| Bolmo speed on L40S | no source; repo has no Bolmo job |
| Math proxy validity | no published Bolmo value for any proxy |
| Base-model GSM8K or MATH at 1B | not in the 1B suite |
| Olmo 3 CT weights | not in `Olmo-3-1025-7B` refs or a Hugging Face search; treat as a published mark only |
| Stage 2 data order | `data_sources.txt` not public, `paths: []` |
| xlstm 2.0.4 against 2.0.5 numeric equality | not compared; read only 2.0.4 layer code and `mlstm_kernels` 2.0.6 backend |
| Sentence overlap on other word tasks | measured on `contains_word` only |
| Whether OLMES and xlstm install together | dependency metadata read, not installed |
| Multi-GPU `device_map` with mLSTM | not needed on 48 GB; not checked |
| Exact `mlstm` kernel equality between `eval` plain forward and step path | repo has a test file `tests/test_chunkwise_vs_recurrent.py`; not run. Required for a round trip |

---

## Ideas found

Each is `[inference]` unless a source is named. Thresholds are proposals.

| id | idea | use | refuted by |
|---|---|---|---|
| R1 | **Byte-shell swap, no token shell.** Keys and shapes match, so build `(body S1, local final)` and `(body final, local S1)`. Two forwards decide if CUTE lives in the body or in local parts. | Run before any token-shell cell. If `(body S1, local final)` keeps CUTE, a body split has nothing to select. Parse stays with the local parts, so state it. | Both swaps score at the lower parent, with no additive pattern, against a same-size shuffled Δ. |
| R2 | **Adam moments as a free importance map.** `optim.state.<param>.exp_avg_sq` and `exp_avg` exist per weight at step 150,000. | Per-neuron `sqrt(exp_avg_sq)` as a mask prior or a Fisher proxy for which weights the Bolmo mix still pulls on. | Spearman with `‖Δ(n)‖` inside ±0.10, and a moment-ranked mask no better than a random mask of equal size. Window is short: β2 = 0.95, about 20 steps. |
| R3 | **Data-share replay.** Fit a masked gradient on Olmo 3's mid-training math (`dolma3_dolmino_mix-100B-1025`) to restore what a 2.4% math mix lost. | T2 baseline for F9. Compares an editor's mask to a data fix. | Math does not rise above final at equal GPU-h, or CUTE falls by more than math gains. |
| R4 | **Token score from a byte model.** A token's probability is the product of fused byte classes across its bytes with a boundary on the last one (Supplementary Eq. 5). | Mix a byte model and a token model on one event space, at parse-matched positions, with no byte marginalization. | The mix gains no more than a byte-level mix on any text class. |
| R5 | **Rebuilt token table.** Run final's encoder on each token's bytes alone and take `out_projection(h_last)` as a new `embed_tokens` row. | Token shell in the space final's body now expects; context-free approximation. | CUTE in token shell no better than with OLMo's table, on a matched failing input. |
| R6 | **Untouched-row test.** Subword rows never used keep their value through both stages. | Cheap check of teacher identity, and a list of rows Stage 2 used. | No row equals its teacher value at Stage 1, or every row changed under zero weight decay. |
| R7 | **Boundary disagreement meter.** Predictor parse and head parse on one text. | Fast collateral read after an edit; a poor edit should raise it. | No rank relation to DROP or CUTE across 10 varied edits (Spearman under 0.5). |
| R8 | **Bwen and Blama as hold-outs.** Largest published math gap with CUTE gain: Bwen 60.2 against 68.2, CUTE 87.2 against 66.9. Pre-norm layout. | Hold-out pairs for D10 and A12, and a test of layout dependence. | Replayed recipe scores at the shuffled-donor level. |
| R9 | **Cross parse.** Pass Stage 1's predicted mask as `boundary_mask` into final, and the reverse. | Separates parse effects from weight effects on CUTE. | CUTE unchanged within SE on both sides, so parse holds nothing. |
