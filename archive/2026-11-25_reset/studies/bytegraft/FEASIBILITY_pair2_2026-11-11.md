Answer: the 1B pair (donor `allenai/Bolmo-1B`, host `allenai/OLMo-2-0425-1B`, control `allenai/Bolmo-1B-Stage1`) on CUTE's 12 tasks (byte model leads, 60.0 against 27.5) and Jeopardy (token model leads, 76.4 against 69.6), all three models in fp32 on one g6e.2xlarge (join_2 peak 17.9 GiB of 44.7), about 34 GPU-minutes for the first run; the 7B pair does not fit one L40S with the host in fp32 (the join's three models hold 55.6 GiB even with both donors in bf16), and its cheap token-led gaps are 3.4 to 6.3 points.

# Feasibility: a second model pair for the run-time join (2026-11-11)

Nothing was launched or run. Sources: the Bolmo paper (arXiv 2512.15586v2, HTML full text, all tables read), Hugging Face model pages,
`config.json` and safetensors headers (range-read, about 13 KB each, no weights), read-only `aws s3 ls` and `describe-instance-types`,
`join_2`'s `out/metrics.json`, and the repo files named below. A number marked "not verified" was not read in any of these.

## 1. Published gaps (arXiv v2 numbering; the notes' "Tables 2 and 3" are v2 Table 2, 1B results, and Table 3, Stage 1 at 1B)

**1B, Table 2, Bolmo 1B / OLMo 2 1B** (all rank choice, accuracy, per the Table 6 caption): suite 58.2/58.3; ARC 59.0/61.4; MMLU 37.2/40.4;
CSQA 64.2/66.0; HellaSwag 67.0/68.9; WinoGrande 65.7/65.2; SocialIQA 54.7/55.1; PiQA 74.9/76.4; CoQA 81.7/77.4; DROP 43.1/52.7;
Jeopardy 69.6/76.4; NaturalQs 40.9/46.8; SQuAD 83.4/87.4; SciQ 85.0/87.5; QASPER 63.0/64.0; Basic Skills 73.3/72.9; DBQA 26.5/25.2;
ProtocolQA 27.8/27.8; Lambada 65.2/60.1; MedMCQA 30.5/31.1; MedQA 26.1/28.0; SciRIFF 82.5/85.0; CUTE 60.0/27.5.
- Token model ahead by 3 or more: DROP 9.6, Jeopardy 6.8, NaturalQs 5.9, SQuAD 4.0, MMLU 3.2.
- Byte model ahead by 3 or more: CUTE 32.5, Lambada 5.1, CoQA 4.3 (the paper's text says +3.3 for CoQA; the table gives 81.7 against 77.4).
- Stage 1 (Table 3, "End, NC(F)" learned) has nine tasks only (CUTE 28.8, MMLU 34.6); none token-led. The 1B gap exists but is unmeasured here.

**7B, Table 1, Bolmo 7B / Olmo 3 7B**: Char 75.1/56.0; CUTE 78.6/56.9; EXECUTE 71.6/55.1; Code 40.7/39.5; HumanEval pass@1 40.6/49.0,
pass@16 74.7/71.1; DeepSeek LeetCode 2.3/1.6, 7.6/6.2; DS 1000 14.9/20.1; MBPP 42.8/44.3, 68.0/54.9; MultiPL HumanEval 26.8/33.6,
62.5/56.3; MultiPL MBPP 38.0/37.8, 69.2/59.9; Math 48.9/55.3; GSM8K 68.0/73.1; MATH 29.8/37.5; MC STEM 65.5/66.3; ARC MC 88.5/89.2;
MMLU STEM 57.0/59.5; MedMCQA 47.8/48.2; MedQA 42.4/42.0; SciQ 91.9/92.8; MC Non-STEM 75.8/77.7; MMLU Humanities 67.2/69.2; MMLU Social
Sci. 74.0/75.2; MMLU Other 65.1/66.9; CSQA 73.6/75.2; PiQA 79.4/80.3; SocialIQA 79.1/80.4; Gen2MC: CoQA 90.0/92.9, DROP 59.1/62.5,
Jeopardy 84.8/85.5, NaturalQs 65.9/69.6, SQuAD 95.8/96.8; GenQA 70.9/72.4; HellaSwag 78.8/77.8; Winogrande 85.5/85.7; Lambada 71.1/68.0;
Basic Skills 89.6/90.0; GenQA F1: DROP 65.2/71.5, Jeopardy 56.8/60.3, NaturalQs 28.6/32.6, SQuAD 91.6/93.5, CoQA 70.5/72.7.
- Token model ahead by 3 or more: HumanEval@1 8.4, MATH 7.7, MultiPL HumanEval@1 6.8, DROP F1 6.3, DS 1000 5.2, GSM8K 5.1, NaturalQs F1
  4.0, NaturalQs Gen2MC 3.7, Jeopardy F1 3.5, DROP Gen2MC 3.4.
- Byte model ahead by 3 or more: CUTE 21.7, EXECUTE 16.5, MBPP@16 13.1, MultiPL MBPP@16 9.3, MultiPL HumanEval@16 6.2, HumanEval@16
  3.6, Lambada 3.1.

**Cost class (Table 5).** Cheap: CUTE, EXECUTE, Lambada (greedy, short answers); Gen2MC (one answer letter, one joined step); GenQA (greedy,
at most 50 or 100 tokens; DROP's passages make long prompts). Long: GSM8K (8-shot chain of thought, up to 512 tokens, 8 samples), MATH (up
to 1,024, 4 samples), all code (512 to 1,280 tokens, 5 or 32 samples, execution); every pass@16 byte lead is in this class. The 1B suite is
rank choice, and the join scores free-running greedy text only (no teacher-forced joined path), so §5 re-measures both parents.

## 2. Repositories (hub API, `config.json`, safetensors headers; read 2026-11-10)

| repo | revision (`main`) | params, stored dtype | safetensors | code | license, gating |
|---|---|---|---|---|---|
| `allenai/Bolmo-7B` | `11586e083d5f` | 7,633,084,576, F32 | 7 shards, 30,532,390,024 B | `trust_remote_code` (4 .py files) | Apache-2.0, ungated |
| `allenai/Bolmo-7B-Stage1` | `36da45293c74` (= `ROOM_PINS`) | 7,633,084,576, F32 | 30,532,390,024 B | same | Apache-2.0, ungated |
| `allenai/Olmo-3-1025-7B` | `a81bae42db39` | 7,298,011,136, BF16 | 3 shards, 14,596,063,712 B | native `Olmo3ForCausalLM` | Apache-2.0, ungated |
| `allenai/Olmo-3.1-7B-RL-Zero-Math` | `364820b002fc` | 7,298,011,136, BF16 | 14,596,063,712 B | native | Apache-2.0, ungated |

- Card base models: Bolmo-7B from Bolmo-7B-Stage1; Stage1 from Olmo-3-1025-7B; RL-Zero-Math from Olmo-3-1025-7B (revision not stated,
  not verified). `allenai/Olmo-3-7B-RL-Zero-Math` (the 3.0 run) is a separate repo.
- `main` of Olmo-3-1025-7B equals branch `stage3-step11921` (commit `4b32e100e6d9`): all three shard LFS sha256 are equal. I8 holds.
- Both Bolmo-7B configs are identical: 32 layers, 32 heads, 32 KV heads (no GQA), head 128, hidden 4,096, `rope_scaling` null. Olmo-3 has
  YaRN (factor 8, original 8,192, `attention_factor` 1.2079); RL-Zero-Math's config equals it but for `transformers_version`, `use_cache`.
- Headers: all four repos have the same 352 body tensor names and shapes (6,476,529,664 body params). Olmo-3 and RL-Zero-Math have the
  same 355 names and shapes. Whether Bolmo-7B-Stage1's body values equal `main` after a cast: not verified (needs the weights).
- RL-Zero-Math as host: its lead is long-generation math (the notes' MATH-500 92.0 against 57.2 for the base, IDEAS.md X1, not verified
  at an artifact); its chat template wraps a "Solve the following problem step by step" prompt. It shares §3's memory limit.
- 1B (in use): `Bolmo-1B` 1,468,911,776 F32; `Bolmo-1B-Stage1` same; `OLMo-2-0425-1B` 1,484,916,736 F32; all Apache-2.0, ungated.

## 3. Memory and compute on one L40S

EC2 gives 45,776 MiB (44.70 GiB) of GPU memory for g6e.2xlarge, .4xlarge and .8xlarge (64, 128, 256 GiB RAM). The join loads three models:
donor F, control S (needed both for its own condition and for the row rule, rows matched in F's and S's parses), host O.

| 7B configuration | weights, GiB | fits 44.70 GiB with 1.6 to 5.6 GiB of activations? |
|---|---|---|
| F, S, O all fp32 | 84.06 | no |
| O fp32, F and S bf16 | 55.62 | no |
| all three bf16 | 42.03 | no (at most 2.7 GiB left before the CUDA context) |
| O fp32, F bf16, S run in a second phase | 41.40 | marginal; not plannable without a measured peak |
| O bf16, F bf16 (S in a second phase) | 27.81 | yes |
| O bf16, F bf16, S built on O's body (S's 1,156,554,912 non-body params bf16) | 29.97 | yes, only if S's body equals O's |
| 1B: F, S, O all fp32 (join_2, measured) | 16.48 after load, peak 17.88 | yes |

Activations for a 300-token prompt, bottom-up at 7B: one donor capture (z, out, norm_in at 32 layers × 4,096 × 300 rows, fp32) 0.44 GiB;
each kept parse state (z only) 157 MB, about 1.9 GB per item for two donors over 5 steps (half in bf16); `HeadHybrid`'s placed rows and
events 2 × 157 MB; host logits 300 × 100,278 × 4 B = 120 MB. Sum about 2.9 GB (fp32 donors) or 1.6 GB (bf16). Upper figure: join_2's
1.40 GiB above its weights × 4 (twice the width, twice the layers) = 5.6 GiB. The join's known answers keep about 3 GB of states at 1B
(`bytegraft_join.py:761`); at 7B about 12 GB, so states must leave the GPU between items.
Two models only (F and O), as the question asks: both fp32 59.72 GB (55.62 GiB, no); O fp32 + F bf16 44.46 GB (41.40 GiB, marginal);
both bf16 29.86 GB (27.81 GiB, yes).

**What a bf16 donor loses.** Its whole forward runs in bf16: the head inputs z it hands over carry bf16 rounding from 32 layers, and its
boundary decisions (the parse, hence the row map) are taken on bf16 logits, so near-tie boundaries can flip. z and `o_proj` are cast to
fp32 before the write; the host's residual stream stays fp32. A bf16 host breaks the fp32 rule outright and needs a dated deviation.

**Start-up known answers to accept a bf16 donor.** Each 7B model fits alone in fp32 (28.44 and 27.19 GiB), so no CPU offload is needed.
(1) Per model, fp32 then join dtype, greedy on 48 items per set: texts equal on at least 46, each difference a near-tie (fp32 top-two gap
at the first differing token at most 0.05, to be frozen on check 3), accuracy within one item. (2) Join known answers 2 and 5 stay exact.
(3) At 1B, where both fit, the join with a bf16 donor against the fp32 donor on 48 items, rule (1); about 1 GPU-minute added to §5's
run (48 × 4.18 steps × 0.172 s plus a bf16 load), before any 7B launch. (4) The existing assert that S's body state root equals O's.

**Time per joined step.** Measured at 1B: 0.127 s (join_1 main loop, NOTES_join.md:138), 0.175 s (join_2
`known_answers.seconds_per_joined_step`), 0.172 s over join_2's whole main loop (1,294.5 s for about 7,530 joined steps). Scaled to 7B:
×2 if per-layer hook and launch overhead dominates (0.25 to 0.35 s); ×6.0 by body parameters (6,476,529,664 / 1,073,872,896; 0.77 to
1.06 s); ×8 by layers × width² (1.0 to 1.4 s). Planning value 1.0 s (fp32; bf16 donors are faster by an unmeasured factor).
480 CUTE-length items (4.18 steps per item, join_2: 2,510 gold tokens over 600 items) × two joined conditions (F, S) = 4,013 joined steps:
17 / 52 / 67 / 94 GPU-minutes at 0.25 / 0.77 / 1.0 / 1.4 s, plus about 7.4 minutes of weight sync, three model loads and the fp32
reference decodes: about 80 GPU-minutes at the planning value. GSM8K allows 512 generated tokens (Table 5): 100 items × 2 conditions at
1.0 s per step is up to 28 GPU-hours, so 7B math is not a first run.

## 4. Weights on S3 (`s3://pg-lineage-769063704696/weights/hf/hub/`, listed 2026-11-10)

- Present (shards; prefix with blob copies in brackets): `Bolmo-1B` 5.88 GB (11.75), `Bolmo-1B-Stage1` 5.88 (11.75), `OLMo-2-0425-1B` 5.94 (11.90), `dolma2-tokenizer` 13.5 MB.
- Missing: `Bolmo-7B`, `Bolmo-7B-Stage1`, `Olmo-3-1025-7B`, `Olmo-3.1-7B-RL-Zero-Math`. `infra/pg/matrix_repo_facts.json` (listed
  2026-09-04) holds no OLMo-3 or Bolmo entry; the live listing is what `--weights` syncs (`run_job.sh`: `hub/<m>/*`, blobs excluded; an
  absent model downloads from the hub in-job, as `bytegraft_hnetroom.py` does for Bolmo-7B-Stage1). No study job has loaded a 7B Bolmo.
- Seeding (not run): `SEED_REPOS=allenai/Bolmo-7B@11586e083d5f02977045893f3a0f38e41fba1d0a,allenai/Bolmo-7B-Stage1@36da45293c742c597728e2d0f3498ac10667188b,allenai/Olmo-3-1025-7B@a81bae42db3975be1671e27b9c9a56da1a9f980f SEED_TAG=<tag> bash infra/aws_pg/seed_launch_cpu.sh`
  (m7g.medium on the Standard quota; `seed_weights_cpu.sh` skips `olmo_core/*`). Transfer 75.66 GB (90.26 GB with RL-Zero-Math); stored
  twice in S3 (blobs and snapshots). The seeder's own record: 72 GB in about 50 minutes. Each job then syncs 75.66 GB: 7.4 minutes at
  the 171 MB/s that `run_job.sh` records (16.94 GB in 99 s); `ROOT_GB` 200 holds it.

## 5. First run: the 1B pair, CUTE and Jeopardy, under 40 GPU-minutes

**Conditions** (join_2's code path, g6e.2xlarge, fp32, weights cached): O alone, F alone, O joined to F (all heads), O joined to S
(no-skill control), assembled (join plus the match connection, which acts only on contains_char). **Items.** CUTE: 20 published items
per task (240), none of join_2's 600, from the study's bank (`leukas/cute` @ `34e3d23f` through the OLMES transform;
`results/bytegraft/bank/smoke_7/season_1/published.jsonl`). Jeopardy: 320 items of `soldni/jeopardy` @ `aebec90f5249`, config
`mosaicml_gauntlet`, split `train` (2,117 items per OLMES's docstring; one 661,802-byte parquet), the source of OLMES's `jeopardy` task
(fork `b501f111`); 5-shot "Category: …\nQuestion: …\nAnswer:" as in its `_process_doc`, shots drawn by a fixed seed from other items. One
gold answer per item, so the existing decode (stop at the gold's byte length, at most L + 8 tokens) and join_3's strict scoring apply. The
job loads the parquet at the pinned revision after `hf_online_setup()`, or a CPU seed job banks the items first; the laptop downloads nothing.
**Code needed:** a Jeopardy item builder in the bank format and a sampler for a second item file (`published_sample` is CUTE-specific).
**Known answers:** join_2's seven on the CUTE side (O and F reproduce their stored rows), so the first number is a known one.

**Items needed.** For a paired difference d of two accuracies with discordant share q, the 95% interval excludes zero when
n > 1.96² (q − d²) / d². q is unknown before the run; n at q = 0.20 and, in brackets, for independent errors (q = p₁(1−p₂) + p₂(1−p₁)):
1B CUTE d 0.325: 4 (16). 1B Jeopardy d 0.068: 163 (326). 1B NaturalQs d 0.059: 217 (542). 1B DROP d 0.096: 80 (207).
7B CUTE d 0.217: 13 (34). 7B NaturalQs F1 d 0.040: 477 (1,018). 7B GSM8K d 0.051: 292 (612). Hence 320 Jeopardy items.

**Time.** join_2: 2.16 s per CUTE item over all conditions, so 240 items take 8.6 minutes. Jeopardy, assuming 6 steps per item (not
measured): 2 joined conditions × 6 × 0.172 s plus O and F decodes, about 2.9 s per item, 15.5 minutes for 320. Plus loads 0.8, known
answers 1.4, results 0.8, and instance start, venv and sync 6.5 (join_2's 31-minute wall minus its 24.5 minutes of steps): about 34
GPU-minutes (35 with §3's bf16-donor check). `plan.minutes_at_measured_joined_step`, written before the main decodes, stops the job
above 40; Jeopardy is then cut, not below 240.

**What makes the next step worth building** (frozen before launch; paired bootstrap, 2,000 draws as join_2). A failed known answer stops
the job and nothing from it counts.
- G1, the token lead exists in this format: Jeopardy O − F ≥ 0.04, interval above 0. Fails → no token-led gap here. Above 0.25 → F's
  decode on this format is suspected broken; nothing counts until F's texts are read.
- G2, the join keeps the host's lead: Jeopardy joined − F interval above 0, and joined − O interval lower end above −0.04.
- G3, the byte lead carries on fresh items: CUTE joined − O interval above 0 (join_2: +0.242, 0.203 to 0.278).
- G4, control: the S join within ±0.04 of O on both sets; outside it, the readings of G2 and G3 are not quoted.
- Read, not gated: D = (joined − F on CUTE) + (joined − F on Jeopardy), the two-set mean above the better parent × 2. From join_2 (joined
  0.485 against F 0.540) and Table 2, D ≈ 0.068 − 0.055 = +0.013 (+0.028 with the assembled condition). This run cannot resolve D.
  If G1 to G3 pass, a decisive "above both parents" run needs a larger token-led gap: DROP at 1B (D ≈ +0.041, about 1,200 items per set
  at a per-item variance of 0.25; cost not estimated, its prompt length not measured) or 7B math (long generation, §3).
- G2 failing (the join pulls Jeopardy to F's level) means the all-heads join cannot be above both parents on this pair; the next arm is
  the head subsets already in the code (`top32`, `top64`).

## 6. What could make this infeasible

1. **Margin.** The join recovered 0.82 of F's CUTE gain over O at 1B (0.485 − 0.243 of 0.540 − 0.243). On CUTE plus Jeopardy the joined
   system can be above both parents by about 1 point of mean accuracy at best; only DROP (1B) or math and code (7B) leave room.
2. **Memory at 7B.** With the host in fp32 and the S control resident, no configuration fits 44.70 GiB. Fits: all-bf16 with S on O's body
   (needs body equality), or two phases with the row rule changed to each donor's own parse.
3. **Body equality at 7B.** The join asserts S's body equals O's: S's F32 values must be exactly O's BF16 cast up (not verified). S runs
   without YaRN and O with it, so the S join needs a `rope_scaling=None` host beside it (RESEARCH_bolmo.md F12).
4. **Final stage moved the body.** Stage 2 trained every parameter (paper §4, 39.3B tokens); at 1B the join works anyway, at 7B unmeasured.
5. **Loaders.** Bolmo needs `trust_remote_code`, xlstm 2.0.5, mlstm-kernels 2.0.2, transformers 4.57.3 (the venv); Olmo-3 is native (config
   from 4.57.0). Never loaded together at 7B; `bytegraft_models.load` and `tokenizer_for` branch on `token_1b` and need 7B pins.
6. **Prompt format.** Jeopardy uses OLMES's format and strict byte matching, not rank choice, so the 6.8-point gap may not appear (G1).
   Its prompt length was not measured; a joined step's cost grows with prompt rows.
7. **Published numbers drift.** RESEARCH_bolmo.md F1: newer CUTE numbers (1B 23.6, 57.2; 7B 54.7, 80.9); §5 re-measures the parents.
