# BYTEGRAFT SPEC.md v1.0: source check, 2026-11-05

Checked item by item against primary sources. Design was not judged. Nothing was launched. No weights or tensor bytes were read: safetensors headers only, by HTTP range.

## Counts

| outcome | items |
|---|---|
| OK | 148 |
| WRONG | 17 |
| UNVERIFIABLE | 10 |
| total | 175 |

Of the 17 WRONG items, 8 carry over to the rewrite. The other 9 are tagged `parked`: they sit in math-only or §12 text, so the rewrite may drop them.

**Scope change.** The coordinator's message during this check moved the target to the smallest weight patch: `Bolmo-1B-Stage1` to `Bolmo-1B` on CUTE, then `Olmo-3-1025-7B` to `Olmo-3-7B-RL-Zero-IF` on IFEval. It ordered carry-over facts first, math-only arithmetic and math-dependent §12 sums skipped, and one new item added (section I). Rows already done on math stay here, tagged `parked`.

**Not checked after that order.** §11 priors. The J2a 12 GPU-h, J2b 3 GPU-h and J3 3 GPU-h estimates. Every primary source behind B4, B9 and the AIM, FAPM, TIES and DARE recipes. The SSM, IAM and held-out-bucket plan. These rows are not in the counts.

**Read levels.** LIVE: fetched today at the pinned revision or from the live service. HEADER: safetensors header. IMAGE: Extended Data table read by eye from the saved jpg. TEXT: PDF converted to text and searched for the claim, not read in full. SAVED: copy in `bolmo_research/`, not refetched. PARENT: only a study note was read, so the row cannot be marked OK.

---

## WRONG items, ranked

### Carry over to the rewrite

| rank | row | § | what is wrong | what happens if left | correct value |
|---|---|---|---|---|---|
| 1 | C28 | 9.1 | `ln -s ../interp_research-reuse/.pgvenv .pgvenv`. `../interp_research-reuse` no longer exists, and `git worktree list` does not show it | Stops every launch. `infra/aws_pg/pg:5` execs `$DIR/.pgvenv/bin/python`, and the link dangles | `ln -s ../interp_research/.pgvenv .pgvenv`. That venv exists, python 3.14 |
| 2 | C23 | 3.2, 12.4 | `_build_pin_venv` and `ensure_transformers_pin` are marked "REUSED, probe adds `xlstm`". The builder installs only `transformers==<pin> protobuf sentencepiece` (`matrix_models.py:842-896`). Everything else falls through a `.pth` to the AMI: torch 2.12.0, numpy 2.4.6, datasets 4.8.5. `ensure_transformers_pin` also needs a row in `ROWS` | Stops J0b. The named set (torch 2.8.x, xlstm 2.0.5, `mlstm_kernels` 2.0.2) is not produced. OLMES also needs numpy<2 and datasets>=3,<4 | Mark as a code change. The builder must install the whole set, and the row lookup needs a Bolmo entry or a new entry point |
| 3 | C11 | 3.3, 2.4 | The oracle read passes `boundary_mask` on `check`, which is scored by `decode`. `generate` has no such argument. Extra kwargs go to `_prepare_generation_config`, and `model_kwargs` is used only for logits processors (`:1246-1252`, `:1319`). The mask always comes from the predictor (`:1284`) | Misleads with no error. An oracle `decode` read would equal the plain read, so T1 is not tested | `forward` honors the mask (`:1053`, `:758`), so `fold` and `joint` work. `decode` needs its own generation loop, or the oracle read is limited to `fold` and `joint` |
| 4 | S19 | 4.2 | "plus dictionary words outside the list for length 3". Only 10 such words exist, and one is in `train_rand_words`: `odz`, `yex`, `qqv`, `eyr`, `oik`, `zho`, `eyn`, `eyl`, `yox` | Stops the item build, or changes the length histogram with no notice | Length 3 supply is 49 + 9 = 58. The test histogram needs 11.2% of 800 words = 90, and `sealed` alone needs 56. State a reweighting |
| 5 | C27 | 9.1, 12.4 | `seed_weights_cpu.sh` is REUSED "with `allow_patterns`". It has no such option (0 hits) and no revision argument: `snapshot_download(sys.argv[1], ignore_patterns=IGNORE, max_workers=1)` | A plain seed takes whole repos, 236 GB for the 7B and 1B Bolmo repos alone, against a 300 GB volume. Seeds follow `main`, not the pins in §2.3 | Mark as a code change: add `allow_patterns` and `revision`. Add `allenai/dolma2-tokenizer` and any non-`main` branch to the list |
| 6 | A19 | 3.5 | "keeps one moment: 30.6 GB in all". This leaves out gradients and activations. Also, β1 = 0 frees nothing: both `torch.optim.Adam` (`adam.py:177-181`) and OLMo-core `adamw_step` keep `exp_avg` | R1 fails at J0b on 7B | BF16 weights 15.27 + gradients 15.27 + `exp_avg_sq` 15.27 = 45.8 GB before activations, on a 48.0 GB card. With a stock optimizer 61.1 GB. A one-moment optimizer must be written. The figure is 30.53, not 30.6 |
| 7 | S18 | 4.2 | "26,713 words ... after exclusions". That count is before `train_rand_words` is removed, and recipe step 1 removes it | Small. The pool size in the pre-registered text would be false | 26,698, with 49 at length 3 (not 63), before CUTE `*_rand` strings |
| 8 | S24 | 2.2 | Boundary accuracy reads "2 MB of wikitext, §4.4". §4.4 has no wikitext class | The item set is undefined | Add the class to §4.4, or name one of the five existing classes |

### Parked: math-only or §12 text

| rank | row | § | what is wrong | correct value |
|---|---|---|---|---|
| 9 | A29 | 7.3 | Held-out math "grows to 1,500 + 1,500". GSM8K test has 1,319 items | At most 1,119 after `check` takes 200 |
| 10 | A30 | 12.1 | §12.1 cites `RESEARCH_bolmo.md` Q3, which uses gold lengths 305 and 358 bytes. 358.3 is the prealgebra subtask only | Dataset server: MATH test solution mean 520 chars, GSM8K test answer mean 293 |
| 11 | A9 | 12.1 | "323 candidates on `dev`" | §3.4 arms sum to 302 with R1, 299 without. J2a is 299 |
| 12 | A10 | 12.1 | "10 on `check`". G-PROXY and §6.3 also need `check` on B7's 9 points | At least 18 `check` reads, 19 if the B7 pick is not one of the 9 |
| 13 | A14 | 12.1 | J1a "6 models × 0.63" leaves out F's second run and three oracle reads | 10 `check` reads = 6.3 GPU-h at 0.63, before guards and published CUTE. Spec total is 6 |
| 14 | A28 | 12.3 | Exit rows for `NO-ROOM`, `CORNER`, `SCRIPT-SUFFICES` leave out "J5 refs" from §9.2 step 4 | At 2.6 per program: at least 4 refs = +10.4, or 8 programs = +20.8 GPU-h |
| 15 | A24 | 6.4, 7.3 | "2.8 ... what 95% intervals resolve" | 2.8 = (1.96 + 0.84) × 1.0 is the 80% power line. An interval alone excludes 0 at 1.96. At Holm's first step: 3.08 |
| 16 | A25 | 6.4 | "`room_J` is at most about 6.4 before any scripted arm". F is not an S2 arm, and B7's grid stops at 0.9 | No upper bound holds if every arm falls below F. Also −6.4 uses sampled published scores, while M is greedy |
| 17 | A11 | 9.4 | "plus 4 reserve runs parked" | The sum to 22 is right, but §6.5 reserves "4 more of each", which is 8 runs and 26 jobs |

---

## Other findings

- **Case collision on this laptop.** My first fetch wrote `F/` and `f/` into one folder, because macOS treats them as one name. I caught it from a 2048 hidden size on `Bolmo-7B`, deleted the folder and refetched under distinct names. No row uses that fetch. Keys S/s, F/f and O/o will overwrite each other in any local path built from them. Use `S7`/`S1` style names under `studies/bytegraft/results/`.
- **Unpinned dependencies.** §2.3 pins no dataset for Math or guards, no DG-Hard code, and no word list. Current shas: `openai/gsm8k` `740312a`, `EleutherAI/hendrycks_math` `21a5633`, `EleutherAI/lambada_openai` `900124b`, `allenai/drop-gen2mc` `33191cc`, `allenai/nq-gen2mc` `a7e5537`, `allenai/bolmo-core` `2d8178b`, `BrickleRex/dghard` `a90ba14`, dwyl `words_alpha.txt` `20f5cc9`.
- **1B guard keys differ.** §2.2's list is the 7B suite. In `bolmo1b` the published keys are RC: `drop:rc::gen2mc:xlarge`, `naturalqs:rc::gen2mc:xlarge`, `mmlu:rc::olmes`, `hellaswag:rc::olmes:full`. Only `lambada` is shared. A 1B rewrite needs these keys to tie to ED Table 3.
- **`main` of Olmo 3 is Stage 3.** All three shards of `main` equal `stage3-step11921` by LFS hash. The Olmo 3 paper's third stage is the long-context extension, and `main` carries YaRN. Bolmo's Stage 1 teacher ran `rope: default`. J0a's three candidates cover this. Its `main` label means `stage3-step11921`.

---

## Full table

### A. Pins and versions

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| P1 | 2.3 | O `a81bae42db…` | HF API, LIVE: `main` sha | OK | |
| P2 | 2.3 | S `36da45293c…` | HF API, LIVE | OK | One branch, no tags |
| P3 | 2.3 | F `11586e083d…` | HF API, LIVE | OK | One branch, no tags |
| P4 | 2.3 | o `a1847dff…` | HF API, LIVE | OK | Full `a1847dff35000b4271fa70afc5db10fd29fedbdf` |
| P5 | 2.3 | s `c5ac3c1b…` | HF API, LIVE | OK | Full `c5ac3c1b61f925518a1e5dbb4ea4ee67f38f1050` |
| P6 | 2.3 | f `452690a8…` | HF API, LIVE | OK | Full `452690a8cfab1dd1ec27b74f2667632f17a21b46` |
| P7 | 2.3 | tokenizer `5292e5d6…` | HF API, LIVE | OK | |
| P8 | 2.3 | eval `b501f111…` | GitHub API, LIVE | OK | Fork head, 2026-10-07 |
| P9 | 2.3 | `leukas/cute` `34e3d23` | HF API, LIVE | OK | |
| P10 | 2.3 | `Leukas/CUTE` `4238eaa` | GitHub API, LIVE | OK | 2026-04-26 |
| P11 | 2.3 | `allenai/bolmo_mix` `5ce37de0…` | HF API, LIVE | OK | |
| P12 | 3.2 | `stage2-step47684` on O | HF refs, LIVE | OK | Commit `c3c800dc`. Exact name exists. Three longer `-mix-` names also exist |
| P13 | 3.2 | `stage1-step1413814` on O | HF refs, LIVE | OK | Commit `373bad25` |
| P14 | 0.2 | those shards differ from `main` | HF tree LFS oids, LIVE | OK | 0 of 3 equal, for both branches |
| P15 | 2.3 | O on disk BF16 | HEADER, LIVE | OK | 355 of 355 |
| P16 | 2.3 | S, F on disk F32 | HEADER, LIVE | OK | 439 of 439 each |
| P17 | 2.3 | o, s, f on disk F32 | HEADER, LIVE | OK | 179, 263, 263 |
| P18 | 0 | branch `research/bytegraft` from `cd031af32` | `git log`, LIVE | OK | |
| P19 | 0 | tag `bytegraft-freeze-1` not made | `git tag -l`, LIVE | OK | |
| P20 | 3.2 | transformers 4.57.3 | PyPI, LIVE; F `config.json` | OK | |
| P21 | 3.2 | xlstm 2.0.5 | PyPI, LIVE; `uv.lock:4997` | OK | Card says 2.0.4. Numeric equality of the two is not established |
| P22 | 3.2 | `mlstm_kernels` 2.0.2 | PyPI, LIVE; `uv.lock:2289` | OK | Uploaded 2025-11-10. xlstm leaves it unpinned, and latest is 2.0.6 |
| P23 | 3.2 | the set with torch 2.8.x is valid | PyPI and OLMES `pyproject.toml`, LIVE | OK | Valid by metadata only, Python 3.11 or 3.12. torch 2.8.0 pulls triton 3.4.0, while `uv.lock` has torch 2.9.1 and triton 3.5.1, so no lock tests this set |
| P24 | 3.2 | Bolmo imports work at those versions | `xlstm` v2.0.5 `model.py`, `mlstm_kernels` v2.0.2 `backend_module.py`, chunkwise `__init__.py`, LIVE | OK | Names exist: `mLSTMLayer`, `mLSTMBackendConfig`, `soft_cap`, `chunkwise--triton_limit_chunk`. Not run |

### B. Published numbers

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| N1 | 0.2 | CUTE 54.7 / 74.6 / 80.9 | Nature Table 1, LIVE | OK | |
| N2 | 0.2 | Math 55.3 / 49.8 / 48.9 | Nature Table 1, LIVE | OK | Table 1 alone holds them |
| N3 | 0.2 | Math is the mean of GSM8K and MATH | recomputed from Table 1 | OK | (73.1+37.5)/2 = 55.3, (67.6+32.0)/2 = 49.8, (68.0+29.8)/2 = 48.9 |
| N4 | 0.2 | GSM8K, MATH 73.1, 37.5; 68.0, 29.8 | Nature Table 1, LIVE | OK | |
| N5 | 0.2 | no Stage 1 score at 7B | Nature Table 1, LIVE; text search SAVED | OK | |
| N6 | 0.1, 0.2 | 1B CUTE 23.6, 26.2, 57.2 | ED Table 3 and ED Table 6 row "End, NC(F)", learned, IMAGE | OK | |
| N7 | 0.1 C1 | FRAME used an older format | arXiv Table 1, SAVED, 78.6 and 56.9; OLMES commit `b501f11` message, LIVE | OK | |
| N8 | 0.1 C2 | 1B final at or above Stage 1 on all nine tasks | ED Tables 3, 6, IMAGE | OK | Nine pairs checked |
| N9 | 0.2 | 39.3B tokens, 150,000 steps | ED Table 4, IMAGE; `launch_stage2_7b.sh`, LIVE | OK | 150,000 × 64 × 4,096 = 39.32B |
| N10 | 0.2 | every parameter trainable, boundary predictor included | F `.metadata` strings, LIVE; `train_stage2.py` `freeze_params`; `config.py:449-452` | OK | `exp_avg_sq` on 439 of 439. `fnmatch` False on the real name. Pickle not loaded |
| N11 | 3.5 | loss `CE + 4 × boundary BCE` | launch script `[ce,boundary]`, `[1,4]`; F `olmo_core/config.json`, LIVE | OK | |
| N12 | 3.5 | warmup 10%, linear to 0, peak LR | launch script, config, LIVE | OK | 1.83e-5 body, 3.66e-5 local, `alpha_f` 0 |
| N13 | 0.2 | Olmo 3 mid-training 19% math | O card line 149, LIVE | OK | |
| N14 | 0.2 | `bolmo_mix` 2.4% FineMath | dataset card at pin, LIVE | OK | 4.1 / 172.7 = 2.37% |
| N15 | 0.2 | 27 of 30 facts, one run, ridge-fitted | HomoHabilis `docs/exp9_company_knowledge.md:4, 57, 82`, LIVE | OK | Repo created 2026-11-05 |
| N16 | 0.2 | SPEAR-MM 500B tokens, 97.5 against 69.5 | 2511.08500 Table I, TEXT | OK | Retention as % of baseline |
| N17 | 6.1 | G-CUTE treats s = 26.2 as `Bolmo-1B-Stage1`'s number | ED Table 6; run name `..._olmo2_1b_75k-fb_1114`, LIVE | UNVERIFIABLE | Nothing states the row is that checkpoint. A miss on this check may have no bug behind it |
| N18 | 12.1 | 125 bytes/s decode, 72 KB/s prefill | arXiv §6.3 line 781, SAVED | OK | H100, batch 1. Prefill stated as about 1 s for 72K bytes |
| N19 | 2.2 | published math uses temperature 0.6, 8 or 4 repeats | `tasks.py:770-784`, `:4709-4722`, LIVE | OK | Also `top_p` 0.6 |

### C. Code facts

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| C1 | 2.1 | `modeling_bolmo.py:1463` | pinned file, LIVE | OK | Line is the stop check. md5 equal in S and F |
| C2 | 2.1 | cap is about prompt plus N | `:1304-1311`, `:1463`, LIVE | OK | Stop check sees continuation ids only |
| C3 | 2.1 | 520 classes | F `config.json`; `lm_head` [520, 4096] and [520, 2048], HEADER | OK | |
| C4 | 2.1 | target `x_{t+1} + 260·z_{t+1}` | `model.py:1180`, `:2005-2008` at `bolmo-core` `2d8178b`, LIVE | OK | x must be a model id, byte + 4. Spec does not say so |
| C5 | 2.1 | byte ids and offsets | `tokenization_bolmo.py:110`, `:198-203`; `modeling_bolmo.py:1278`, LIVE | OK | 0-3 specials, 4-259 bytes, 260-263 specials with boundary, 264-519 bytes with boundary |
| C6 | 2.1 | softmax over 520 with no fold | `model.py:2230-2256`, LIVE | OK | Fold is applied only for eval logits, `:2576-2583` |
| C7 | 2.1 | parse needs one extra byte | `modeling_bolmo.py` lookahead pad near `:400`; config lookahead 1, LIVE | OK | Last position is forced to no boundary |
| C8 | 2.1 | `fold` formula | `eleuther_huggingface_bolmo.py:516-518`, LIVE | OK | |
| C9 | 2.1 | `fold` reads one bit of its target | `modeling_bolmo.py:385-397`, LIVE | OK | Score at t uses `h_{t+1}` |
| C10 | 2.1 | `decode` is causal | `:1293-1297`, LIVE | OK | Last prefix byte rolled back and forced |
| C11 | 3.3 | `boundary_mask` can be set on `check` reads | `:1233-1252`, `:1284`, `:1319`, LIVE | WRONG | Rank 3 |
| C12 | 2.4 | `boundary_mask` fixes patches | `:1180`, `:1053`, `:758`, LIVE | OK | `forward` only |
| C13 | 2.1 | a batch changes logits | `:1107-1111`, LIVE | OK | Patches shifted with no mask |
| C14 | 2.1 | `sdpa` | `_supports_sdpa = True`, `:954`, LIVE | OK | |
| C15 | 2.4 | `model.model.layers[L].mlp.down_proj` | `BolmoForCausalLM`, `BolmoModel.layers`, `BolmoMLP`, LIVE | OK | |
| C16 | 2.4 | neuron form, no bias | `:285-299`, LIVE | OK | |
| C17 | 2.4 | post-norm | `block_type: reordered_norm`; `:346-353`, LIVE | OK | |
| C18 | 2.4 | row n, row n, column n | headers: gate projection and up projection [I, H], down projection [H, I], HEADER | OK | |
| C19 | 3.4 | `T_pin` name | index, LIVE | OK | 2 tensors at both sizes: `k_proj_layer`, `q_proj_layer` |
| C20 | 1 | body `model.layers.*`, rest is local | index, LIVE | OK | 87 local tensors at both sizes |
| C21 | 9.1 | `neurons_llm.py:194-201` raises on Opus | repo file | OK | `refuse_opus` raises `ValueError` |
| C22 | 12.4 | `matrix_models.py:842-936` | repo file | OK | Range is exact |
| C23 | 12.4 | pin venv REUSED, probe adds `xlstm` | `matrix_models.py:842-896`, `:902-936` | WRONG | Rank 2 |
| C24 | 12.4 | `diff_harvest.py:36-52` | repo file | OK | Body lines. `def` is at line 30 |
| C25 | 9.1 | `run_job.sh:79` misses a pin-venv child | repo file | OK | Exact line. `/opt/pg/venv-tf…` does not match the pattern |
| C26 | 4.2 | `package_code` uploads `infra/` | `pg.py:60-76` | OK | Also `configs/` and `scripts/`, so items must stay out of those too |
| C27 | 9.1 | `seed_weights_cpu.sh` with `allow_patterns` | repo file | WRONG | Rank 5 |
| C28 | 9.1 | `.pgvenv` link | `ls`, `git worktree list`, `infra/aws_pg/pg:5` | WRONG | Rank 1 |
| C29 | 12.4 | `pg`, `run_job.sh`, seeder exist | repo tree | OK | |
| C30 | 12.4 | `bytegraft_*` files are NEW | repo tree | OK | None exists |
| C31 | 3.6 | `bwrap --unshare-all --clearenv` | bubblewrap v0.9.0 `bubblewrap.c:1755, 2295`, LIVE | OK | Both flags parse. Install on the AMI is not established |
| C32 | 4.2 | recipe's `sorted(set(word))` fix applies | CUTE `gen_char_tasks.py:67, 71, 76`, LIVE | OK | Other `set` uses at lines 53-61 and 80 need the same fix |
| C33 | 6.1 | `T_15` in G-BODY | `studies/reuse/JOURNAL.md:150`; `instruments_e1.py:583` | OK | Means `stage1-step1413814`. Spec never defines it |
| C34 | 2.3 | `Olmo3ForCausalLM` with `rope_scaling=None` is valid | transformers v4.57.3 `modeling_olmo3.py:283-291`, `:351-355`, `:434`; `modeling_rope_utils.py:757-763`, LIVE | OK | Both layer types fall to default. Not run |
| C35 | 3.2 | J0a runs on a CPU instance | `pg.py` `--type`; AMI is x86_64 | UNVERIFIABLE | No CPU job precedent. Instance type is not named. `m7g.medium` is arm64 and 4 GiB |

### D. Shapes and counts

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| S1 | 1 | 352 body tensors | HEADER, LIVE | OK | 11 × 32 |
| S2 | 3.2 | 176 at 1B | HEADER, LIVE | OK | 11 × 16 |
| S3 | 2.4 | 352,256 neurons | HEADER, LIVE | OK | 11,008 × 32 |
| S4 | new | 1B neuron count | HEADER, LIVE | OK | 131,072 = 8,192 × 16 |
| S5 | 2.4 | indices shared by O, S, F | HEADER, LIVE | OK | Body names and shapes equal |
| S6 | 3.2 | s, f, o bodies comparable | HEADER, LIVE | OK | Equal names and shapes. Body shapes: 64 × [2048], 64 × [2048, 2048], 32 × [8192, 2048], 16 × [2048, 8192] |
| S7 | new | 439 tensors at 7B, 263 at 1B | HEADER, LIVE | OK | S equals F by keys and shapes at both sizes |
| S8 | new | 281 2D tensors at 7B | HEADER, LIVE | OK | 169 at 1B. All are at least 1,024 elements |
| S9 | 3.4 | B3 n = 64, population 16 | computed | OK | 32 × 2; 4 + ⌊3 ln 64⌋ = 16 |
| S10 | 4.2 | 12 tasks after dropping `orth`, `sem` | `leukas/cute` size API, LIVE | OK | 14 splits of 1,000 |
| S11 | 4.2 | 1,200, 2,400, 6,000 items | computed | OK | |
| S12 | 4.2 | 0.44, 0.88, 2.2 MB | 201 sampled rows per split through OLMES's transform, LIVE | OK | Recount 361 bytes per item: 0.43, 0.87, 2.17 MB |
| S13 | 4.3 | MATH has 7 subtasks | dataset server, LIVE | OK | |
| S14 | 3.3 | GSM8K test 1,319 | dataset server, LIVE | OK | Train 7,473 |
| S15 | 4.3 | MATH test | dataset server, LIVE | OK | Test 5,000, train 7,500 |
| S16 | 4.3 | `check` and `sealed` fit the test splits | computed | OK | 1,200 of 1,319; 1,200 of 5,000 |
| S17 | 4.3 | train splits of the right form | `gsm8k.py:137`, `minerva_math.py:145`; dataset rows, LIVE | OK | Same fields as test |
| S18 | 4.2 | 26,713 after exclusions | recount from saved lists | WRONG | Rank 7 |
| S19 | 4.2 | length 3 filled from dictionary | recount from saved lists | WRONG | Rank 4 |
| S20 | 4.2 | 133,409 training sentences | `train_sentences.txt`, SAVED | OK | Derived list. Shard not restreamed |
| S21 | 4.2 | 1,000 test sentences | `contains_word` size, LIVE | OK | |
| S22 | 3.3 | published 14,000 items | size API, LIVE | OK | |
| S23 | 2.1 | 128-byte cap suits CUTE | sampled gold answers, LIVE | OK | Longest sampled 74 bytes |
| S24 | 2.2 | wikitext in §4.4 | SPEC.md itself | WRONG | Rank 8 |

### E. Arithmetic

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| A1 | 3.4 | per-arm candidates 27, 200, 9, 5, 9, 12, 25, 7, 5, 3 | computed from §3.4 | OK | Grids multiply out |
| A9 | 12.1 | 323 candidates | sum of §3.4 | WRONG | Rank 11, parked |
| A10 | 12.1 | 10 on `check` | §6.1, §6.3 | WRONG | Rank 12, parked |
| A11 | 9.4 | 22 jobs | §6.5 | WRONG | Rank 17, parked |
| A12 | 12.1 | 8.5, 23.5, 95, 135 | computed | OK | 94.5 and 134.5 rounded. Parked |
| A13 | 12.1 | $210, $300 | computed at $2.24 | OK | $212, $302. Parked |
| A14 | 12.1 | J1a 6 models | §3.3 | WRONG | Rank 13, parked |
| A15 | 12.1 | J4 40 | computed | OK | 8 × 5. Parked |
| A16 | 12.1 | 10 held-out programs | §6.6 | OK | Parked |
| A17 | 12.1 | 0.63 per `check`, 2.6 per held-out read | no derivation in any parent | UNVERIFIABLE | Recount from gold lengths: 0.46 to 0.82, and 2.05 to 3.9. Both spec values fall inside. Parked |
| A18 | 3.5 | 61 GB moments over 30.5 GB weights | computed | OK | 7,633,084,576 × 4 × 2 = 61.06 GB |
| A19 | 3.5 | 30.6 GB in all | `adam.py:177-181`; `olmo_core/optim/adamw.py:20, 43`, LIVE | WRONG | Rank 6 |
| A20 | 9.1 | 93 GB | HF API sizes, LIVE | OK | 93.35 GB, `main` only. J0a's two other O branches add 29.2 GB |
| A21 | 1 | F's J about −6.4 | computed | OK | From published numbers |
| A22 | 7.3 | SE 0.52; 1.45, 1.51; 1.05 | computed | OK | Parked |
| A23 | 7.3 | paired SE 1.0 at ρ 0.55 | computed | OK | 0.996. Parked |
| A24 | 6.4 | 2.8 points | computed | WRONG | Rank 15, parked |
| A25 | 6.4 | `room_J` bound | §6.4 | WRONG | Rank 16, parked |
| A26 | 12.2 | $14 per run | HomoHabilis `state.json`, LIVE; `pricing.md:21`, LIVE | OK | $13.78 at 180 turns. The 250-turn limit is about $19 at the same rate |
| A27 | 12.2 | 9 runs $126, 17 runs $238, 5 runs $70 | computed | OK | |
| A28 | 12.3 | exit totals | computed; §9.2 | WRONG | Rank 14, parked. Sums are right, rows are incomplete |
| A29 | 7.3 | 1,500 + 1,500 | S14 | WRONG | Rank 9, parked |
| A30 | 12.1 | gold lengths behind the estimates | dataset server statistics, LIVE | WRONG | Rank 10, parked |
| A31 | 3.5, 12.1 | R1 gets one run's budget; J2b is 3 GPU-h | §3.4 gives 3 LRs | UNVERIFIABLE | Spec does not say if the budget is per LR (9 GPU-h) or shared (1 h each). Parked |
| A32 | 0.1 C8 | between-run SD about 23 | `BRAINSTORM_attack.md` table, recomputed | OK | 23.2 pooled within budget, df 4. Inputs are PARENT, see H7 |

### F. Instruments

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| I1 | 3.3 | CUTE through OLMES | `tasks.py:491-496`, LIVE | OK | Key `cute`, split test, `greedy_acc` |
| I2 | 4.3 | `STD:GSM8k` | `fewshot_sources.py:2247`; `tasks.py:770`, LIVE | OK | Key `gsm8k::olmo3:n8:v2` |
| I3 | 4.3 | `Minerva:MATH:fixed` | `fewshot_sources.py:2349`; `tasks.py:4709`, LIVE | OK | Key `minerva_math::olmes:n4:v2` |
| I4 | 2.1 | caps 512 and 1,024 | `tasks.py:773`, `:4715`, LIVE | OK | Numbers match, units differ: OLMES counts tokens on token models. Parked |
| I5 | 2.2 | M uses MATH pass@1 | `task_suites.py:342-345`, LIVE | UNVERIFIABLE | Published MATH is a macro mean over 7 subtasks. Spec does not say macro or micro. Parked |
| I6 | 2.1 | `greedy_acc` as described | `eleuther_huggingface_bolmo.py:516-540`; `metric.py:320-335`, LIVE | OK | Argmax of folded logits equals every continuation byte |
| I7 | 2.2 | Lambada | `tasks.py:1608`; size API, LIVE | OK | Key `lambada`, test 5,153 |
| I8 | 2.2 | DROP MC | `tasks.py:660`; `task_suites.py:1035`, LIVE | OK | `drop:mc::gen2mc:xlarge`, validation 8,380 |
| I9 | 2.2 | NaturalQs MC | `tasks.py:2332`; `task_suites.py:1037`, LIVE | OK | `naturalqs:mc::gen2mc:xlarge`, 3,293 |
| I10 | 2.2 | MMLU STEM | `task_suites.py:426`, `:1024`, LIVE | OK | `mmlu_stem:mc::olmes` |
| I11 | 2.2 | HellaSwag | `tasks.py:1433`; `task_suites.py:1042`, LIVE | OK | `hellaswag:rc::xlarge`, limit 10,000 |
| I12 | 2.2 | guards run on O and byte models | `bolmo7b` suite; Nature Table 1 has all five for Bolmo and Olmo 3 | OK | Only Lambada is `greedy_acc`. The rest use folded log-likelihood. `--model-args` for token runs are in no source |

### G. External

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| E1 | 3.6 | model id `claude-opus-5-5` | `models/overview.md`, LIVE | OK | |
| E2 | 12.2 | Opus 5.5 list prices | `pricing.md:21`, LIVE | OK | $4 in, $8 1h write, $0.20 cache read, $20 out |
| E3 | 3.6 | effort `high` | `effort.md:248-249, 272`, LIVE | OK | Default is `medium`, so it must be sent, as `output_config.effort` |
| E4 | 3.6 | `ttl: "1h"` | `prompt-caching.md:508`, LIVE | OK | |
| E5 | 3.6 | a `fallbacks` parameter exists to omit | `refusals-and-fallback.md:34-46`, LIVE | OK | Beta |
| E6 | 12.1 | $2.24 per hour | AWS Price List, LIVE | OK | $2.24208 |
| E7 | 12.1 | L40S 48 GB | `describe-instance-types`, LIVE | OK | 45,776 MiB = 48.0 GB = 44.7 GiB |
| E8 | 12.1 | 64 GiB host | `describe-instance-types`, LIVE | OK | 65,536 MiB, 8 vCPU |
| E9 | 8 T18 | quotas behind the capacity rule | `service-quotas`, LIVE | OK | G and VT 32 vCPU, Standard 16 |
| E10 | 10 | bucket and fresh prefix | `head-bucket`, `s3 ls`, LIVE | OK | `results/bytegraft/` is empty |
| E11 | 9.1 | models need seeding | `s3 ls weights/hf/hub/`, LIVE | OK | 37 model dirs. No Bolmo, Olmo 3 or OLMo 2 |
| E12 | 12.2 | key 1 $189.40 expires 2026-11-15 UTC | `ANTHROPIC_KEYS.md:17`, repo | OK | Repo's running count. Console not read |
| E13 | 12.2 | key 2 unconfirmed | `ANTHROPIC_KEYS.md:18`, repo | OK | |
| E14 | 9.1 | AMI needs a pin venv | `describe-images`, LIVE | OK | `pg-env-v1`: torch 2.12, transformers 5.9 |

### H. Citations

| # | § | spec's claim | source and location | outcome | correct value or note |
|---|---|---|---|---|---|
| H1 | 12.5 | Minixhofer et al., Nature 658, 915-922 | page metadata, SAVED | OK | Issue 8137, DOI 10.1038/s41586-026-11111-4 |
| H2 | 12.5 | IDs 2512.15586, 2507.07955, 2605.20296, 2511.08500, 2403.13187, 2412.10416, 2608.06699, 2505.21963, 2410.15639, 2606.10929 | arXiv API, LIVE | OK | Titles match. LiNeS is 2410.17146, and spec gives no ID |
| H3 | 3.4 | DG-Hard repo `BrickleRex/dghard` | 2605.20296 line 37, TEXT; GitHub, LIVE | OK | Apache-2.0, head `a90ba14` |
| H4 | 3.4 | CMA-ES start 0.5, σ 1/6, population rule | 2403.13187 lines 396-398, TEXT | OK | |
| H5 | 3.4 | SuperMerge `tanh` form | 2412.10416 Eq. 4, TEXT | OK | |
| H6 | 3.4 | LiNeS scaling; SPEAR-MM shares 40/40, 50/60, 60/95 | 2410.17146 Eq. 1; 2511.08500 lines 135-141, TEXT | OK | |
| H7 | 7.3 | fresh searches 12.3 to 56.2 | `LIT_surgery.md` §8.2, PARENT | UNVERIFIABLE | Primary logs not opened |
| H8 | 0.1 C10 | trend test about 2,400 GPU-h | `BRAINSTORM_attack.md`, PARENT | UNVERIFIABLE | Estimate, no primary source |
| H9 | 0.1 C4 | LaMDAgent, Self-Developing, AgentPatch: LLM merges with no weight access | 2505.21963, 2410.15639, 2608.06699, TEXT | OK | In Self-Developing, LLM-written code runs on task vectors, but the LLM does not see values |
| H10 | 0.1 C4 | narrowed novelty claim | `RESEARCH_repair.md` §7, PARENT | UNVERIFIABLE | A negative claim. Search not redone here |
| H11 | 12.5 | Weight-Space Programming post, 2 Nov 2026 | `studies/alwayson/sources/NOTE_2026-11-02_weightspace.md`, repo | UNVERIFIABLE | Repo note only. Live post not fetched |
| H12 | 0.2 | no prior saved activation set covers `main`, Bolmo or H-Net | `infra/aws_pg/steps/*`, `studies/reuse/results/*/1/steps.json`, repo | OK | Every Olmo 3 revision there is `stage1-*`. No Bolmo in `infra` `.py` files. H-Net not searched separately |
| H13 | 0 | A1 = D1 = P1; P4 is RL-Zero | `IDEAS.md:67`; `FRAME.md:112`; `BRAINSTORM_design.md:250` | OK | |

### I. New item: `allenai/Olmo-3-7B-RL-Zero-IF`

Result: same 355 tensor names, shapes and dtypes as O, and same config. The stated base is O. The exact starting revision is not established. The tokenizers differ.

| # | item | source and location | outcome | value |
|---|---|---|---|---|
| R1 | pin | HF API, LIVE | OK | `3cae007c5324a9a06ee6780f03b848bc7b8fd440`, 2026-06-25, ungated, Apache-2.0 |
| R2 | stated base model | card `base_model`, HF tag `base_model:finetune:allenai/Olmo-3-1025-7B`, LIVE; 2512.13961 line 191, TEXT | OK | `allenai/Olmo-3-1025-7B`. The paper says trained by RL directly from Olmo 3 Base |
| R3 | exact starting revision of O | refs and LFS oids, LIVE | UNVERIFIABLE | Card and paper name no revision. No `step_0` branch. 20 branches: `main`, `step_100` to `step_1900`. `main` shards differ from `step_1900` and from O `main`. Settling this needs a tensor read on an instance |
| R4 | tensor names | HEADER; index blob equal to O's, LIVE | OK | 355 of 355 equal, 352 body |
| R5 | shapes, dtypes, parameter count | HEADER, LIVE | OK | All equal. BF16 throughout, 7,298,011,136 parameters, 226 2D tensors, 14.596 GB |
| R6 | config | parsed `config.json`, key by key, LIVE | OK | No key differs, including YaRN `rope_scaling` |
| R7 | tokenizer | `vocab.json`, `tokenizer_config.json`, blob ids, LIVE | OK | Fact established: not identical. 100,278 entries on both, `merges.txt` same blob. 11 ids carry different strings: O's `<\|extra_id_0\|>`-style names at ids such as 100256 and 100266 are `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<think>` here. `bos_token` `<\|endoftext\|>` against None. `model_max_length` 8192 against 65536. `chat_template.jinja` only here. Score both models through one named tokenizer |
| R8 | spelling | HF redirect, LIVE | OK | Card links `Olmo-3-7B-RLZero-IF` redirect to `Olmo-3-7B-RL-Zero-IF`. Dataset `Dolci-RLZero-IF-7B` redirects to `Dolci-RL-Zero-IF-7B`, sha `c96e4e42` |
| R9 | prior repo measurements, cache | `grep` of `infra`, `studies`; `s3 ls`, LIVE | OK | Named only in study notes, no measurement. Not in the S3 cache |
