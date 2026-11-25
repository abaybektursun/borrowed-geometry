# Fact check of `studies/neuronlineage/SPEC.md` (DRAFT v1)

Checked 2026-11-04 against the tree at `a36a23e5e` and fresh S3 copies under
`/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/verify_s3/`.
No weights downloaded (safetensors headers only, by byte range). No instance touched. No repo file edited.
Bucket `B` = `s3://pg-lineage-769063704696`. Every count below is a count of the bold tags in this file.

## Shell table (the question in item A)

`read_from_passage_control` (`B/results/rfp_control/out/read_from_passage_control.json`): π0 YES, PG1 NO.
Its arms are base, floor, pi0, pi05, pi0_baseembed, pi05_baseembed, matched_dw.

| number | value | artifact | shell |
|---|---|---|---|
| GEMMA RFP | 99.50 | `lacuna_text_a → base` | native gemma-2b (256,000 rows) |
| GEMMA RFP | 99.55 | `rfp_control → meta.base` | same |
| PG1 RFP | 63.40 | `lacuna_text_a → pg1` | **BASE-EMBED**: PG1 decoder + final norm, gemma-2b embed and head (`metrics.json → meta.pg1.readout`) |
| PG1 RFP | 63.25 | `results/mdl/S3/1b-pi0_beh_1b-pi0_graft/rs1/out/1b-pi0_beh/per_item/RFP_before_all.json` | own embed, PaliGemma VLM with blank image; per-item agreement with the row above 0.7635 |
| PG1 RFP, bare OWN-EMBED | none | never banked | spec's actual PG1 object |
| π0 RFP | 25.00 | `lacuna_text_c → pi0` | **OWN-EMBED** (tied head, 257,152) |
| π0 RFP | 25.10 | `rfp_control → meta.pi0` | OWN-EMBED |
| π0 RFP | 24.00 | `lacuna_text_d → pi0_baseembed` | base-embed |
| π0 RFP | 24.35 | `rfp_control → meta.pi0_baseembed` | base-embed |
| π0 RFP | 24.70 | same MENDELEEV job, `after` | own embed, PG1 VLM shell, blank image |
| FLOOR RFP | 26.90 | `rfp_control → meta.floor` | gemma-2b random decoder, base-embed |
| matched ΔW on PG1 | RFP 27.00, cloze 24.40, ppl 1.84e20 | `lacuna_text_b → matched_dw` | PG1 decoder + ‖ΔW₂‖-matched Gaussian (total 527.16), base-embed |
| matched ΔW on gemma | MMLU cloze 24.48 (PCR), RFP 23.45 (rfp_control) | `meta.matched_dw` | gemma-2b decoder + ‖π0−gemma‖-matched Gaussian (total 630.62), base-embed |
| GEMMA ppl 11.7903 | 11.790308 | `erlangen_c6b2 → arms.gemma1.base_ppl` | bare `AutoModelForCausalLM`, eager, BOS, 64 × 512 |
| PG1 ppl 22.2218 | 22.221810 | `erlangen_c6b2 → arms.pg1_positive_control.base_ppl` | PaliGemma wrapper (`load_pg1`), own embed, `model(input_ids=inp)`, no pixels, no `token_type_ids`; causal at transformers 5.9.0 per `2026-09-02_mendeleev_journal.md:3148-3151` |

Consequence for G-PRE: PI0 and GEMMA anchors are same-shell. The PG1 ppl anchor is wrapper against bare shell (P-PRE covers it).
There is no PG1 RFP anchor in the object the spec calls PG1, so `g` is first measured in S2. The 0.634 room number is base-embed PG1 minus own-embed π0.
Own-embed pair in the VLM shell: 0.6325 − 0.2470 = 0.3855, so the size is not in doubt.

## A. Numbers

- **A01 VERIFIED** MMLU cloze n = 14,042: 41.62, 33.80, 24.28. `lacuna_text_a → base.cloze.acc_pct`, `pg1.cloze.acc_pct`; `lacuna_text_c → pi0.cloze.acc_pct`.
- **A02 VERIFIED** RFP cloze 99.50, 63.40, 25.00, n = 2,000. Key is `<row>.rfp_cloze.acc_pct`.
- **A03 VERIFIED** ppl 13.697, 412.708, 1.7550e13, `n_tokens` 119,999.
- **A04 WRONG** matched-random ΔW 1.84e20 is not in `lacuna_text_{a,c}`. Correct location: `B/results/lacuna_text_b/out/lacuna_text_banks.json → matched_dw.ppl.ppl` = 1.8416e20.
- **A05 VERIFIED** PCR `meta.*.cloze_acc_pct`: 41.80, 24.60, 24.16, 24.48.
- **A06 WRONG** Row label "PCR cloze, own-embed shell". Only `pi0` is own-embed. `base` = base-embed; `floor` = random decoder + base-embed; `matched_dw` = gemma decoder + random ΔW + base-embed.
- **A07 VERIFIED** ERLANGEN X, vec[6] = `forward_validity.*.wiki_nll`, n_items 32: `pi0|__base__` 31.8115, `pi0|lm_late_mlp|pg1` 9.3109, `pg1|__base__` 3.5784, `pg1|lm_late_mlp|pi0` 30.3923, `pg1|lm_early_mlp|pi0` 4.9213, `pg1|lm_mid_mlp|pi0` 4.9934. Bands L0–5, L6–11, L12–17 confirmed by `erlangen_d → level2_elements`. Shell: full PaliGemma, not bare text.
- **A08 VERIFIED** ERLANGEN D: `acc_pg1` 0.84375, `acc_policy` 0.25, `oracle_calls` element `lm_late_mlp::L17` 0.265625, n 64. The first two sit at top level, not under `oracle_calls`. Highest single element read was `lm_late_mlp::L15` 0.391.
- **A09 VERIFIED** latloc: `delta_rf_profile[16]` 0.00519 [0.000, 0.01489], `[17]` 0.954, `n_used` 1,543. Patch direction confirmed in `latloc_arm3.py:121-123`. Shell: base-embed on both sides (docstring).
- **A10 VERIFIED** TESSERA `pairs.pi0.sites.{9,14}.mean_lost` 0.02168, 0.07453. Result file lines 251-252. Retention 97.8 and 92.5.
- **A11 VERIFIED** `e2_geometry → per_tensor`: 126 rows, total ‖ΔW₂‖ 527.157, L17 share 0.19001. The five N17 matrices hold 0.18979, the three MLP matrices 0.18681.
- **A12 VERIFIED** "low-rank and coherent": `plenum_census_fix → cells[pi0]` L17 down, gate, up `srank_delta` 29.95, 17.73, 28.71; `srank_base` of down 215.41 → `srank_upd` 48.95; `e2_geometry → form_ft2.E_gain` 41.6, 21.1, 35.9 against L15 17.7, 8.7, 1.4.
- **A13 VERIFIED** `e1_5_port_manifest.json → frame_consistency`: median 0.43721, max 1.25745 at `layers.17.mlp.down_proj`. Source revision there is `26b99b94`, not the pin; MENDELEEV at `25c379b5` reads 1.25745 (`binds.per_layer[17]`).
- **A14 VERIFIED** UNITE: `RESULTS.md:121` top 10,000 of 350,208 hold 5.1 %; F2 row 149; tail sets count-unmatched at `:206`. Read at prose, which is what the spec cites.
- **A15 VERIFIED** `bank_pi0.npz` (6.9 MiB, read): keys `v`, `z_obs`, `a_ref`, `act10`, `act5`. `act10` (64, 4, 50, 32) fp32. RMS first 7 dims 0.735, 0.703, 0.619, 0.671, 0.724, 0.552, 0.811; dim 7 0.151.
- **A16 VERIFIED** `1b-pi0_graft` never ran: `results/mdl/S3/1b-pi0_beh_1b-pi0_graft/rs1/out/pipeline_status.json`: `state` failed, `completed` 0, `steps[0].returncode` 1.
- **A17 UNVERIFIABLE** "Not done, ever" list. A negative has no artifact. I found no counterexample in the prefixes I listed; I did not search the whole bucket.
- **A18 VERIFIED** G-PRE GEMMA ppl 11.7903 (shell table).
- **A19 VERIFIED** G-PRE PG1 ppl 22.2218 as a number; it is a wrapper number (shell table).
- **A20 VERIFIED** G-PRE PI0 RFP 0.250: own-embed both times.
- **A21 VERIFIED** G-PRE GEMMA RFP 0.995.
- **A22 VERIFIED** `pi0.cloze_per_item` exists, in `policy_content_readout_banks.json`, not in `policy_content_readout.json`.
- **A23 VERIFIED** G-ACT10 inputs: `gestalt_field/out/metrics.json`: `probe_manifest.sha` 3be92e1ba6e40891, `n_obs` 64, `adim_valid` 7, `P5.pi0.max_abs_delta` 0.0, lerobot 0.6.1, torch 2.11.0+cu130.
- **A24 VERIFIED** `1b-pi0_beh → stages.throughput_*`: 23.25, 24.59, 24.42 prompts/s at batch 4, PaliGemma shell with image, not bare text.
- **A25 VERIFIED** 0.384 of room as arithmetic: paired difference 0.384 ± 0.026. Cross-shell (see table).
- **A26 WRONG** §2.3 "MMLU cloze has 0.095" for a readout on G. 0.095 is n = 14,042. On G: 0.3519 − 0.2437 = **0.108** (LACUNA banks, PG1 base-embed).
- **A27 WRONG** §2.3 letter "room is under 3 points" on G. On G: 0.2967 − 0.2584 = **3.83 points** (2.08 on 14,042).
- **A28 WRONG** §2.6 "0.02, the expected half-width of a paired difference at n = 2,000". Banked half-widths: PG1−π0 **0.026**, GEMMA−PG1 0.021, PG1−matched ΔW 0.028. 0.02 needs discordance ≤ 0.21. 6 × 0.026 = 0.16 against the frozen 0.12.
- **A29 WRONG** §5 DOSE anchor "cloze 24.48 and ppl 1.84e20" joins two decoders. For `PG1 + ‖ΔW₂‖` the row is `lacuna_text_b.matched_dw`: **cloze 24.40, RFP 27.00, ppl 1.84e20**, total 527.16. 24.48 is gemma-2b + 630.62.
- **A30 WRONG** §5 S2 null "matched-ΔW bank 24.48": MMLU cloze on the wrong host. On RFP the null is **0.270** (PG1 + ΔW₂).
- **A31 WRONG** §6.4 P-PRE "LACUNA's base-embed-row value" for π0's 0.250. That row is own-embed. The base-embed row is `lacuna_text_d → pi0_baseembed` 0.240.
- **A32 UNVERIFIABLE** §2.3 REALIZEDNULL 95 % (`RESULT.md:64`, 0.008710 of 0.168254) and STAGEDIFF cosine 0.96 (`CLOSEOUT.md:46`): read at prose only, no JSON key given in the spec. `PLAN_2026-09-05_REMEDIATION.md:320` records that 0.96 includes position 0; positions 1–4 read 0.75.
- **A33 VERIFIED** §8 embedding 0.006: `1b-pi0_beh → binds.embed.rel_delta` 0.00574; final norm 0.0366.
- **A34 VERIFIED** Pins: gemma-2b `9cf48e52…` and pt-224 `35e4f464…` equal HF main. π0 S3 key exists, 14,005,618,584 B, object metadata sha256 `8229fd9a7c3c…`, source-revision `25c379b5…`; HF LFS oid equal. Hash read from metadata, not recomputed.
- **A35 VERIFIED** §4: dataset commit `2ca900fbe14e…`, manifest sha `0c99a8e86856f1d9…`, MMLU `c30699e8…` resolves, wikitext main `b08601e0…`, 77.9 MiB.
- **A36 VERIFIED** RFP: `build_synth(20260620, 4000)` run locally. First 2,000 hash `bc8744f5…` = bank; exemplars unchanged; RFP-B 2,000 unique, 0 in RFP-A.
- **A37 VERIFIED** D 6,589, F 7,453, G 1,904, D∖G 4,685, recomputed from `lacuna_text_a` hashes.
- **A38 VERIFIED** $2.24208/h from the AWS price list.

## B. Code references

- **B01 VERIFIED** `infra/pg/neurons_harvest.py`: `MLPTap:161`, `TopK:252`, `Hist:289`, `write_layers:403`, `G0_TOL:43` = 1e-2. `MLPTap.run` is one model, one forward; it does not give lockstep.
- **B02 VERIFIED** `ownembed_retention.py:29-78`, `_build_ownembed_model:55`, signature `(decoder_sd, own_head, device)`. Same copy at `policy_content_readout.py:196`. Takes PG1 tensors without change.
- **B03 WRONG** §9.2 marks the OWN-EMBED build, `mmlu_cloze`, `mmlu_choice_logits` REUSED while G-PIN "raises on None". `ENTITIES["L0_g1"].revision` is None, `_extract_own` passes no revision, `text_eval.py:278, 711` call `load_dataset` with no revision. Correct status: REUSED, revision added, as RELEARN §9.2 has it.
- **B04 VERIFIED** `pi0_port.py:18`. Holds `norm.weight`; 163 keys.
- **B05 VERIFIED** `vlat_retention.py:45`; norms kept.
- **B06 VERIFIED** `text_eval.py:258, 548, 677`.
- **B07 WRONG** §2.3 "`mmlu_cloze`, … rows [0:256000]" under REUSED. `:783` runs `log_softmax` over the whole head; `passage_cloze` too. Every bank is full-head. The row restriction is NEW, RFP is silent on it, and G-PRE must compare on the banked full head.
- **B08 VERIFIED** `read_from_passage.py:88, 178`.
- **B09 VERIFIED** `infra/pg/unite_swap.py`: `copy_in:61`, `clone:69`, `mass:73`, `MASS_TOL:17` = 0.05.
- **B10 WRONG** `unite_swap.restore_neurons:56`. Correct line **145**. Line 55 is `reverse_arms`. It restores rows of one `PROJ` matrix, so NEW `restore_gemma_neurons` is right.
- **B11 VERIFIED** `policy_content_readout.py`: `matched_dw_decoder:76 (base_dec, target_dec, seed)`, `paired_item_bootstrap:99`. Default `n_boot` 1000; pass 2000. No ε argument.
- **B12 VERIFIED** `gain_routing.matched_random_delta:156 (shape, frob_norm, generator, dtype=None)`. Takes a scaled norm.
- **B13 WRONG** §9.2 "`gestalt_field_job` `prefix_cache`, `integrate`, `field_eval`". Lines 186-225 are the nested `bank_policy`. The functions are `infra/pg/gestalt_field.py:85, 127, 116`. Import from there.
- **B14 VERIFIED** `infra/pg/unite_route.py:173` `attribution(cap, L, terms, W)`. Note `unite_route.coefficients:167` is SiLU only; Gemma needs `instruments_adapter.coefficients:246`.
- **B15 VERIFIED** `instruments_adapter.capture:154`. `ARCH["qwen3"]` matches Gemma-1's layout. `selfcheck:367` asserts `set(ARCH)` exactly, so adding `gemma` edits that line.
- **B16 VERIFIED** `reuse_birth.high_background:34 (abar, n_up)`, `FRAC` 0.01.
- **B17 VERIFIED** `neurons_corpus.py:44`; holds olmo3, qwen3, gemma3 only, as the spec says NEW.
- **B18 VERIFIED** `w16_probes.py:210-222`.
- **B19 VERIFIED** `swap_back.py:134-150` `boot_s_text`.
- **B20 WRONG** `erlangen_c6b.py:81-106` as reusable: right lines, but `ppl` is a closure inside `main`, not importable, and §9.2 has no row for it. Status is copy, NEW.
- **B21 VERIFIED** `lacuna_shell.load_pg1:104` → `inherit_pg1`.
- **B22 WRONG** §9.5 stack line. `n5a_pi0_libero_eval._install:35` installs unpinned `lerobot[libero,pi]` from git main plus apt packages. The banked `act10` was made by `gestalt_field_job.py:145`, pin **`35339d31e53d`**, extras `[pi,dataset]`, plus `av`. `3f2179f3` is Parallax's pin. Both are version 0.6.1. Correct: install `lerobot[pi,dataset] @ …@35339d31e53d` as GESTALT does. transformers 5.5.4 is stamped by `plenum_ctl_pi0_s0`, not GESTALT; `transformers>=5.4,<5.6` at that pin.
- **B23 WRONG** §11.1 `modeling_pi0.py:637` is a line of current main. At `35339d31` it is **619**, at `3f2179f3` **789**.
- **B24 VERIFIED** `compute_layer_complete` is byte-identical at both pins and main. `PaliGemmaWithExpertModel.forward` is identical at both pins.
- **B25 WRONG** J0b imports: `infra/aws_pg/bake_env.sh` has no tensorstore, orbax or jax (audit §2.3 agrees). Spec names no install. Correct: `pip install tensorstore` in the job, zarr over ocdbt driver.
- **B26 VERIFIED** Launcher flags in `infra/aws_pg/pg.py:674-684`, `watch`, `audit`, `kill`, `liveness`; no `--dry-run`; no `import boto3` in job code.
- **B27 VERIFIED** §0.1 source lines: `e1_5_port.py:73`, `2026-05-31_pi_trajectory_journal.md:32-33, 149`, `2026-06-01_e2b_reuse_result.md:140, 153`.

## C. Mechanical feasibility

### C1 S2 cost
- **C01 VERIFIED** Both readouts run on plain `GemmaForCausalLM` with swapped tensors: LACUNA and PCR did exactly this.
- **C02 VERIFIED** Batching: one item at a time, one forward of 4 left-padded full rows. Candidates do NOT share a prompt forward. `logits_to_keep=K` only limits `lm_head`. A KV-cache read would be faster but is a new code path.
- **C03 WRONG** §12 "about 8 min each at 25 prompts/s". Per arm 8,000 + 7,616 = 15,616 prompts. At 25 prompts/s that is **10.4 min**, 8.0 GPU-h before overhead.
  - Rates from banks: `1b-pi0_beh` per-item times: RFP 8,000 prompts in ≤ 195 s (≥ 41/s), K 1,140 prompts in ≤ 32.5 s (≥ 35/s), image tokens included. `lacuna_text_a`: 8,093.6 s for two rows on A10G, about 20/s.
  - Recomputed: 5.3 h at the column rates, 8.0 h at 25/s. Overhead 0.75 h: NLL ≤ 36 s per arm (`erlangen_c6b2 total_secs` 365 for 10 passes), letter on 6 arms, swap and G-RESTORE, P1–P3, δ_k pass. **S2 = 6.0–8.7 GPU-h, 7.9–11.4 min per arm.** The spec's 6 is the low end; its 25/s is the batch probe, not the column rate.
- **C04 WRONG** §12 "10 text arms × 15 min". 26,740 prompts per arm: 17.8 min at 25/s, 11–12.7 min at column rates. 11 arms (D02): 2.0–3.3 GPU-h. Fits the 3.5 row only with few action arms.

### C2 S3 lockstep
- **C05 VERIFIED** `g6e.2xlarge`: one L40S, 45,776 MiB (44.7 GiB), 64 GiB RAM, 8 vCPU (`ec2 describe-instance-types`). `g6e.4xlarge` also has one L40S.
- **C06 WRONG** §2.4 lockstep as drawn does not fit. Five models 23.5 GiB (5.0 GB each); activations 8 × 2048 × 16,384 × 4 B = 1.0 GiB per layer per model, **90 GiB** for 18 layers × 5; τ 1.13 GiB per model (2.25 per pole), 5.6–11.3 GiB; fold sums about 105 vectors × 294,912 × 8 B × 20 folds = 4.6 GiB. **Total 124–129 GiB against 44.7 GiB.** Batch 8 → 4 in §6.4 does not rescue it; CPU RAM is 64 GiB.
- **C07 VERIFIED** It fits if layers are stepped by hand: all models to layer ℓ, take sums, free, go on. 23.5 + 5 + 5.6 + 4.6 = 38.7 GiB; 44.4 GiB with per-pole τ, so load τ one layer at a time (33.4 GiB). That is a NEW forward (mask, rotary) and needs a gate against the stock forward. `MLPTap.run` cannot do it.
- **C08 WRONG** `results/neurons/w1/*/manifest.json` holds no rate. It is in `metrics.json → tokens_per_second`: Q4B 3,921.8, G4 3,565.5, O7 3,334.6, one model, sdpa, batch 8 × 2048.
  - Scaled to 294,912 neurons, 18 layers, about 4,900 tok/s (a fit on O7 against Q4B gives forward about 33 µs per token, harvest stats 171 µs). Five models with harvest-level stats: 980 tok/s stream, 2.8 h for 10M. With about 180 elementwise ops per neuron-token at an assumed 3e10 elements/s: 520 tok/s, 5.4 h; fp64 per element: 8 h. **S3 = 4–10 GPU-h, central 7** (calibration 0.6, controls 0.7–1.7, contrast 2.8–8). Spec's 5–6 needs 620–790 tok/s stream. The elementwise rate is an assumption, only a smoke settles it. P-THROUGHPUT at 2,000 tok/s per model (400 stream) allows 6.9 h, above the row.

### C3 U and hooks (source `lerobot_modeling_pi0.py`, plus both pins)
- **C09 VERIFIED** A `down_proj` pre-hook fires in the joint branch: `layer.mlp(out_emb)` → `GemmaMLP`, `pi_gemma.py:146`.
- **C10 VERIFIED** Prefix-only branch runs the layers: `language_model.forward` → `decoder_layer(...)` (`pi_gemma.py:290-294`, `self.mlp(...)` at `:186`). Hooks fire, L17's MLP included; its output is dropped.
- **C11 VERIFIED** MLP calls in one joint forward: one on the PaliGemma module, one on the separate expert module per depth. A hook on the PaliGemma `down_proj` fires once.
- **C12 VERIFIED** `retain_grad` works: `train_expert_only` and `freeze_vision_encoder` default False, so parameters need grad, dtype float32. Not inside `sample_actions` (`no_grad`), so call the joint forward directly. On L17 `.grad` stays **None**, not zeros: code must map None to 0.
- **C13 VERIFIED** N17 and P17 match `compute_layer_complete`: at L17 only `input_layernorm`, `k_proj`, `v_proj` reach the suffix.
- **C14 UNVERIFIABLE** Velocity tolerance of G-BRANCH: needs a forward. Mask and position logic read equal.

### C4 J0a
- **C15 VERIFIED** Byte range works. S3: read 6 headers plus π0.5's. HF: `Range` returns 206 on `lerobot/pi0_libero_base`. pt-224 L15–17 all in shard 3.
- **C16 VERIFIED** Steps exist: `weights/plenum_film/U1/seed0/{00000001,00005632}/pretrained_model/model.safetensors`, `U3/seed0/{00000512,00004096}/…`, `weights/lacuna_units/U3c/model.safetensors`. `train_expert_only` false in all.
- **C17 WRONG** Key layout is not uniform. Film and U3c: `model.paligemma_with_expert.paligemma.model.language_model.layers.N…`, BF16, 778 tensors. π0: no leading `model.`, F32, 777. pt-224: `language_model.model.layers.N`. gemma-2b: `model.layers.N`. π0.5 sealed: bare, F32. `remap_backbone_lm` on a film file returns `{}` with no error. J0a needs its own normalizer with a count assert.
- **C18 WRONG** §6.3 `W_step0` names no file. U3 has no step 0 (first is 512), U1's first is step 1.

### C5 Corpus
- **C19 WRONG** Path: `B/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz` (two `corpus`). Fields `i`, `shard`, `band`, `text`. No `doc_id`: use `str(i)`.
- **C20 VERIFIED** Supply. 34,789 docs, 53.54M gemma3 tokens. With `sha1(str(i))`: fold tokens 2.27M–3.46M, fold 0 2.57M, fold 10 2.27M. 2M calibration + 0.5M per fold fits. gemma-2b count not measured.
- **C21 WRONG** §4 "Token stream cut into 2048-token windows" with per-fold sums. Median document is 757 tokens, so a window spans several folds and test tokens see other folds' text. Cut each fold's stream on its own. One document holds 1.04M tokens.

### C6 ALOHA, GCS, HF
- **C22 VERIFIED** `lerobot/aloha_static_cups_open`: pin **`d793c969cf716001dcca18a0842c3d7e9de9e41b`**, 50 episodes, 20,000 frames, 50 fps, 509,172,610 B (0.474 GiB), cameras `cam_high`, `cam_left_wrist`, `cam_low`, `cam_right_wrist` at 480×640, state and action 14, codebase v3.0, not gated. Task string: `Pick up the plastic cup and open its lid.`
- **C23 VERIFIED** `gs://openpi-assets/checkpoints/pi0_base/assets/trossen/norm_stats.json`: anonymous 200, 2,797 B, `state` and `actions`, mean and std length 32, q01 and q99 null. `pi0_aloha` uses `asset_id="trossen"`.
- **C24 VERIFIED** `aloha_policy.py`: `adapt_to_pi`, flip mask, `state[[6, 13]]`, camera map, `cam_low` unused.
- **C25 VERIFIED** Anonymous listing works for all four `params/`. `pi0_base/params` has `_METADATA`, `ocdbt.process_0`.
- **C26 VERIFIED** Fallback `lerobot/aloha_static_coffee` exists, sha `b144896f…`, not gated.
- **C27 UNVERIFIABLE** Gate state for the job's account. No token in my environment. Anonymous: `mix-224`, `mix-448`, `pt-448`, `pt-896`, `pt-224`, `gemma-2b` return 401, `gated: manual`; `pi0_libero_base` open. Sha of `mix-224` `d1d8734c…`. The job gets its token from SSM `/pg-lineage/hf-token` in `diff_harvest.hf_online_setup:30`. I did not read the secret.

### C7 Jobs
- **C28 WRONG** §9.3 "16 jobs". J-labels: J0a, J0b, J1, J2, J3a–e, J4a, J4b, J5a–c, J6 = **15**. §9.2 names 14 wrappers: J3a has none. With `neuronlineage_dryrun` the wrapper list would be 15, with J3a 16.

## D. Internal consistency

- **D01 VERIFIED** §2.3 arm table: 4 + 9 + 9 + 9 + 10 + 5 = 46.
- **D02 WRONG** §12 "10 text arms". §2.6 lists LOW, HIGH, RAND×5, MASSTOP, MASSBOT, B*, PG1 = **11**, plus `PI0†[LOW-IDLE←PG1]` when run. "5 action arms": §2.6 lists 3 restores.
- **D03 WRONG** Room rule differs. §6.1 G-ROOM-S3 lower bound FLOOR's M + 2δ; §6.2 says < 5δ reads NO-ROOM; §6.3 cites G-ROOM-S3. Pick one.
- **D04 WRONG** §7 "Nothing else is confirmatory", next sentence "S4's ρ_use is confirmatory in sign only".
- **D05 WRONG** Blind. §9.1 step 5: S3 samples show PERM and PG1 only until unblinding. §10: S3 samples show GEMMA, PG1, PI0 at retention deciles. G-SAMPLE needs §10's files before unblinding.
- **D06 WRONG** §5 C0 "126 matrices". C0 uses up, gate, down: **54**.
- **D07 WRONG** Verdicts do not read all their gates (repo rule "every verdict reads its gates"). S2 omits G-PIN, G-SAMPLE, G-READOUT. S3 omits G-SAMPLE. S4 omits G-SAMPLE, G-READOUT. S5 omits G-RESTORE, G-SEAL, G-SAMPLE, G-READOUT.
- **D08 WRONG** §1.1 has no next step for §6.3 labels: PARENT-NEAR, NO-PUBLIC-PARENT, S1 DOES-NOT-COUNT, PARTIAL, UNRESOLVED (S3, S5), NO-ROOM, NO-ROOM-S5, MAP-OPPOSITE. The labels §1.1 does name match §6.3.
- **D09 WRONG** Gates outside §6.1: G-STACK (§8); dead share ≤ 0.10, self-pair 1e-6 (§5). G0 in §5 is G-G0 in §6.1.
- **D10 WRONG** Names reused: `M(a..b)` tensors and `M(band; A,B)` statistic; `X` parent and `X` fall, both in §6.3; `R1` readout and grid row; `W` quantity and `W_step`. `R1` is never defined here.
- **D11 WRONG** U1, U3, U3c are used in §2.1, §5, §6.3, undefined in §0.3.
- **D12 VERIFIED** Thresholds: 0.12, `MASS_TOL` 0.05, 0.70 g, 0.30 g, ±0.10 agree across §1.3, §2.6, §6.2, §6.3.
- **D13 VERIFIED** Section references: internal §§ exist; RELEARN §0.3, §2.1, §6.1, §6.4; audit §1, §2.1, §2.7 row a, §2.8, §8; literature §4.
- **D14 WRONG** §0.3 "S0's branch may replace PG1 … (§6.3)". §6.3 only sets the label. The rule is §1.1 and §6.4 P-PARENT-FOUND.
- **D15 VERIFIED** §12: rows sum to 18–21 GPU-h. 21–30 × $2.24208 = $47–67.
- **D16 WRONG** §2.4 calls off-diagonal r_pole "never in a verdict"; G-PLANT and G-INDEX read it, and §9.2's lockstep list has no off-diagonal sums. They need neuron pairs fixed before the run.
- **D17 WRONG** G-INDEX tests per layer with δ, which §6.2 defines per band. It also excludes layers on a real pair, while `--phase thresholds` cannot see that pair; say which δ and that the exclusion runs after unblinding, on PERM's medians too.
- **D18 WRONG** §2.5 validity does not state frames per clamp. All frames at 3 t: 600 × 100 × 3 = 180,000 joint forwards, far above S4's 2–3 GPU-h. Fix a frame count.

## Risk notes (not counted)

1. G-PRE ≥ 97 %: the banked replicate (LACUNA c against PCR, same shell) agrees on right/wrong **97.74 %** on G, 97.86 % overall, and on the chosen candidate 95.69 % on G. π0 sum-logprobs differ by median 0.65 nats between those two runs (GEMMA 0.07). Pass margin 0.74 point; state that agreement means right/wrong.
2. `graph_ok`'s `L16 up_proj rel > 1e-3`: weight decay alone gives 1 − c ≈ 5,631 × 2.5e-7 = 1.41e-3 on U1 at constant lr, and film files are BF16, whose floor is near 1e-3. Test the residual after c.
3. `cos ≥ 1 − 1e-6` at a BF16 floor of rel 1e-3 reads 1 − cos ≈ 5e-7: passes by a factor of 2.
4. "FLOOR at chance" (§5) has no number. FLOOR RFP reads 0.269 (`rfp_control`); LACUNA's `rand_dec`, a different object (PG1-based), reads 0.2675.
5. G-ACT10 must rebuild frames from `HuggingFaceVLA/libero` (no revision pin in `probe_rows`), inside S1's 0.5 GPU-h.
