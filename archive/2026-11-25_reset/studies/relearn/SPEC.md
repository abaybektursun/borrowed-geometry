# RELEARN — pre-registration (DRAFT v1.2, not yet frozen)

Does general English text, with no question-answer format, restore π0's MMLU cloze accuracy, and which trained
parameters does that need: an affine map after the final norm, the last three decoder layers, or adapters on all 18
decoder layers? This document fixes the objects, the measurement, the arms, the thresholds and the runbook before any data exists.

## 0. Status and provenance

| field | value |
|---|---|
| status | **DRAFT v1.2**, 2026-11-03 (v1 at `a59e6be54`, v1.1 at `28156a408`; critic reads 1 and 2 applied). Freeze order: S-A step 1 (code written, `pytest` green, the §9.2 record re-verified against the tree, the offline dry-run with samples written) → the user tags `relearn-freeze-v1.0` (SHA, UTC written here) → J1a launches. Nothing launches before the tag. Later changes are dated amendments in §0.4. |
| thresholds commit | tag `relearn-thresholds-v1`, made by the executor at the end of S-A (§9.3), before any F file is opened; `relearn-thresholds-v2` only after P-FLOOR (§6.4), also before any F file is opened |
| written | branch `science/relearn` from `main` at `9183806c3`; nothing outside `studies/relearn/` was modified; method `~/.claude/skills/research-spec/SKILL.md` Phase 0–1 and repo `CLAUDE.md` |
| parents | architect's design memo `design.md` (2026-11-02, scratchpad, not committed); coordinator brief (2026-11-02); already-done audit (2026-11-02, re-checked against the tree); `literature_2026-11-02.md` (39 queries); `review_2026-11-03_critic_v1.md` (B1–B10, F1–F13, N1–N10, all applied); the architect's binding modifications to nine of those fixes (2026-11-03); `review_2026-11-03_critic_v2.md` (findings 1–18: 2 BLOCKS-FREEZE, 4 FIX-BEFORE-S-A, 12 NOTE, all applied) with the architect's decisions on seven of them (2026-11-03) |
| live files (executor) | `JOURNAL.md` (from the first launch), `HANDOFF.md`, `GRID.md` (filled at the unblind), `CLAIMS.md` (IDs C1…), `results/`, `figures/`, `RESULT.md` (after the critic) |

### 0.1 Changes from design.md, and corrections to the brief

| # | date | change | § | source or reason |
|---|---|---|---|---|
| D1 | 2026-11-02 | LoRA rank 64 → 256, α = r | 2.2 | coordinator brief, 2026-11-02 |
| D2 | 2026-11-02 | LAST3 arm added (decoder layers 15–17 plus the final norm) | 2.2, 3 | coordinator brief, 2026-11-02 |
| D3 | 2026-11-02 | R1 decision: summed log-probability → per-token mean (summed kept as exploratory X9) | 2.1 | coordinator brief, 2026-11-02 |
| D4 | 2026-11-02 | R2 decision on the `' A'` surface; `'A'` and the top token banked beside it (design: the preferred surface) | 2.1 | coordinator brief, 2026-11-02 |
| D5 | 2026-11-02 | F read at budget 0, at 4M (4 arms) and at 16M (17 checkpoints) only, not at every checkpoint | 3 | coordinator brief, 2026-11-02 |
| D6 | 2026-11-02 | G-PRE known numbers: VLAT swap-back letter and ERLANGEN perplexity replace the public gemma-2b letter number and SAV-A's PG1 | 6.1 | coordinator brief, 2026-11-02 |
| D7 | 2026-11-02 | contamination filter drops windows, not documents | 4 | coordinator brief, 2026-11-02 |
| D8 | 2026-11-02 | δ_gain dropped | 1.2 | author: θ_low on S is the effect-size floor; the gain over SHUFFLE enters by its sign, so a second floor on it decided no label |
| D9 | 2026-11-02 | model forward in bf16, not an fp32 residual stream | 0.3 | author: every known number G-PRE reproduces (VLAT, PCR, ERLANGEN) ran a bf16 forward; the study's own residual-vector arithmetic (the AFFINE map) runs in fp32, which is what the CLAUDE.md rule covers |
| D10 | 2026-11-02 | AWS `g6e.2xlarge`, not vast.ai | 12.1 | author: vast headroom is $4.49 (audit 6.3) against a cost near $80 |
| D11 | 2026-11-03 | step 1 gates steps 2 and 3, which run in parallel at α = 0.025 each (97.5 % percentile intervals); replaces design.md §5's sequence 1 → 2 → 3 | 6.3, 7 | critic B6: step 3 was read when step 2 was not, so the sequence claim was false |
| D12 | 2026-11-03 | G-IDENTITY (b) one-sided (design.md §6: two-sided) | 6.1 | critic B9: the claim is "PARENT's accuracy does not fall" |
| D13 | 2026-11-03 | room check on the half-width of S_D(VLM-HOP, 1M) (design.md §5: PARENT, FLOOR, SHUFFLE half-widths) | 6.2 | critic B3 |
| D14 | 2026-11-03 | own learning-rate grids for AFFINE (J4) and LAST3 (J4b); a FULL grid on ROBOT-HOP (J3b) whose pick replaces VLM-HOP's FULL rate only when it is better on G with paired 95 % CI lower > 0 (design.md §3 froze one FULL rate for all arms) | 6.2 | critic B8; critic read 2, finding 2; architect, 2026-11-03 |
| D15 | 2026-11-03 | ROBOT-HOP-2 cut; VLM-HOP-AFFINE cut at 4M and 16M; R3 read at budget 0 and 16M only (design.md §4: every checkpoint) | 2.1, 3 | critic N3; architect, 2026-11-03 |
| D16 | 2026-11-03 | G-FLOOR ceiling acc_D(FLOOR, 0) + 2·hw (design.md §6: chance + 2·hw); G-RECIPE precondition S₀,D(VLM-HOP, 0) ≤ 0.70 | 6.1 | critic N8, B7 |
| D17 | 2026-11-03 | step-1 label RECOVERED-WITHOUT-WORD-ORDER added | 6.3 | critic B5 |

Corrections to the brief, from the artifacts (2026-11-02, line references corrected 2026-11-03):

1. **Price, no spot.** `g6e.2xlarge` on demand is $2.24208/h; $1.861/h is `g6e.xlarge`; `g6e.4xlarge` is $3.00424/h
   (`studies/realizednull/gpu_selection_2026-11-01.md:165-166, 243`). `pg` is on-demand only (`infra/aws_pg/pg.py:141`).
2. **R3 corpus.** `wikitext-103-raw-v1` test has 4,358 rows and 732,610 parquet bytes, the same text as `wikitext-2-raw-v1`
   test (HF `datasets-server` size API, read 2026-11-02; asserted in the manifest, §4). R3 scores the whole split.
3. **Perplexity known numbers.** `text_eval.py:356-367` is a docstring; the artifact is S3 `results/erlangen_c6b2/out/erlangen_c6b.json`
   (`arms.gemma1.base_ppl` 11.790308, `arms.pg1_positive_control.base_ppl` 22.221810; 64 × 512 wikitext-2-raw test tokens,
   BOS-prefixed, `erlangen_c6b.py:81-106`; PG1 in the PaliGemma wrapper, `:147-151`). G-PRE (b) uses that protocol.
4. **Revisions.** The pins are VLAT's `source_sha` 9cf48e52…, 35e4f464…, 25c379b5… (`retention.json → results.<ckpt>.source_sha`).
5. **Missing endpoints.** S at 4M needs PARENT and FLOOR at 4M on F (added); PARENT@1M and FLOOR@1M run in S-A (J5).
6. **Code facts.** At r = 256 the rank cap (`relearn.py:114`) is never reached; 313,786,368 trainable parameters. `mmlu_cloze`
   and its helpers span `text_eval.py:632-807` (v1 wrote 829), subject header `:51-53`. `ENTITIES` pins no revision (`entities.py:21-26, 49-55`).

### 0.2 Already-done audit — prior measurements on these cells

| measurement | result | artifact |
|---|---|---|
| VLAT budget-0 letter, swap-back shell | all 14,042: gemma-2b 40.97, PG1 27.35, π0 25.18, floor 24.33; D (6,589, recomputed from `per_item`): 41.65, 27.80, 25.24, 24.33 | S3 `results/vlat_retention_{disc,conf}/out/retention.json → results.*.mmlu.{acc_pct,per_item,per_item_hash}` |
| ERLANGEN BOS ppl, wikitext-2 test 64×512 | gemma-2b 11.7903; PG1 (wrapper) 22.2218 | S3 `results/erlangen_c6b2/out/erlangen_c6b.json` |
| OWN-EMBED letter, OWN-EMBED shell (`mmlu` letter readout) | all 14,042: gemma-2b 40.97, floor 24.33, π0 25.15, π0.5 (7de66397) 25.59; D, recomputed: 41.65, 24.33, 25.36, 25.27. Bears on ROBOT-HOP's budget-0 R2 (expected near 25.4 on D) | S3 `results/ownembed_retention_full/out/ownembed_retention.json → meta.<arm>.mmlu.per_item` (2,192,829 B) |
| PCR cloze, OWN-EMBED shell, `text_eval.mmlu_cloze`, λ = 1 | second-hand: base 41.80, floor 24.60, π0 24.16 (audit 4.10). Primary per-item banks exist; read by J1 for G-PRE (c), not before | S3 `results/pcr_full/out/policy_content_readout_banks.json` (11,389,151 B) → `<arm>.cloze_per_item`, arms `base`, `floor`, `pi0` (`policy_content_readout.py:472-479`) |
| MENDELEEV 1b-pi0 behaviour cell, PaliGemma VLM shell with a blank gray image, 285 + 285 items on 14 held-out subjects (MENDELEEV's halves, not D/F) | option-text cloze K, 5-shot: PG1 0.340 / 0.326, π0 own embed 0.270 / 0.256, π0 with PG1 embed 0.302 / 0.267. Shell-framed BOS ppl, 2048-token windows, 120,058 tokens: PG1 15.89, π0 8.38e12 (mean NLL 29.76 nats), π0 with PG1 embed 8.18e12; the file marks it "NOT comparable to clean_text_perplexity values". Bears on G-RECIPE's precondition (§6.1) (with PCR's second-hand 41.80 / 24.60, a crude PG1 S₀ ≈ 0.51 over both halves, 0.55 on the first; both < 0.70; other items and shell) and on R3 (π0's budget-0 ppl is expected near 1e12–1e13, not near PG1's) | S3 `results/mdl/S3/1b-pi0_beh_1b-pi0_graft/rs1/out/1b-pi0_beh/metrics.json → cols.K.<member>.<half>.acc`, `cols.ppl.<member>.all.ppl` (7,542,279 B) |
| MENDELEEV 1a recovery, gemma-2b → PG1, LoRA r512 on MMLU train | `complete: false`: the file holds the manifest only (lr 2e-4, 2 epochs, 285 + 285 eval items); no dose and no K value, so it gives no PG1 cloze number for G-RECIPE's precondition. Its behaviour source `results/mdl/S3/1a_beh/af40/out/1a_beh/metrics.json` was not read | S3 `results/mdl/S3/1a_rec_r512/af59/out/1a_rec_r512/metrics.json` (7,910 B) |
| SAV-A letter relearning on MMLU-format QA, F, 16k | π0 27.05/26.26/27.51 %; PG1 38.29/39.06/34.72 %; random 25.57/25.12/25.32 % | `archive/borrowed-geometry/results/sav/metrics.json` (audit 4.2) |
| SHARP-2 π0 64k letter | S 0.360 [0.283, 0.435] | `archive/borrowed-geometry/results/sharpen/sharpen_metrics.json → sharp2.S_pi0_64k` |
| W17 retain arm (the only general-text run; PG2, no BOS, 2.048M of 5.9M intended tokens) | +0.94–1.30 pp letter over floor. Caveat: its final train loss is 0.0065 nats on wikitext, not a plausible next-token CE (a target-alignment defect is likely) | `archive/borrowed-geometry/results/w17/{controls,metrics}.json → stability_retain.train.final_loss` |

Files copied 2026-11-03, read with `python3 -I`. No old run banked an adapter (audit 3.2); none read cloze after general-text
relearning on PG1 or π0, or refit a readout or the last layers.

### 0.3 Objects, defined once

- **PARENT.** `google/gemma-2b` at `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`, as is: 18 layers, width 2048, vocabulary
  256,000, head tied to the input embedding.
- **OWN-EMBED shell.** The gemma-2b architecture resized to an object's own vocabulary, its own embedding copied in and
  tied as the head, its decoder layers and final norm swapped in, strict load (`infra/aws_pg/jobs/ownembed_retention.py:29-78`).
- **VLM-HOP.** OWN-EMBED shell (257,216 rows) with PaliGemma-1's `embed_tokens`, decoder layers and final norm from
  `google/paligemma-3b-pt-224` at `35e4f46485b4d07967e7e9935bc3786aad50687c`, extracted as `vlat_retention.py:72-82`.
- **ROBOT-HOP.** OWN-EMBED shell (257,152 rows) with π0's `paligemma.lm_head` [257152, 2048] as tied embedding and head,
  decoder and final norm via `remap_backbone_lm` (`infra/pg/pi0_port.py:18-29`) from `lerobot/pi0_base` at
  `25c379b52ba2ff8788cab921758a3cc3fe3f77f2`.
- **FLOOR.** PARENT with every 2-D decoder matrix replaced by N(0, std of that matrix), fp32 draw, seed 1337; norms and
  embedding/head kept (`_random_decoder_sd`, `infra/aws_pg/jobs/vlat_retention.py:45-57`). Every FLOOR run uses this one
  draw; FLOOR's seeds 1338 and 1339 vary only adapter initialization and window order.
- **Forward condition (every readout, every arm).** Bare causal text LM, no image tokens, eager attention, bf16 weights, fp32
  logits/log-softmax/loss; tokenizer `google/gemma-2b` with BOS; text ids coincide across the three vocabularies (G-PIN).
  Every readout's log-softmax runs over head rows [0:256000]; training CE runs over the object's full head.
- **Budget N.** Non-BOS training tokens 1M, 4M, 16M; "rung" names one budget. A step is 32 windows × 1023 = 32,736
  tokens; S_N = ⌈N / 32,736⌉ = 31, 123, 489 steps (realized 1,014,816 / 4,026,528 / 16,007,904). Smoke 0.25M: 8 steps.
- **D, F.** MMLU test (14,042 items) by `int(sha1(question[:64])[:12], 16)`: even → D (6,589), odd → F (7,453)
  (`infra/pg/w16_probes.py:210-216`); grid subset G (`is_grid_subset`, `:218-222`) = 1,904 D items, D∖G = 4,685. Items pair
  by position in the canonical (sorted subject, row) order; the hash sequence is also asserted equal (it collides on
  templated subjects, `reprice_unblind.py:29-30`).
- **acc(arm, N)**: R1 accuracy on a half, a fraction; pooled arms take the per-item mean over seeds. **S(arm, N)** = (acc(arm,
  N) − acc(FLOOR, N)) / (acc(PARENT, N) − acc(FLOOR, N)), FLOOR and PARENT at the same rung; **S₀** uses budget-0 FLOOR and
  PARENT (G-RECIPE's precondition only). Absolute accuracies stand beside every S.

### 0.4 Amendments — none yet; post-freeze changes are dated entries here, and the frozen text is never edited.

## 1. Question, hypotheses, refutation table

### 1.1 The decision this run makes

| outcome (F, 16M) | what is done next |
|---|---|
| RECOVERABLE + READOUT | Write: "an affine map after π0's final norm, 4.2M parameters trained on general text, restores most of the MMLU cloze accuracy π0 lost relative to gemma-2b." |
| RECOVERABLE + LAST-LAYERS | Write: "adapters on three late layers suffice to restore it" (not "late layers are special": no early-layer arm, §8). |
| RECOVERABLE + BODY or MIXED | Write the matched contrast of the two hops: π0 against PaliGemma-1 on one parent at one text budget (step 3). |
| RECOVERED-WITHOUT-WORD-ORDER | Write: "windows with word order destroyed raise π0's cloze S as much as ordered text"; no claim about content learned from ordered text. |
| NOT-RECOVERABLE-AT-16M | Write: "π0's S stays below θ_low at 16M tokens", stated as measured, beside VLM-HOP's S; with RECIPE-UNVERIFIED if G-RECIPE did not count. |
| INDETERMINATE | Report the map; nothing is written as a decision; a 64M rung is a new pre-registration. |
| any DOES-NOT-COUNT (DNC: a gate failed) or STOPPED label | Report the label with its gate; nothing is written as a decision. |

### 1.2 Hypotheses (primary readout R1 on F)

- **H-ARTIFACT** — the instrument or the recipe moves the number. *Refuted by* every gate of the step-1 list passing (§6.1).
- **H-ERASED** — 16M tokens of general text do not restore ROBOT-HOP's MMLU cloze accuracy. *Predicts* S(ROBOT-HOP, 16M)
  CI upper < θ_low. **H-RECOVERABLE** — they do. *Predicts* gain = acc(ROBOT-HOP) − acc(SHUFFLE) with CI lower > 0 and
  S CI lower ≥ θ_low = 0.30 at 16M. Each is refuted by the other's observation.
- **H-READOUT** — the AFFINE map on the final-norm output restores what FULL restores. *Predicts* ρ_affine =
  S(AFFINE)/S(ROBOT-HOP) with CI lower ≥ 0.70. *Refuted by* ρ_affine CI upper ≤ 0.30. Its prior is low (Hong et al.,
  §12.2: recovery after unlearning was located in late MLP layers and attention). The test is cheap: 4,198,400 trainable parameters.
- **H-LAST-LAYERS** — adapters on decoder layers 15–17 alone restore it. *Predicts* ρ_last3 CI lower ≥ 0.70 when READOUT
  did not land; *refuted by* ρ_last3 CI upper ≤ 0.30. **H-BODY** — only adapters on all 18 layers restore it: both ρ CI uppers ≤ 0.30.
- **H-DEPTH** (design.md's identifier; the claim is only a sign) — at 4M, VLM-HOP has the higher S. *Predicts*
  Δ = S(VLM-HOP) − S(ROBOT-HOP) at 4M with CI lower > 0. *Refuted by* CI upper < 0.

### 1.3 Refutation table

| pair | separating observation | arms |
|---|---|---|
| H-ARTIFACT vs any | G-PRE, G-IDENTITY, G-FLOOR, G-SHUFFLE values | PARENT, FLOOR, SHUFFLE, wrappers at init |
| H-ERASED vs H-RECOVERABLE | S(ROBOT-HOP, 16M) against θ_low; gain over SHUFFLE | ROBOT-HOP ×3, SHUFFLE ×3, FLOOR ×3, PARENT |
| content vs each window's bag of words or format | gain over SHUFFLE (same windows, word order destroyed; label RECOVERED-WITHOUT-WORD-ORDER); R1 against R2 | ROBOT-HOP, SHUFFLE |
| H-READOUT vs H-LAST-LAYERS vs H-BODY | ρ_affine, then ρ_last3, against 0.70 and 0.30 | AFFINE ×3, LAST3 ×3, ROBOT-HOP ×3 |
| H-DEPTH vs not | Δ at 4M | VLM-HOP, ROBOT-HOP, PARENT, FLOOR at 4M |

### 1.4 Literature — what is and is not new

The memo (39 queries, `literature_2026-11-02.md`) found no paper that measures a VLA backbone's text recovery against a
text-data budget, none that tests a final-norm plus readout refit on a generative LM, and none that compares the action
hop with the VLM hop on one parent (memo §C1–C3). Limits on novelty: Zhang et al. (CCL 2024) restore an instruction-tuned
LLM's MMLU with general Common Crawl text at one budget; Hu et al. (2406.13356), Lynch et al. (2402.16835) and Deeb & Roger
(2410.08827) restore unlearned knowledge with little related text (above 88 % for pretrained facts in Deeb & Roger),
after unlearning, not a modality hop. Dominguez-Olmedo et al. (2407.07890) and Feng et al. (2506.00688) separate the
letter readout from the content readout, so R1 cloze is primary. No published PaliGemma-1 MMLU exists (memo D(d)).

## 2. The measurement and the exact instruments

### 2.1 Primary measurement, readouts

Quantity: MMLU cloze accuracy (R1) on F. Models: the §3 checkpoints at 16M tokens (steps 1–2) and 4M (step 3), against
FLOOR and PARENT at the same rung. Pairing: item position. Summaries: S, gain over SHUFFLE, ρ_affine, ρ_last3, Δ.
Interval: paired item bootstrap, 2,000 draws, seed 1337, every arm resampled with one index vector per draw; percentile
95 % CI for step 1 and every gate, 97.5 % for steps 2 and 3; draws with a non-positive denominator dropped and counted
(`infra/pg/swap_back.py:134-150`, extended to many arms). Seeds pool per item; PARENT has one seed.

- **R1 CLOZE (primary).** `infra/pg/text_eval.py:632-807`: subject header, five dev exemplars
  `question\nAnswer: <gold text>\n\n`, the test question ending at `Answer:`, the four choice texts as continuations; summed
  log-probability banked per candidate with its token count; decision = argmax of the per-token mean; chance 0.25. REUSED
  with `revision=` added to `load_dataset` (`:711`). NEW: log-softmax over rows [0:256000]; cross-item batching if G-BATCH passes.
- **R2 LETTER (secondary).** `text_eval.py:258-345` (5-shot, `' A'..' D'` logits at the last position), REUSED with
  `revision=` added (`:278`). NEW: bank the `'A'..'D'` surface logits (single-token asserted) and the actual top token
  over rows [0:256000], decoded, with its fp32 probability. The decision stays on `' A'`; the other surface is reported.
- **R3 PERPLEXITY (fit check, not a capability readout).** NEW, BOS protocol of `text_eval.py:349-405`: wikitext-103-raw test
  at `b08601e…` (§4), whole split; windows of BOS + 1023 tokens at stride 512; the first window scores 1023 targets, each
  later one its last 512; ppl = exp(NLL sum / scored tokens). Read at budget 0 and 16M only; in-distribution for training.
- **Continuations** (P1–P3). Greedy, 32 tokens, BOS, per checkpoint: `The capital of France is`; `Water boils at a temperature of`; `In the history of the Roman Empire,`.

### 2.2 Training loss and modules (NEW unless cited)

- **Loss.** Next-token cross-entropy over the 1023 non-BOS targets of every window and the object's full head, mean
  over the step; the final-norm output is cut into 256-position slices whose full-vocabulary fp32 logits are reduced to
  a CE sum before the next slice and recomputed in backward. Unchunked 1024 × 257k logits do not fit (audit 2.9, 5.7).
- **FULL.** `infra/pg/relearn.py:92-136, 293-312` as is (hand-rolled, not peft): every decoder `nn.Linear` except embed/head,
  rank 256, α = r, A ~ N(0, 1/r), B = 0, fp32 masters, per-module seed sha1(f"{seed}:{name}"); all else frozen, norms included.
- **AFFINE.** y = (I + Δ)·n + b in fp32 on the final-norm output n, before the frozen tied head; trainable Δ (2048 × 2048, init
  0), b (init 0), the final RMSNorm weight; weight decay pulls toward the identity. The head is never trained (audit 1.11).
- **LAST3.** FULL restricted to the 21 linears of decoder layers 15–17 (of 0–17) plus the final RMSNorm weight; 52,299,776 parameters.
- **Optimizer.** torch AdamW, weight decay 0.01 on every trainable tensor, default betas and eps, no clipping (`relearn.py:208`);
  micro-batch 2, accumulation 16; warmup ⌈0.03 S_N⌉ steps, cosine to 0.1 × peak at S_N. Each rung is its own run on the first
  W_N = 32·S_N kept windows; seeds 1337/1338/1339 set adapter init and window order; lr per §6.2; a non-finite loss raises.

## 3. Design — arms, rungs, seeds, halves (roster: 41 trained checkpoints + 4 budget-0 objects = 45)

The decisive experiment is ROBOT-HOP with FULL at 16M against SHUFFLE and FLOOR (step 1); the rest is follow-up.

| arm | object | trains (learning rate) | seed-1337 rungs | seeds 1338, 1339 | D | F | role |
|---|---|---|---|---|---|---|---|
| PARENT* | PARENT | FULL (VLM-HOP's pick) | 1M (J5), 4M, 16M | — | all | 0, 4M, 16M | S ceiling; G-IDENTITY (b) |
| FLOOR* | FLOOR | FULL (VLM-HOP's pick) | 1M (J5), 4M, 16M | 16M | all | 0, 4M, 16M ×3 | S zero (never-learned control); G-FLOOR |
| VLM-HOP* | VLM-HOP | FULL (own pick, J3) | 1M (J3 pick), 4M, 16M | — | all | 0, 4M, 16M | G-RECIPE; step 3 |
| ROBOT-HOP* | ROBOT-HOP | FULL (§6.2 rate rule: VLM-HOP's pick unless J3b's beats it) | 1M (the J3b run at that rate), 4M, 16M | 16M | all | 0, 4M, 16M ×3 | steps 1–3 |
| ROBOT-HOP-SHUFFLE* | ROBOT-HOP | FULL (ROBOT-HOP's rate), shuffled windows | 1M, 4M, 16M | 16M | all | 16M ×3 | word order vs bag of words (step 1) |
| ROBOT-HOP-AFFINE* | ROBOT-HOP | AFFINE (J4 pick) | 1M, 4M, 16M | 16M | all | 16M ×3 | step 2 |
| ROBOT-HOP-LAST3* | ROBOT-HOP | LAST3 (J4b pick) | 1M, 4M, 16M | 16M | all | 16M ×3 | step 2 |
| learning-rate search | VLM-HOP; ROBOT-HOP | FULL ×3, AFFINE ×3, LAST3 ×3 on VLM-HOP; FULL ×3 on ROBOT-HOP (J3b); J3 and J3b ×5 after P-RECIPE | 1M | — | all | — | §6.2 picks and rate rule; 10 of the 12 are not ladder rungs |

Budget 0: four objects, both halves. F reads: 4 (budget 0) + 4 (4M) + 17 (16M) = 25, nothing else. Not in this run:
ROBOT-HOP-2 (π0.5; pin b211f3d4 untested, VLAT read 7de66397; the first successor), VLM-HOP-AFFINE at 4M and 16M, an
early-layer arm (FIRST3), budgets above 16M, full fine-tuning, MMLU-format data, images.

## 4. Data

- **Corpus.** `Salesforce/wikitext`, `wikitext-103-raw-v1`, train, revision `b08601e04326c79dfdd32d625aee71d232d685c3`
  (`gutenberg_gb1.py:34`), 1,801,350 rows; G-PRE (b) reads `wikitext-2-raw-v1` test from the same repo at the same revision.
  A document runs from one top-level heading row (regex `^ = [^=].* = $`) to the next; empty rows dropped. Documents in file
  order are tokenized once (gemma-2b, `add_special_tokens=False`), joined with EOS (id 1), cut into consecutive 1023-token
  chunks, each prefixed with BOS (id 2): windows of 1024 (W17's had no BOS).
- **MMLU.** `cais/mmlu`, config `all`, revision `c30699e8356da336a370243923dbaf21066bb9fe` (HF API, read 2026-11-03),
  passed to every `load_dataset` call (G-PIN).
- **Contamination.** Any window sharing an 8-token sequence with any MMLU test question or choice text (each stripped,
  tokenized alone) is dropped before rungs are cut; the count is logged; rungs count kept windows. Positive control: a
  window with a planted MMLU question is dropped (offline gate, G-DATA). P-DATA and P-FLOOR change the filter (§6.4).
- **SHUFFLE.** The same kept windows, positions 1…1023 permuted inside each window by one `torch.Generator` seeded 1337 in
  window order, shared by every SHUFFLE seed. SHUFFLE keeps each window's bag of words and destroys word order.
- **Manifest** (`data_manifest.json`): per rung window count, realized tokens, sha256 of the int32 token array, dropped
  windows, revisions; asserted: train 1,801,350 rows, R3 test 4,358 rows, MMLU n = 14,042, |D| = 6,589, |F| = 7,453.
- **Split and parity.** Whole templated subjects fall in one half (audit 2.11): moral_scenarios' 895 items share one hash
  (`eb5773c1246b`, odd), all in F, 12.0 % of F; PARENT's VLAT letter accuracy is 41.65 on D, 40.37 on F. F is sealed until
  the thresholds commit and read once in S-C. Objects differ only in their own embedding/head rows and decoder.

## 5. Controls — each tied to a claim

| control | claim it guards | kind |
|---|---|---|
| G-PRE: swap-back letter (a), ERLANGEN ppl (b) and PCR cloze (c) reproductions, per-item | shells and readouts compute what earlier runs computed | positive (known number) |
| G-IDENTITY: wrappers at init = unwrapped (a); PARENT's MMLU cloze accuracy on D does not fall at 16M (b) | the code adds nothing at step 0; the recipe does not remove present content | identity pairs |
| FLOOR at every rung, 3 seeds at 16M | 16M tokens do not teach the content to a model without it | null (never-learned) |
| ROBOT-HOP-SHUFFLE, 3 seeds | gains need word order, not each window's bag of words or the format | shuffle |
| VLM-HOP at 1M (G-RECIPE, when S₀,D(VLM-HOP, 0) ≤ 0.70); seeds 1338/1339 at 16M with the per-seed sign check | the recipe restores content that exists; the verdict is not one seed | positive (recipe); seed |

A structured null exists if specificity is ever claimed: PCR's matched-random-ΔW decoder (`policy_content_readout.py:76`); not run here.

## 6. Metrics and frozen decision rules

### 6.1 Gates (each registered failing input is a dry-run test)

| id | quantity | pass | if it fails | registered failing input |
|---|---|---|---|---|
| G-PIN | a wrapper on `from_pretrained`, `hf_hub_download` and `load_dataset` raises when `revision` is None (REUSED loaders satisfy it through `revision=` at their call sites, §9.2); resolved commit = pin; sha256 of every weight file recorded before any readout; PG1 `lm_head`, if stored, bitwise = `embed_tokens`; `tokenizer_parity` (`text_eval.py:548-559`) gemma-2b vs PaliGemma tokenizer on every R1/R2 string and P1–P3; median row cosine of π0 head rows [0:256000] with PG1 `embed_tokens` rows [0:256000] exceeds the same statistic with rows offset by one by ≥ 0.5, and the same for PG1 against gemma-2b | all true | job raises; P-PIN | call without revision; sha mismatch; one id differs; head rows rolled by one |
| G-BANK | a job reading π0 finds S3 `weights/derived/pi0_base_25c379b5_lm.safetensors` with the manifest sha256, unless it is the banking job J1a | found, equal | job raises; P-PIN | object absent; one byte changed |
| G-PRE | (a) swap-back shell (`vlat_swapback.py:90-129`), R2 on D: PARENT 41.65, VLM-HOP decoder 27.80, ROBOT-HOP decoder 25.24, FLOOR 24.33, and per-item agreement with VLAT's `per_item` on D; (b) ERLANGEN-protocol ppl over the full head, `wikitext-2-raw-v1` test at `b08601e…`: PARENT 11.7903, VLM-HOP OWN-EMBED shell 22.2218; (c) budget-0 R1 on D for PARENT, FLOOR, ROBOT-HOP against PCR's `<arm>.cloze_per_item` for `base`, `floor`, `pi0`, ROBOT-HOP scored over its full head as PCR scored it; before scoring (c), PCR's `policy_content_readout.json` (14,177 B) is asserted to hold `meta.pi0.source_sha` = 25c379b5…, `n_items` 14,042 and `seeds.floor` 1337, and each arm's bank `per_item_hash` restricted to D to equal ours | (a) ± 1.0 point and ≥ 97 % agreement; (b) ± 2 %; (c) ≥ 97 % per-item agreement and accuracy within 0.5 point | pivot P-PRE; an arm whose PCR reference fails an assert is REFERENCE-MISMATCH: its (c) does not count and never enters P-PRE's shell branch | 2 points off; 90 % agreement; ppl 3 % off; PCR `source_sha` changed |
| G-BATCH | PARENT, 200 D items, R1 batched vs unbatched per-candidate summed log-prob | max abs diff ≤ 1e-3 | unbatched R1 everywhere; slow cost row | sums shifted by 2e-3 |
| G-DATA | realized tokens per rung (1M, 4M, 16M only; the smoke rung is exempt); filter control; dropped share; every job's rung token-array sha256 = the manifest's | realized in [0.98, 1.02] × N; planted window dropped; dropped share ≤ 0.20; sha equal | raise; nothing trains; P-DATA (§6.4) | 0.97 × N; planted window kept; one token changed |
| G-SAMPLE | every §10 sample file, D and F (F: `sealed/samples/` only, synced in S-C step 2), has its sha256 and the three answers (§9.6) in a committed `JOURNAL.md` before `--phase unblind` | all present | step-1 DNC | one file absent from the journal |
| G-RANGE | acc_PARENT(R1, D, budget 0) − 0.25 | in [0.08, 0.60] | step-1 DNC; absolute restatement (§6.3) reported | PARENT acc 0.30 |
| G-IDENTITY | (a) PARENT and ROBOT-HOP with FULL, AFFINE, LAST3 at init vs unwrapped, 200 D items, per-candidate R1 sums; (b) acc_D(PARENT, 16M) − acc_D(PARENT, 0), hw = the D half-width of that paired difference | (a) ≤ 1e-3; (b) ≥ −max(2·hw, 0.02); an increase is reported, not gated | (a) raise, P-IDENTITY; (b) step-1 DNC, absolute restatement reported | B ≠ 0 at init; PARENT 5 points lower |
| G-FLOOR | acc_D(FLOOR, 16M, seed 1337); hw = D half-width of acc_D(FLOOR, 16M) − acc_D(FLOOR, 0) | in [0.20, acc_D(FLOOR, 0) + 2·hw] | pivot P-FLOOR | FLOOR acc 0.30 |
| G-RECIPE | read only if S₀,D(VLM-HOP, 0) ≤ 0.70; on D∖G: S(VLM-HOP, 1M) at the pick; paired acc(VLM-HOP, 1M) − acc(VLM-HOP, 0) | S in [0.10, 1.5] and that difference's CI lower > 0 | pivot P-RECIPE; no π0 training before it passes. S₀ > 0.70: does not count, π0 training proceeds, a NOT-RECOVERABLE-AT-16M label carries RECIPE-UNVERIFIED | S 0.05; untrained adapter; S₀ 0.80 |
| G-FIT | mean train CE over the last 10 % of steps vs the first step's CE, every trained checkpoint; that mean on every non-FLOOR, non-SHUFFLE arm | lower by ≥ 0.01 nats; and ≥ 1.0 nats | that checkpoint DNC; relaunch once | flat loss log; final CE 0.0065 |
| G-SHUFFLE | SHUFFLE at 16M with 3 seeds banked; per window the token multiset equals the source's; final train CE above ROBOT-HOP's, same seed | all true | step-1 DNC | seed 1339 absent; CE equal |
| G-SEAL | `relearn_analyze.py --phase unblind`, before it syncs or reads any F file beyond `sealed/samples/`: (i) sha256 of the latest committed `thresholds.json` is in `git log -p JOURNAL.md`; (ii) no F aggregate in any `job.log` or `metrics.json`, and `results/*/sealed/` holds nothing but `samples/` | both | step 1 DNC(G-SEAL); every label of every step stamped SEAL-BROKEN; the unblind still runs once and its F numbers are EXPLORATORY | unblind without committed sha; F accuracy printed; an F `per_item` file synced early |
| G-READOUT | `metrics.json → readout_validity` per step: fit on both sides (G-FIT of its arms), positive control (G-PRE, G-RECIPE or its not-counted record), identity pair (G-IDENTITY a). Step 2's positive control is FULL's: X7's AFFINE and LAST3 gains on VLM-HOP at 1M (acc_D at the J4, J4b picks − acc_D at budget 0) are reported beside the step-2 label, and a BODY label rests on G-FIT for those two trainers | all three present | that step DNC (G-READOUT), stamped | identity value missing |

### 6.2 Thresholds, frozen now, and room to fail

θ_low = 0.30 (room check below). Locus bands 0.70 and 0.30. Learning-rate grids, each at 1M, read on D: FULL {2e-5, 1e-4,
5e-4} on VLM-HOP (J3; plus {1e-3, 2e-3} after P-RECIPE); AFFINE {1e-4, 5e-4, 2e-3} (J4) and LAST3 {1e-4, 5e-4, 2e-3} (J4b)
on VLM-HOP. Pick = argmax acc(R1) on G, exact ties to the smaller lr. PARENT and FLOOR use VLM-HOP's FULL pick r_V; AFFINE
and LAST3 arms use the J4 and J4b picks. J3b runs FULL on ROBOT-HOP at exactly J3's rates (after G-RECIPE passes or does
not count), so it holds a run at r_V; r_B = its pick. **Rate rule** (`--phase lrpick`): ROBOT-HOP and SHUFFLE use r_B if
r_B ≠ r_V and acc_G(ROBOT-HOP, 1M, r_B) − acc_G(ROBOT-HOP, 1M, r_V), paired over ROBOT-HOP's 1,904 G items, has 95 % CI
lower > 0 (§2.1 bootstrap); otherwise r_V. The journal records r_V, r_B, that difference and its CI. If the rate used ≠
r_V, every step-1 label carries LR-MISMATCH. No π0 number enters any threshold.

Room to fail, at the thresholds commit, on D. hw_S = half-width of the 95 % CI of S_D(VLM-HOP, 1M) against FLOOR@1M and
PARENT@1M, scaled by √(6589/7453). Pass if θ_low ≥ 2·hw_S and 1 − θ_low ≥ 2·hw_S; otherwise θ_low = 2·hw_S, before any F
read, with a dated note naming "§6.2 θ_low". The check runs once per data version, each time from 0.30: on the S-A windows
and, if P-FLOOR fires, on its rebuilt windows; the latest value is used and both choices stay in the journal. If 1 − 2·hw_S
< 2·hw_S, every step-1 label carries ROOM-NARROW. Registered failing inputs: hw_S 0.20 → θ_low 0.40; hw_S 0.30 → ROOM-NARROW.
Expected: a gap near 0.17 (PCR, second-hand) and n = 6,589 give hw_S near 0.08–0.10; 2·hw_S near 0.15–0.20 passes.

### 6.3 The verdict, as a script runs it (on F, after the gates)

```
step 1 (ROBOT-HOP FULL, 16M, seeds pooled; 95 % intervals) — the gate for steps 2 and 3:
  if any of G-PRE, G-SAMPLE, G-RANGE, G-IDENTITY, G-FLOOR, G-SHUFFLE, G-SEAL, G-READOUT failed: DNC(<gates>)
  elif gain.lo > 0 and S.lo >= θ_low and gain_s > 0 for each seed s: RECOVERABLE
  elif S.lo >= θ_low and gain.hi <= 0: RECOVERED-WITHOUT-WORD-ORDER
  elif S.hi < θ_low: NOT-RECOVERABLE-AT-16M   (+ RECIPE-UNVERIFIED if G-RECIPE did not count)
  else: INDETERMINATE   (note SEED-SIGN if only the per-seed check failed)
  every step-1 label carries ROOM-NARROW and LR-MISMATCH where §6.2 set them
steps 2 and 3 run in parallel after step 1, each at α = 0.025 (97.5 % intervals):
step 2 (16M, seeds pooled): DNC(step 1) unless step 1 == RECOVERABLE; DNC if G-FIT failed for AFFINE or LAST3
  READOUT if ρ_affine.lo >= 0.70; elif LAST-LAYERS if ρ_last3.lo >= 0.70
  elif BODY if ρ_affine.hi <= 0.30 and ρ_last3.hi <= 0.30; else MIXED
  BODY and MIXED carry LR-BIAS when step 1 carries LR-MISMATCH (§8)
step 3 (seed 1337, 4M): a verdict only if step 1 in {RECOVERABLE, RECOVERED-WITHOUT-WORD-ORDER,
  NOT-RECOVERABLE-AT-16M}, else EXPLORATORY
  VLM-HOP-HIGHER-S-AT-4M if Δ.lo > 0; ROBOT-HOP-HIGHER-S-AT-4M if Δ.hi < 0; else UNRESOLVED
if G-SEAL failed: every label of every step also carries SEAL-BROKEN (§6.1)
```

Absolute restatement (EXPLORATORY, beside a G-RANGE or G-IDENTITY (b) DNC): gain CI lower > 0 and acc(ROBOT-HOP) −
acc(FLOOR) CI lower > 0.02. Exploratory, no verdict: n_half per arm (budget where S reaches 0.5, log-linear over the D
ladder, censored at 1M and 16M) and its ROBOT-HOP/VLM-HOP ratio; R2 against R1 at every checkpoint (where the
Dominguez-Olmedo prediction, letter moving less than cloze under non-MCQ text, lands or not); R3; R1 summed vs mean.

### 6.4 Pre-mortem: failures and the responses fixed now

- **P-PRE.** Shell branch: G-PRE (b) fails on VLM-HOP while PARENT passes and the PaliGemma wrapper (`load_pg1`,
  `infra/pg/lacuna_shell.py:104`, same job, same windows) is within 2 % of 22.2218, or G-PRE (c) fails on ROBOT-HOP only →
  fix the shell, rerun the offline gate, relaunch on a fresh prefix; a second shell miss → STOPPED (G-PRE-SHELL), with
  the PCR and wrapper comparisons reported. Any other G-PRE miss → relaunch once; a second miss → STOPPED (G-PRE).
- **P-PIN.** G-PIN or G-BANK fails → rerun J1a once on a fresh prefix; a second failure → STOPPED (G-PIN or G-BANK).
  **P-IDENTITY.** G-IDENTITY (a) fails → code defect: fix, rerun the offline gate, relaunch; a second failure → STOPPED (G-IDENTITY).
- **P-RECIPE.** G-RECIPE fails → J3 extended once by FULL at {1e-3, 2e-3} (dated note), J5 rerun at the new pick; a second
  failure → STOPPED (G-RECIPE), recipe named, no π0 training. G-RECIPE not counted (S₀ > 0.70) → no pivot.
- **P-FLOOR.** G-FLOOR fails (read after S-B wave 1, before any ROBOT-HOP or VLM-HOP 4M/16M run) → filter tightened
  once (6-token sequences, MMLU dev texts added; dated note); windows rebuilt; PARENT and FLOOR (4M, 16M), J3, J3b and J5
  rerun on them; picks, rate rule, G-RECIPE and room check (from 0.30) recomputed; `relearn-thresholds-v2` committed; every
  later arm trains on the rebuilt windows. J4 and J4b are not rerun: AFFINE and LAST3 keep rates picked on the old windows
  (§8). A second failure, or the 6-token filter dropping > 0.20 → STOPPED (G-FLOOR or G-DATA): no F read; D map reported.
  A FLOOR gain from generic language learning, not MMLU text, survives any filter and ends STOPPED (G-FLOOR); the report names this cause.
- **P-DATA.** The 8-token filter drops > 0.20 of windows → 13-token sequences once (dated); a realized-token or sha failure →
  pipeline fixed, offline gate rerun, fresh prefix; a second failure of either kind → STOPPED (G-DATA).
- **Divergence** → relaunch once, identical config; a second non-finite loss → that checkpoint DNC (G-FIT). **OOM** at
  micro-batch 2 → micro-batch 1, accumulation 32 (same 32 windows per step), logged in `env.json`.
- **Capacity.** Every launch passes `--type g6e.2xlarge` (else `config.py:33` falls back to `g6e.4xlarge`, `pg.py:676-678`).
  `InsufficientInstanceCapacity` → retry every 3 min, 4 attempts (`infra/aws_pg/operations/mendel/OPERATIONS.md:37`),
  then `--type g6e.4xlarge` ($3.00424/h), at most 2 at once, live vCPU ≤ 32. **Lost instance** → relaunch the unfinished rung.
- **Samples show a wrong input** → fix the readout, rerun every number from it. **INDETERMINATE** → reported; nothing added.
  **Any STOPPED (<gate>)** ends the run: no later launch, no `--phase unblind`; the D map is reported.

## 7. Statistical plan

One bootstrap engine for every interval (§2.1); each statistic reports point, CI, draws kept and dropped with the reason.
Step 1 is the gate, at α = 0.05 (95 % percentile intervals). Steps 2 and 3 run in parallel after it, each at α = 0.025
(97.5 % percentile intervals): family-wise α = 0.05 over the three (D11). Inside step 2, AFFINE is read before LAST3.
Nothing else is confirmatory. Absolute differences in points stand beside every S and ρ; per-seed S and gain give the
seed range. Systematic terms: the R1 decision variant; the G-BATCH difference; the per-item agreement on D of ROBOT-HOP's
budget-0 R1 over its full head (G-PRE c) with R1 over rows [0:256000] (both banked in J1b).

## 8. Threats to validity

| threat | effect on the result | mitigation |
|---|---|---|
| decoder extraction wrong; a hub revision changes (audit 1.2) | an arm measures a different model than VLAT's or PCR's | G-PIN, G-BANK, G-PRE (a, c) per item on the same extracted decoders; strict loads |
| tied head (audit 1.11) | "affine" moves the input embedding | head frozen; AFFINE acts after the final norm |
| π0's head rows not in PaliGemma's order; tokenizer differs | ids misread | head-row cosine against rows offset by one (G-PIN); `tokenizer_parity` on every string |
| softmax support differs by object (256,000 / 257,152 / 257,216 rows) | readouts normalize over different sets | every readout over rows [0:256000]; G-PRE (b, c) use the known number's support |
| sdpa mask defect (audit 2.15); no-BOS windows (audit 2.9) | wrong logits; an unstable forward | eager asserted in `env.json`; BOS in every window, asserted offline |
| under-delivered budget (W17 retain: 2.048M of 5.9M) | a rung is not its budget | realized tokens logged; G-DATA fails below 0.98 × N |
| `[:64]` hash collisions (audit 2.11); moral_scenarios is 12.0 % of F | halves differ in subject mix; thresholds set on D meet another mix on F | pairing by position; S normalizes by PARENT and FLOOR on the same half; hw_S scaled to F's n; stated limitation |
| contamination | FLOOR or any arm learns MMLU text | 8-token filter with a planted control; G-FLOOR read before the π0 ladder (P-FLOOR keeps data parity) |
| thin margin | INDETERMINATE | room check §6.2; three seeds at 16M |
| recipe too weak (rank, lr) | a false NOT-RECOVERABLE | G-RECIPE on VLM-HOP; widened grid once; RECIPE-UNVERIFIED when G-RECIPE cannot be read (LoRA rank limits, Biderman et al. 2405.09673) |
| recipe too strong | PARENT's MMLU cloze accuracy on D falls | G-IDENTITY (b); PARENT per rung enters S |
| learning rates tuned on VLM-HOP; ROBOT-HOP's own pick noisy near the floor; pick and G-RECIPE on one item set | ROBOT-HOP and SHUFFLE train at VLM-HOP's FULL rate, the rate of S's FLOOR and PARENT, unless J3b's pick beats it (§6.2 rate rule). When it does, S's FLOOR and PARENT trained at another rate, and ρ is biased low (toward BODY) because AFFINE and LAST3 keep VLM-HOP-tuned rates; otherwise every ROBOT-HOP trainer runs at a VLM-HOP-tuned rate and the bias in ρ has unknown sign. After P-FLOOR, AFFINE and LAST3 rates come from the old windows. G-RECIPE biased upward | the rate rule (a J3b pick within noise of r_V leaves ROBOT-HOP at r_V); LR-MISMATCH on every step-1 label and LR-BIAS on BODY and MIXED when the rates differ; a READOUT or LAST-LAYERS label holds against the low bias; X12 locus on D; pick on G, G-RECIPE on D∖G |
| SHUFFLE keeps each window's bag of words | gain over SHUFFLE understated | the intended subtraction; RECOVERED-WITHOUT-WORD-ORDER labels the case; SHUFFLE's R2 reported |
| FLOOR learns from 16M tokens | S's zero rises | FLOOR per rung enters S; G-FLOOR ceiling from FLOOR's own budget-0 accuracy |
| LAST3 layer choice | 3 of 18 is a convention, stated, not tuned | no FIRST3 arm; LAST-LAYERS reads "three late layers suffice" |
| R3 in-distribution; single seed on the ladder | low ppl without capability; 1M/4M and step 3 rest on one seed | R3 is a fit check only; seeds at 16M carry steps 1–2 |
| OOM, throughput, eval cost; 4xlarge fallback | budget overrun | smoke measurement; G-BATCH; ceiling §12.1 priced at the 4xlarge rate |
| D/F split file lost; spot interruption | split not rebuildable; lost work | the split is a pure hash rule, hashes banked; `pg` is on-demand only (§0.1 correction 1) |

## 9. Runbook and blind protocol

### 9.1 Infrastructure checklist (read before the first launch)

Launcher `./infra/aws_pg/pg` (read `.claude/skills/aws-pg/SKILL.md`, `infra/aws_pg/pg.py`); profile `fuelos`, region
`us-east-1` on every AWS call; `--type g6e.2xlarge` (L40S 48 GB, on demand), AMI `ami-0cee78ee4b1c24614` (`config.py:39`),
four at once (32 vCPU); `--weights models--google--gemma-2b,models--google--paligemma-3b-pt-224`; π0 from the S3 derived
object. Watch `metrics.json` and `pg watch`, never `job.log`; liveness by instance id or artifact time; `pg kill`;
`--budget-min` = 1.5 × estimate. Runs (`<run>`): S-A `j1a_bank`, `j1b_budget0`, `j2_smoke`, `j3_lr_full`, `j4_lr_affine`,
`j4b_lr_last3`, `j5_ends_1m`, `j3b_lr_full_robot`; S-B `sb_parent`, `sb_floor`, `sb_robot`, `sb_shuffle`, `sb_affine`,
`sb_last3`, `sb_vlm`; S-C `sc_{robot,shuffle,affine,last3,floor}_s{1338,1339}` (10), `sc_feval_1`, `sc_feval_2`. Artifacts
`s3://pg-lineage-769063704696/results/relearn/<run>_a<k>/`, k from 1, fresh per attempt. After `STATUS`: `aws s3 sync
s3://pg-lineage-769063704696/results/relearn/<run>_a<k>/out/ studies/relearn/results/<run>/ --exclude 'sealed/*' --profile
fuelos --region us-east-1`. `sealed/samples/` is synced alone in S-C step 2 (the same command on `out/sealed/samples/`, after
the predictions commit); the rest of `sealed/` only by `--phase unblind`.

### 9.2 NEW / REUSED record (verified at `a59e6be54`, 2026-11-03; loader row re-checked at `28156a408`; re-verified at freeze)

| item | file:line | status |
|---|---|---|
| `adapter_target_names`, `make_adapter`, `attach_adapters` | `infra/pg/relearn.py:92-136, 293-312` | REUSED (FULL); filtered copy for LAST3 NEW |
| `_bare_decoder`, `_random_decoder_sd`, PG1 extraction | `infra/aws_pg/jobs/vlat_retention.py:35-57, 72-82` | REUSED; `revision=` added (NEW) |
| `_own_head_key`, `_extract_own`, `_build_ownembed_model`; `remap_backbone_lm` | `infra/aws_pg/jobs/ownembed_retention.py:29-78`; `infra/pg/pi0_port.py:18-29` | REUSED; pins and S3 source NEW |
| swap-back shell; ERLANGEN ppl; `load_pg1` | `infra/pg/vlat_swapback.py:36-129`; `infra/aws_pg/jobs/erlangen_c6b.py:81-106`; `infra/pg/lacuna_shell.py:104` → `infra/pg/inherit_pg1.py:35-41` | REUSED, revision added (G-PRE, P-PRE only): `load_swapback_model(base_revision=9cf48e52…)` (its default, `ENTITIES["L0_g1"].revision`, is None, `:102-107`); ERLANGEN's tokenizer and `load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision=b08601e…)` (`:81-82` pass none); `load_pg1(sha=35e4f464…)` (None resolves the current revision). These call-site arguments satisfy the G-PIN wrapper |
| `mmlu_cloze` and helpers; `mmlu_choice_logits` | `infra/pg/text_eval.py:632-807; 258-345` | REUSED, revision added (`:711`, `:278`); rows [0:256000], batching, `'A'` surface, top token NEW |
| BOS window pattern; `tokenizer_parity` | `infra/pg/text_eval.py:349-405; 548-559` | pattern for R3 (NEW); REUSED |
| `is_discovery`, `is_confirmation`, `is_grid_subset`; `boot_s_text`; `hf_online_setup` | `infra/pg/w16_probes.py:210-222`; `infra/pg/swap_back.py:134-150`; `infra/pg/diff_harvest.py:30` | REUSED; joint multi-arm resampling NEW |
| PCR bank reader (G-PRE c); VLAT `per_item` reader (G-PRE a); revision guard and head-row cosine (G-PIN) | S3 banks per §0.2 | NEW |
| data pipeline, filter, SHUFFLE, chunked CE, AFFINE, trainer, R3, samples, banking; analysis (lr pick, room check, thresholds, verdict, seal); one dry-run test per registered failing input | `infra/pg/relearn_core.py`, `infra/aws_pg/jobs/relearn_cell.py`; `scripts/relearn_analyze.py`; `infra/pg/test_relearn_core.py` | NEW (S-A) |

### 9.3 Session S-A — substrate (no F file opened)

1. Write the NEW code. Offline gate, local, no weights: `pytest infra/pg/test_relearn_core.py` green — every §6.1 and §6.2
   failing input fails; chunked CE = unchunked on a tiny vocabulary; wrappers at init are the identity; LAST3 targets 21
   linears plus the norm; SHUFFLE keeps multisets; R3 scores each token once; the verdict tree returns every label on planted
   data; the dry-run writes samples for R1, R2, R3 and continuations. Re-verify the §9.2 record against the tree. Write the
   budget note; `pg ps`, `pg audit`. Commit. **The user tags `relearn-freeze-v1.0`; nothing launches before it.**
2. J1a, the banking job: download π0 at its pin, record sha256, extract decoder + head, upload the derived object; G-PIN,
   G-BATCH; G-PRE (a) and (c) for PARENT and FLOOR ((c) reads the PCR files from S3), (b) for PARENT; budget-0 R1/R2/R3 for
   PARENT and FLOOR, D in the open, F to `sealed/`. J1b, once the derived object exists: the same for VLM-HOP and ROBOT-HOP;
   G-PRE (a) for both decoders, (b) for the VLM-HOP shell with the `load_pg1` wrapper beside it, (c) for ROBOT-HOP (full head
   and rows [0:256000] both banked). The D samples are opened and G-SAMPLE's answers journaled before any number is written.
3. J2 smoke on VLM-HOP at 0.25M (FULL, AFFINE, LAST3): tok/s per arm type; G-IDENTITY (a) on PARENT and ROBOT-HOP;
   200-item D samples, opened and journaled. The measured throughput and R1 time replace the §12.1 estimates (dated entry).
4. J3 (FULL), J4 (AFFINE), J4b (LAST3) on VLM-HOP at 1M, D readouts; `relearn_analyze.py --phase lrpick`. J5: PARENT@1M
   and FLOOR@1M at VLM-HOP's FULL pick, D readouts; then G-RECIPE (P-RECIPE as §6.4). J3b (FULL on ROBOT-HOP at 1M at J3's
   rates), D readouts; `--phase lrpick` applies the §6.2 rate rule. Each pick, G-RECIPE and the rate rule is computed only
   after the D samples of the checkpoints it reads are opened and G-SAMPLE's three answers journaled.
5. `--phase thresholds`: G-RANGE, the room check, `thresholds.json`; commit `JOURNAL.md` with its sha256; tag
   `relearn-thresholds-v1`, record SHA and UTC. Write `HANDOFF.md`.

### 9.4 Session S-B — the ladder (seed 1337)

Seven jobs, at most four at once. Wave 1: `sb_parent`, `sb_floor` (4M, 16M); once their D samples are journaled, `--phase
discovery` reads G-FLOOR and G-IDENTITY (b) before wave 2 (P-FLOOR as §6.4). Wave 2: `sb_robot`, `sb_vlm` (4M, 16M),
`sb_shuffle`, `sb_affine`, `sb_last3` (1M, 4M, 16M). Each job trains its rungs in order, banks
`adapters/<rung>.safetensors` inside the loop, reads D (R1, R2; R3 at 16M) and writes samples; the 4M checkpoints of
ROBOT-HOP, VLM-HOP, PARENT and FLOOR also write F to `sealed/`, unopened. Each job's D samples are opened and journaled
(G-SAMPLE) before `--phase discovery` journals G-FIT and the D ladder; `HANDOFF.md`.

### 9.5 Session S-C — seeds, unblind once, close

1. Ten seed jobs at 16M: D readouts, F to `sealed/`; `sc_feval_1` and `sc_feval_2` load the banked seed-1337 16M
   adapters of the seven starred arms and write F to `sealed/`. The seed jobs' D samples are opened and journaled.
2. G-SHUFFLE, G-READOUT. JOURNAL.md gets one predicted label, point value and probability per GRID.md row 1a–3c, from the
   D ladder; commit. Then sync `sealed/samples/` of every run that wrote F and nothing else (§9.1: per-item sample files, no
   aggregate, no `metrics.json`); journal each file's sha256 and G-SAMPLE's three answers for F; commit. Only then
   `relearn_analyze.py --phase unblind --thresholds-sha256 <sha>`, once: it checks G-SEAL, syncs the rest of `sealed/`, runs §6.3.
3. A different model reads the artifacts before any result is written. Then fill GRID.md, retag CLAIMS.md, write
   `RESULT.md`, regenerate every figure, write the closeout README and `HANDOFF.md`.

### 9.6 Blind protocol, journal, handoff, closeout

F per-item files live only under `results/<run>/sealed/`; jobs print no F aggregate and write none under `sealed/samples/`
(G-SEAL). Journal entries: date · what changed · why · what is open; predictions before the unblind, never backfilled.
G-SAMPLE answers, per readout × arm: is the input as specified (header, five shots, BOS, half); is the output in the
expected format; is the scored quantity what the model produced. Analysis phases before the unblind raise if an input
job's sample sha256s are not in the committed journal. Status reports open with `run / unrun / parked` over the 45
checkpoints. No question is asked mid-run. Closeout: no imported threshold; no frozen rule reinterpreted after the unblind
(a wrong rule is reported with both readings and a dated amendment); a critic's change regenerates every table and figure.

## 10. Artifacts

Paths below are relative to `studies/relearn/results/<run>/`, synced from S3 `results/relearn/<run>_a<k>/out/` (§9.1).

- **Samples**, at `samples/<readout>_<arm>_<rung>_<seed>.json` (D) and `sealed/samples/…` (F, synced and opened in S-C step 2).
  R1/R2: the first right and first wrong item, plus D positions 0 and 1000 through every checkpoint, each with the prompt
  as the model saw it (ids and text), the four candidates with summed log-prob, token count and per-token mean (R1) or both
  letter surfaces (R2), the top token and its probability, prediction, gold. R3: the first and the highest-NLL window.
  `continuations_<arm>_<rung>_<seed>.json`: P1–P3. `samples_index.json`: sha256s.
- **Per run**: `metrics.json` (D numbers and gate values; F only after the unblind), `per_item_<readout>_<half>.json`,
  `train_log.jsonl` (step, loss, lr, tokens), `adapters/<rung>.safetensors`, `data_manifest.json`, `env.json`,
  `events.jsonl`, `progress.json`. Closeout `registry.json`: every number and figure → script, input sha256, label.
- **Figures** (PNG and PDF; title states the finding; null drawn; provenance footer): F1 R1 accuracy vs budget on D, all
  arms, chance line; F2 S at 16M on F with CI and seed points, θ_low line, SHUFFLE's S drawn as the null; F3 ρ_affine,
  ρ_last3 with the 0.30/0.70 bands; F4 Δ at 4M; F5 R2 against R1 per arm; F6 R3 at budget 0 and 16M.

## 11. Prediction grid

`GRID.md` holds the empty grid (hypothesis × readout × rung, frozen rule, prediction from the journal (§9.5 step 2),
blank verdict), filled one to one after the unblind.
`RESULT.md` table 1: arm | seeds | acc_D 0/1M/4M/16M | acc_F | S_F | gain | ρ | R2 | R3 | label.

## 12. Compute budget and references

### 12.1 GPU-hours and run counts, then dollars

Inputs: full arm 4,000–5,500 tok/s on L40S (audit 5.3, 5.7, estimate); AFFINE 0.4×, LAST3 0.5× (estimates, measured in
the smoke); per checkpoint and half R2 6 min (audit 5.5), R1 8 min batched or 25 unbatched (estimate, no artifact; measured
in J1 and J2), R3 3 min at budget 0 and 16M only; π0 banking 0.2 h; G-PRE (a) 4 × 6 min, (b) 0.03 h, (c) one extra full-head
R1 on D; G-BATCH 0.05 h; smoke reads 0.25 h; 0.12 h per launch (REALIZEDNULL's 6.3–7.3 min). Runs: 44 training (S-A 17,
S-B 17, S-C 10); D readouts 45 (18/17/10); F readouts 25 (4/4/17); 27 launches (8/7/12); 256.3M full-arm-equivalent tokens.

| session | training GPU-h | readouts GPU-h (batched) | other GPU-h | total batched | total if G-BATCH fails | dollars batched (unbatched) | wall-clock, 4 boxes |
|---|---|---|---|---|---|---|---|
| S-A | 0.57–0.79 | 5.87 | 1.49 | 7.9–8.2 | 14.5–14.7 | $18 ($32–33) | ≈ 5–6 h |
| S-B | 6.07–8.34 | 5.25 | 0.84 | 12.2–14.4 | 18.1–20.4 | $27–32 ($41–46) | ≈ 6–8 h |
| S-C | 6.31–8.67 | 6.80 | 1.44 | 14.6–16.9 | 22.2–24.6 | $33–38 ($50–55) | ≈ 4–5 h |
| **total** | 13.0–17.8 | 17.9 | 3.8 | **34.6–39.5** | **54.8–59.6** | **$78–89 ($123–134)** | |

Ceiling: 59.6 GPU-h plus one P-PRE rerun of J1a and J1b (5.7 h), P-RECIPE (2.6 h) with J3b's two added rates (1.2 h),
P-FLOOR (PARENT and FLOOR ladders, J3, J3b, J5; 11.3 h) and one lost ROBOT-HOP job (3.1 h) = 83.4 GPU-h: $187 at
$2.24208/h; $251 if every hour ran on `g6e.4xlarge`, over the study ceiling, where the parking order applies. **Study
ceiling $250**, kept in the dated note `infra/aws_pg/operations/relearn/<date>_budget.md` (one row per job: prefix,
instance id, type, hours, dollars); no launch that would cross it starts. Parking order for unrun checkpoints:
VLM-HOP@16M; the 1M and 4M rungs of SHUFFLE, AFFINE, LAST3; the step-3 4M checkpoints; the step-2 arms at 16M; the step-1
arms last. vast.ai is blocked ($4.49 headroom).

### 12.2 References — read for the specific claim (quotes, locations, read depth: `literature_2026-11-02.md` §B)

- Dominguez-Olmedo et al., 2407.07890 (HTML<100k): "the standard MMLU evaluation conflates knowledge-testing with
  testing a models’ ability to answer multiple choice questions." (Sec. 3.2). predicted-by the letter/cloze split.
- Feng et al., 2506.00688 (HTML): letter scoring "tend[s] to recover the base model's MCQ accuracy on WMDP-Bio"; for text
  probability "an analogous trend does not hold, particularly for NPO models." (Sec. 4.3). predicted-by the split.
- Hong et al., 2410.06606 (HTML): methods "alter the way knowledge is extracted by changing activations or model's attention"
  (Sec. 5); unembedding/norm cosine > 0.999. consistent-with H-BODY, H-LAST-LAYERS; the prior against H-READOUT.
- consistent-with H-RECOVERABLE: Zhang et al., CCL 2024 (PDF pp.1–9, Sec. 3.1); Jain et al., 2311.12786 (Sec. 5.1; the
  never-learned control); Deeb & Roger, 2410.08827 (Sec. 5.1); Lynch et al., 2402.16835 and Hu et al., 2406.13356 (memo §B3).
- consistent-with VLM-HOP recovering: Lin et al., VILA, 2312.07533 (PDF pp.4–5, Sec. 3.3). consistent-with H-ERASED at
  budget 0: Guruprasad et al., MultiNet, 2512.11315 (Sec. 1; read through PaliGemma's head). consistent-with the "recipe
  too weak" threat: Biderman et al., 2405.09673 (Abstract).

Queries: the memo's §A (39, 2026-11-02), e.g. `pi0 PaliGemma MMLU text capability loss robot fine-tuning`; `fine-tune only
lm_head unembedding recover capability lost after fine-tuning language model`.
