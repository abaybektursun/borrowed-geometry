# RELEARN — pre-registration (DRAFT, not yet frozen)

Can general English text, with no question-answer format, bring back π0's MMLU cloze accuracy, and is the loss at the
readout, in the last three layers, or spread through the body? This document fixes the objects, the measurement, the
arms, the thresholds and the runbook before any data exists.

## 0. Status and provenance

| field | value |
|---|---|
| status | **DRAFT v1**, 2026-11-02. Freeze = tag `relearn-freeze-v1.0` made by the user (SHA, UTC written here). Later changes are dated amendments in §0.4. |
| thresholds commit | tag `relearn-thresholds-v1`, made by the executor at the end of S-A (§9.3), before any F file is opened |
| written | branch `science/relearn` from `main` at `9183806c3`; nothing outside `studies/relearn/` was modified |
| method | `~/.claude/skills/research-spec/SKILL.md` Phase 0–1; repo `CLAUDE.md` |
| parents | coordinator's design memo and brief (2026-11-02); already-done audit (2026-11-02, re-checked against the tree); literature memo (2026-11-02, 39 queries; copied unchanged into this folder as `literature_2026-11-02.md` before the freeze) |
| live files (executor) | `JOURNAL.md` (from the first launch), `HANDOFF.md`, `GRID.md` (filled at the unblind), `CLAIMS.md` (IDs C1…), `results/`, `figures/`, `RESULT.md` (after the critic) |

### 0.1 Corrections to the brief, from the artifacts

1. **Price, no spot.** `g6e.2xlarge` on demand is $2.24208/h; $1.861/h is `g6e.xlarge` (`studies/realizednull/gpu_selection_2026-11-01.md:165-166`);
   the audit's $1.86 came from a journal estimate. `pg` is on-demand only (`infra/aws_pg/pg.py:141`, no market options).
2. **R3 corpus.** `wikitext-103-raw-v1` test has 4,358 rows and 732,610 parquet bytes, the same text as `wikitext-2-raw-v1`
   test (HF `datasets-server` size API, read 2026-11-02). "The first 1M tokens" does not exist; R3 scores the whole split.
3. **Perplexity known numbers.** `text_eval.py:356-367` is a docstring. The artifact is S3 `results/erlangen_c6b2/out/erlangen_c6b.json`:
   `arms.gemma1.base_ppl` 11.790308, `arms.pg1_positive_control.base_ppl` 22.221810, on 64 × 512 tokens of wikitext-2-raw
   test, BOS-prefixed (`erlangen_c6b.py:81-106`), PG1 in the PaliGemma wrapper (`:147-151`). G-PRE uses that protocol.
4. **Revisions.** VLAT recorded `source_sha` 9cf48e52…, 35e4f464…, 25c379b5… — the pins here (S3
   `results/vlat_retention_{disc,conf}/out/retention.json → results.<ckpt>.source_sha`); its π0.5 was 7de66397…, not b211f3d4….
5. **Missing endpoints.** H-DEPTH's S at 4M needs PARENT and FLOOR at 4M on F; both F readouts are added. The room check
   is degenerate as briefed (S(FLOOR) = 0, S(PARENT) = 1 at one rung) and its 1M checkpoints were planned for S-B; it
   uses budget-0 endpoints (S₀, §6.2) and PARENT@1M, FLOOR@1M move into S-A.
6. **Code facts.** At r = 256 the rank cap (`relearn.py:114`) binds nowhere; 313,786,368 trainable parameters. `mmlu_cloze`
   ends at `text_eval.py:829` and starts with the subject header (`:51-53`). `ENTITIES` has no revision (`entities.py:49-55`).

### 0.2 Already-done audit — prior measurements on these cells

| measurement | result | artifact |
|---|---|---|
| VLAT budget-0 letter, swap-back shell, n = 14,042 | gemma-2b 40.97, PG1 27.35, π0 25.18, floor 24.33 | S3 `results/vlat_retention_{disc,conf}/out/retention.json → results.*.mmlu.acc_pct`; `archive/borrowed-geometry/results/vlat/metrics.json` |
| ERLANGEN BOS ppl, wikitext-2 test 64×512 | gemma-2b 11.7903; PG1 (wrapper) 22.2218 | S3 `results/erlangen_c6b2/out/erlangen_c6b.json` |
| SAV-A letter relearning on MMLU-format QA, F, 16k | π0 27.05/26.26/27.51 %; PG1 38.29/39.06/34.72 %; random 25.57/25.12/25.32 % | `archive/borrowed-geometry/results/sav/metrics.json` (audit 4.2) |
| SHARP-2 π0 64k letter | S 0.360 [0.283, 0.435] | `archive/borrowed-geometry/results/sharpen/sharpen_metrics.json → sharp2.S_pi0_64k` |
| W17 retain arm (the only general-text run; PG2, no BOS, 2.048M of 5.9M intended tokens) | +0.94–1.30 pp letter over floor | `archive/borrowed-geometry/results/w17/{controls,metrics}.json` |
| PCR own-embed cloze, second-hand | base 41.80, floor 24.60, π0 24.16 | audit 4.10; expectations only, never gates |

No old run banked an adapter (audit 3.2). No cloze number after general-text relearning on PG1 or π0 exists; nor a readout or last-layers refit.

### 0.3 Objects, defined once

- **PARENT.** `google/gemma-2b` at `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`, as is: 18 layers, width 2048, vocabulary
  256,000, head tied to the input embedding.
- **OWN-EMBED shell.** The gemma-2b architecture resized to an object's own vocabulary, its own embedding copied in and
  tied as the head, its decoder layers and final norm swapped in, strict load (`infra/aws_pg/jobs/ownembed_retention.py:29-78`).
- **VLM-HOP.** OWN-EMBED shell (257,216 rows) with PaliGemma-1's `embed_tokens`, decoder layers and final norm from
  `google/paligemma-3b-pt-224` at `35e4f46485b4d07967e7e9935bc3786aad50687c`, extracted as `vlat_retention.py:76-84`.
- **ROBOT-HOP.** OWN-EMBED shell (257,152 rows) with π0's `paligemma.lm_head` [257152, 2048] as tied embedding and head,
  decoder and final norm via `remap_backbone_lm` (`infra/pg/pi0_port.py:16-28`) from `lerobot/pi0_base` at
  `25c379b52ba2ff8788cab921758a3cc3fe3f77f2`. **ROBOT-HOP-2** (exploratory): the same from `lerobot/pi05_base` at `b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba`.
- **FLOOR.** PARENT with every 2-D decoder matrix replaced by N(0, std of that matrix), fp32 draw, seed 1337; norms and
  embedding/head kept (`_random_decoder_sd`, `infra/aws_pg/jobs/vlat_retention.py:45-57`).
- **Forward condition (every readout, every arm).** Bare causal text LM, no image tokens, eager attention, bf16 weights, fp32
  logits/log-softmax/loss; tokenizer `google/gemma-2b` with BOS; text ids coincide across the three vocabularies (G-PIN).
- **Budget N.** Non-BOS training tokens 1M, 4M, 16M. A step is 32 windows × 1023 = 32,736 tokens; S_N = ⌈N / 32,736⌉ =
  31, 123, 489 steps (realized 1,014,816 / 4,026,528 / 16,007,904 tokens). Smoke rung 0.25M: 8 steps.
- **D, F.** MMLU test (14,042 items) by `int(sha1(question[:64])[:12], 16)`: even → D (6,589), odd → F (7,453)
  (`infra/pg/w16_probes.py:210-216`). Items pair by position in the canonical (sorted subject, row) order; the hash
  sequence is asserted equal as a tripwire (the hash collides on templated subjects, `reprice_unblind.py:29-30`).
- **acc(arm, N)**: R1 accuracy on a half, a fraction; pooled arms take the per-item mean over seeds. **S(arm, N)** =
  (acc(arm, N) − acc(FLOOR, N)) / (acc(PARENT, N) − acc(FLOOR, N)), FLOOR and PARENT at the same rung. **S₀** uses the
  budget-0 FLOOR and PARENT (§6.2 only). Absolute accuracies stand beside every S.

### 0.4 Amendments — none yet; post-freeze changes are dated entries here, and the frozen text is never edited.

## 1. Question, hypotheses, refutation table

### 1.1 The decision this run makes

| outcome (F, 16M) | what is done next |
|---|---|
| RECOVERABLE + READOUT | Write: "language loss in π0 is a readout misalignment; a 4.2M-parameter affine refit restores most of it." |
| RECOVERABLE + LAST-LAYERS | Write: "three late layers suffice to restore it" (not "late layers are special": no early-layer arm, §8). |
| RECOVERABLE + BODY or MIXED | Write the matched depth contrast: π0 against PaliGemma-1 on one parent at one text budget (step 3). |
| NOT-RECOVERABLE-AT-16M | Write the contrast with π0 at the floor at 16M tokens, stated as measured, beside VLM-HOP's recovery. |
| INDETERMINATE | Report the map; nothing is written as a decision; a 64M rung is a new pre-registration. |
| any DOES-NOT-COUNT (DNC: a gate failed) or STOPPED label | Report the label with its gate; nothing is written as a decision. |

### 1.2 Hypotheses (primary readout R1 on F)

- **H-ARTIFACT** — the instrument or the recipe moves the number. *Refuted by* every gate of the step-1 list passing (§6.1).
- **H-ERASED** — the content is gone at this budget. *Predicts* S(ROBOT-HOP, 16M) CI upper < θ_low. **H-RECOVERABLE** —
  general text brings it back. *Predicts* gain = acc(ROBOT-HOP) − acc(SHUFFLE) with CI lower > 0 and S CI lower ≥
  θ_low = 0.30 at 16M. Each is refuted by the other's observation.
- **H-READOUT** — the loss is a misalignment of the final readout. *Predicts* ρ_affine = S(AFFINE)/S(ROBOT-HOP) with CI
  lower ≥ 0.70. *Refuted by* ρ_affine CI upper ≤ 0.30. Its prior is low: Hong et al. (2410.06606) found unlearning left
  the unembedding and norms nearly unchanged (cosine > 0.999) and located recovery in the last 2–3 MLP layers and
  attention (§12.2). The refuting observation is cheap: 4,198,400 trainable parameters at about 0.4× the full cost.
- **H-LAST-LAYERS** — the loss sits in decoder layers 15–17. *Predicts* ρ_last3 CI lower ≥ 0.70 when READOUT did not
  land; *refuted by* ρ_last3 CI upper ≤ 0.30. **H-BODY** — only the whole body restores it: both ρ CI uppers ≤ 0.30.
- **H-DEPTH** — the robot hop is deeper than the VLM hop. *Predicts* Δ = S(VLM-HOP) − S(ROBOT-HOP) at 4M with CI lower
  > 0. *Refuted by* CI upper < 0.

### 1.3 Refutation table

| pair | separating observation | arms |
|---|---|---|
| H-ARTIFACT vs any | G-PRE, G-IDENTITY, G-FLOOR, G-SHUFFLE values | PARENT, FLOOR, SHUFFLE, wrappers at init |
| H-ERASED vs H-RECOVERABLE | S(ROBOT-HOP, 16M) against θ_low; gain over SHUFFLE | ROBOT-HOP ×3, SHUFFLE ×3, FLOOR ×3, PARENT |
| content vs token statistics or format | gain over SHUFFLE (same tokens, order destroyed); R1 against R2 | ROBOT-HOP, SHUFFLE |
| H-READOUT vs H-LAST-LAYERS vs H-BODY | ρ_affine, then ρ_last3, against 0.70 and 0.30 | AFFINE ×3, LAST3 ×3, ROBOT-HOP ×3 |
| H-DEPTH vs not | Δ at 4M | VLM-HOP, ROBOT-HOP, PARENT, FLOOR at 4M |

### 1.4 Literature — what is and is not new

The memo (39 queries, 2026-11-02) found no paper that measures a VLA backbone's text recovery against a text-data
budget, none that tests a final-norm plus readout refit on a generative LM, and none that compares the action hop with
the VLM hop on one parent (memo §C1–C3). Two lines limit the novelty: Zhang et al. (CCL 2024) restore an
instruction-tuned LLM's MMLU with general Common Crawl text at one budget; Dominguez-Olmedo et al. (2407.07890) and Feng
et al. (2506.00688) separate the letter readout from the content readout, the old program's defect, so R1 cloze is
primary here. No published PaliGemma-1 MMLU exists (memo D(d)); every baseline is this study's own. Quotes: §12.2.

## 2. The measurement and the exact instruments

### 2.1 Primary measurement, readouts

Quantity: MMLU cloze accuracy (R1) on F. Models: the §3 checkpoints at 16M tokens (steps 1–2) and 4M (step 3), against
FLOOR and PARENT at the same rung. Pairing: item position. Summaries: S, gain over SHUFFLE, ρ_affine, ρ_last3, Δ.
Interval: paired item bootstrap, 2,000 draws, seed 1337, every arm resampled with one index vector per draw, percentile
95% CI; draws with a non-positive denominator dropped and counted (`infra/pg/swap_back.py:134-150`, extended to many
arms). Seeds pool per item; PARENT has one seed.

- **R1 CLOZE (primary).** `infra/pg/text_eval.py:632-829` as is: subject header, five dev exemplars
  `question\nAnswer: <gold text>\n\n`, the test question ending at `Answer:`, the four choice texts as continuations;
  summed log-probability banked per candidate with its token count; decision = argmax of the per-token mean; chance
  0.25. NEW: cross-item batching, used only if G-BATCH passes.
- **R2 LETTER (secondary).** `text_eval.py:258-345` as is (5-shot, `' A'..' D'` logits at the last position). NEW: bank
  the `'A'..'D'` surface logits (single-token asserted) and the actual top token, decoded, with its fp32 probability. The
  decision stays on `' A'`; the other surface is reported.
- **R3 PERPLEXITY (fit check, not a capability readout).** NEW, BOS protocol of `text_eval.py:349-405`: wikitext-103-raw
  test at `b08601e04326c79dfdd32d625aee71d232d685c3`, whole split, documents as §4; windows of BOS + 1023 tokens at
  stride 512; the first window scores 1023 targets, each later one its last 512; ppl = exp(NLL sum / scored tokens). R3
  is in-distribution for the relearning data (same corpus, train split).
- **Continuations.** Greedy, 32 new tokens, BOS-prefixed, per checkpoint: P1 `The capital of France is`;
  P2 `Water boils at a temperature of`; P3 `In the history of the Roman Empire,`.

### 2.2 Training loss and modules (NEW unless cited)

- **Loss.** Next-token cross-entropy over the 1023 non-BOS targets of every window, mean over the step; the final-norm
  output is cut into 256-position slices whose full-vocabulary fp32 logits are reduced to a CE sum before the next slice
  and recomputed in backward. Unchunked 1024 × 257k logits do not fit (audit 2.9, 5.7).
- **FULL.** `infra/pg/relearn.py:92-136, 293-312` as is (hand-rolled, not peft): every decoder `nn.Linear` except
  embed/head, rank 256, α = r, A ~ N(0, 1/r), B = 0, fp32 masters, per-module seed sha1(f"{seed}:{name}"); every other
  parameter frozen, norms included.
- **AFFINE.** y = (I + Δ)·n + b in fp32 on the final-norm output n, before the frozen tied head; trainable Δ (2048 × 2048,
  init 0), b (init 0), the final RMSNorm weight. The head is never trained: a tied head moves the input embedding (audit
  1.11). With the Δ parametrization weight decay pulls toward the identity.
- **LAST3.** FULL restricted to the 21 linears of decoder layers 15, 16, 17 (of 0–17), plus the final RMSNorm weight;
  52,299,776 trainable parameters.
- **Optimizer.** torch AdamW, weight decay 0.01 on every trainable tensor, default betas and eps, no clipping (as
  `relearn.py:208`); micro-batch 2, accumulation 16; warmup ⌈0.03 S_N⌉ steps, cosine to 0.1 × peak at S_N. Each rung is
  its own run on the first W_N = 32·S_N kept windows (nested in data); seeds 1337/1338/1339 set adapter init and window
  order. A non-finite loss raises.

## 3. Design — arms, rungs, seeds, halves (roster: 41 trained checkpoints + 5 budget-0 objects = 46)

The decisive experiment is ROBOT-HOP with FULL at 16M against SHUFFLE and FLOOR (step 1); the rest is follow-up.

| arm | object | trains | seed-1337 rungs | seeds 1338, 1339 | D | F | role |
|---|---|---|---|---|---|---|---|
| PARENT* | PARENT | FULL | 1M (S-A), 4M, 16M | — | all | 0, 4M, 16M | S ceiling; G-IDENTITY |
| FLOOR* | FLOOR | FULL | 1M (S-A), 4M, 16M | 16M | all | 0, 4M, 16M ×3 | S zero (never-learned control); G-FLOOR |
| VLM-HOP* | VLM-HOP | FULL | 1M (= lr run), 4M, 16M | — | all | 0, 4M, 16M | recipe positive control (G-RECIPE); step 3 |
| ROBOT-HOP* | ROBOT-HOP | FULL | 1M, 4M, 16M | 16M | all | 0, 4M, 16M ×3 | steps 1–3 |
| ROBOT-HOP-SHUFFLE* | ROBOT-HOP | FULL, shuffled windows | 1M, 4M, 16M | 16M | all | 16M ×3 | content vs token statistics (step 1) |
| ROBOT-HOP-AFFINE* | ROBOT-HOP | AFFINE | 1M, 4M, 16M | 16M | all | 16M ×3 | step 2 |
| ROBOT-HOP-LAST3* | ROBOT-HOP | LAST3 | 1M, 4M, 16M | 16M | all | 16M ×3 | step 2 |
| VLM-HOP-AFFINE | VLM-HOP | AFFINE | 1M (= lr run), 4M, 16M | — | all | — | corroboration, last in queue |
| ROBOT-HOP-2 | ROBOT-HOP-2 | FULL | 1M, 4M, 16M | — | all | 0 | exploratory, last in queue |

Budget 0 (5 objects, both halves); the six lr-search checkpoints are read on D only; F reads 5 + 4 (4M) + 17 (16M) = 26,
nothing else. Not in this run: an early-layer arm (FIRST3), budgets above 16M, full fine-tuning, MMLU-format data, images.

## 4. Data

- **Corpus.** `Salesforce/wikitext`, `wikitext-103-raw-v1`, train, revision `b08601e04326c79dfdd32d625aee71d232d685c3`
  (pin of `infra/aws_pg/jobs/gutenberg_gb1.py:34`), 1,801,350 rows. A document runs from one top-level heading row
  (regex `^ = [^=].* = $`) to the next; empty rows dropped; rows concatenated as stored. Documents in file order are
  tokenized once (gemma-2b, `add_special_tokens=False`), joined with EOS (id 1), cut into consecutive 1023-token chunks,
  each prefixed with BOS (id 2): windows of 1024. The W17 retain arm had no BOS (audit 2.9).
- **Contamination.** Any window sharing an 8-token sequence with any MMLU test question or choice text (each stripped,
  tokenized alone) is dropped before rungs are cut; the count is logged; rungs count kept windows. Positive control: a
  window with a planted MMLU question is dropped (offline gate, G-DATA).
- **SHUFFLE.** The same kept windows, positions 1…1023 permuted inside each window by one `torch.Generator` seeded 1337
  in window order; the permutation is shared by every SHUFFLE seed.
- **Manifest** (`data_manifest.json`): per rung the window count, realized tokens, sha256 of the int32 token array,
  dropped windows, tokenizer and dataset revisions; MMLU `cais/mmlu` `all` resolved commit, n = 14,042 and |F| = 7,453 asserted.
- **Split and parity.** D/F as §0.3; whole templated subjects fall in one half (audit 2.11). F is sealed until the
  thresholds commit and read once in S-C. Objects differ only in their own embedding/head rows and decoder.

## 5. Controls — each tied to a claim

| control | claim it guards | kind |
|---|---|---|
| G-PRE swap-back letter and ERLANGEN ppl reproductions | shells and readouts compute what earlier runs computed | positive (known number) |
| G-IDENTITY: wrappers at init = unwrapped (a); PARENT at 16M ≈ at 0 (b) | the code adds nothing at step 0; the recipe does not damage present content | identity pairs |
| FLOOR at every rung, 3 seeds at 16M | 16M tokens do not teach the content to a model without it | null (never-learned) |
| ROBOT-HOP-SHUFFLE, 3 seeds | gains need ordered text, not unigram statistics or format | shuffle |
| VLM-HOP at 1M (G-RECIPE); seeds 1338/1339 at 16M with the per-seed sign check | the recipe restores content that exists; the verdict is not one seed | positive (recipe); seed |

## 6. Metrics and frozen decision rules

### 6.1 Gates (each registered failing input is a dry-run test)

| id | quantity | pass | if it fails | registered failing input |
|---|---|---|---|---|
| G-PIN | every hub call passes `revision=`; resolved commit = pin; sha256 of every weight file recorded before any readout; PG1 `lm_head`, if stored, bitwise = `embed_tokens`; `tokenizer_parity` (`text_eval.py:548-559`) gemma-2b vs PaliGemma tokenizer on every R1/R2 string and P1–P3; all ids < 256,000 | all true | job raises; nothing banked | call without revision; sha mismatch; one id differs |
| G-BANK | a job reading π0/π0.5 finds S3 `weights/derived/pi0_base_25c379b5_lm.safetensors` (or `pi05_base_b211f3d4_lm`) with the manifest sha256, unless it is the banking job J1a | found, equal | job raises | object absent; one byte changed |
| G-PRE | (a) swap-back shell (`vlat_swapback.py:90-133`), R2 on all 14,042: PARENT 40.97, VLM-HOP decoder 27.35, ROBOT-HOP decoder 25.18, FLOOR 24.33; (b) ERLANGEN-protocol ppl: PARENT 11.7903, VLM-HOP OWN-EMBED shell 22.2218 | (a) ± 1.0 point; (b) ± 2 % | pivot P-PRE | 2 points off; ppl 3 % off |
| G-BATCH | PARENT, 200 D items, R1 batched vs unbatched per-candidate summed log-prob | max abs diff ≤ 1e-3 | unbatched R1 everywhere; slow cost row | sums shifted by 2e-3 |
| G-DATA | realized tokens per rung; filter control; dropped share | realized in [0.98, 1.02] × N; planted window dropped; dropped share ≤ 0.20 | raise; nothing trains | 0.97 × N; planted window kept |
| G-SAMPLE | every §10 sample file has its sha256 and the three answers (§9.6) in a committed `JOURNAL.md` | all present | step-1 DNC | one file absent from the journal |
| G-RANGE | acc_PARENT(R1, D, budget 0) − 0.25 | in [0.08, 0.60] | step-1 DNC; absolute restatement (§6.3) reported | PARENT acc 0.30 |
| G-IDENTITY | (a) PARENT and ROBOT-HOP with FULL, AFFINE, LAST3 at init vs unwrapped, 200 D items, per-candidate R1 sums; (b) \|acc_D(PARENT, 16M) − acc_D(PARENT, 0)\| | (a) ≤ 1e-3; (b) ≤ 2 × the D half-width of that paired difference | (a) raise; (b) step-1 DNC, absolute restatement reported | B ≠ 0 at init; PARENT 5 points lower |
| G-FLOOR | acc_D(FLOOR, 16M, seed 1337) | in [0.20, 0.25 + 2 × its D half-width] | pivot P-FLOOR | FLOOR acc 0.30 |
| G-RECIPE | S_D(VLM-HOP, 1M) at the chosen lr; paired acc_D(VLM-HOP, 1M) − acc_D(VLM-HOP, 0) | S in [0.10, 1.5] and that difference's CI lower > 0 | pivot P-RECIPE; no π0 training before it passes | S 0.05; untrained adapter |
| G-FIT | mean train CE over the last 10 % of steps vs the first step's CE, every trained checkpoint | lower by ≥ 0.01 nats | that checkpoint DNC; relaunch once | flat loss log |
| G-SHUFFLE | SHUFFLE at 16M with 3 seeds banked; per window the token multiset equals the source's; final train CE above ROBOT-HOP's, same seed | all true | step-1 DNC | seed 1339 absent; CE equal |
| G-SEAL | `relearn_analyze.py --phase unblind` finds sha256(`thresholds.json`) in `git log -p JOURNAL.md`; no F aggregate in any `job.log` or `metrics.json` before then | both | script raises before reading `sealed/`; a found leak tags every label SEAL-BROKEN | unblind without committed sha; F accuracy printed |
| G-READOUT | `metrics.json → readout_validity` per step: fit on both sides (G-FIT of its arms), positive control (G-PRE, G-RECIPE), identity pair (G-IDENTITY a) | all three present | that step DNC (G-READOUT), stamped | identity value missing |

### 6.2 Thresholds, frozen now, and room to fail

θ_low = 0.30 (re-chosen at most once, below). Locus bands 0.70 and 0.30; DNC share 0.05; α = 0.05 per step in the fixed
sequence 1 → 2 → 3. lr grids: FULL {2e-5, 1e-4, 5e-4} on VLM-HOP at 1M; AFFINE {1e-4, 5e-4, 2e-3} on VLM-HOP-AFFINE at
1M; pick = argmax acc_D(R1), exact ties to the smaller lr; LAST3 uses the FULL lr. No π0 number enters any threshold.

Room to fail, at the thresholds commit, on D. With S₀,D(FLOOR@1M), S₀,D(PARENT@1M) and their bootstrap half-widths hw (half the 95% CI width), pass if θ_low −
S₀(FLOOR@1M) ≥ 3·hw_FLOOR and S₀(PARENT@1M) − θ_low ≥ 3·hw_PARENT. Otherwise θ_low is re-chosen once, before any F read,
as the midpoint of [S₀(FLOOR@1M) + 3·hw_FLOOR, S₀(PARENT@1M) − 3·hw_PARENT], with a dated note naming "§6.2 θ_low"; if
that interval is empty, θ_low = the midpoint of the two S₀ and every step-1 label carries ROOM-NARROW. Expected: SE near
0.005 per accuracy and a gap near 0.17 (dossier cloze 41.80 vs 24.60, second-hand) give S half-widths near 0.06–0.08.

### 6.3 The verdict, as a script runs it (on F, after the gates)

```
step 1 (ROBOT-HOP FULL, 16M, seeds pooled):
  if any of G-PRE, G-SAMPLE, G-RANGE, G-IDENTITY, G-FLOOR, G-SHUFFLE, G-SEAL, G-READOUT failed: DNC(<gates>)
  elif gain.lo > 0 and S.lo >= θ_low and gain_s > 0 for each seed s: RECOVERABLE
  elif S.hi < θ_low: NOT-RECOVERABLE-AT-16M
  else: INDETERMINATE   (note SEED-SIGN if only the per-seed check failed)
step 2 (16M, seeds pooled): DNC unless step 1 == RECOVERABLE; DNC if > 5 % of draws have S(ROBOT-HOP) <= 0
  (counted); DNC if G-FIT failed for AFFINE or LAST3
  READOUT if ρ_affine.lo >= 0.70; elif LAST-LAYERS if ρ_last3.lo >= 0.70
  elif BODY if ρ_affine.hi <= 0.30 and ρ_last3.hi <= 0.30; else MIXED
step 3 (seed 1337, 4M): a verdict only if step 1 in {RECOVERABLE, NOT-RECOVERABLE-AT-16M}, else EXPLORATORY
  ROBOT-HOP-DEEPER if Δ.lo > 0; SHALLOWER if Δ.hi < 0; else UNRESOLVED
```

Absolute restatement (EXPLORATORY, beside a G-RANGE or G-IDENTITY (b) DNC): gain CI lower > 0 and acc(ROBOT-HOP) −
acc(FLOOR) CI lower > 0.02. Exploratory, no verdict: n_half per arm (budget where S reaches 0.5, log-linear over the D
ladder, censored at 1M and 16M) and its ROBOT-HOP/VLM-HOP ratio; R2, R3; ROBOT-HOP-2; VLM-HOP-AFFINE; R1 summed vs mean.

### 6.4 Pre-mortem: failures and the responses fixed now

- **P-PRE.** G-PRE (b) fails on VLM-HOP while PARENT passes → the same job scores the PaliGemma wrapper (`load_pg1`,
  `infra/pg/lacuna_shell.py:104`) on the same windows; wrapper within 2 % of 22.2218 → the OWN-EMBED shell is wrong: fix,
  relaunch on a fresh prefix. Wrapper also off, or an (a) row off → relaunch once; a second miss → STOPPED (G-PRE).
- **P-RECIPE.** G-RECIPE fails → FULL grid widened once to {1e-3, 2e-3} (dated note); a second failure → STOPPED
  (G-RECIPE), recipe named, no π0 training. **P-FLOOR.** G-FLOOR fails → filter tightened once (6-token sequences, MMLU
  dev texts added; dated note), FLOOR ladder rerun; a second failure → STOPPED (G-FLOOR): no F read, D map reported.
- **Divergence** → relaunch once, identical config; a second non-finite loss → that checkpoint DNC (G-FIT). **OOM** at
  micro-batch 2 → micro-batch 1, accumulation 32 (same 32 windows per step), logged in `env.json`.
- **Capacity** (`InsufficientInstanceCapacity`) → retry every 3 min, 4 attempts (`infra/aws_pg/operations/mendel/OPERATIONS.md:37`),
  then `--type g6e.4xlarge` (same GPU, $3.00424/h). **Lost instance** → relaunch only the unfinished rung.
- **Samples show a wrong input** → fix the readout, rerun every number from it. **INDETERMINATE** → reported; nothing added.

## 7. Statistical plan

One bootstrap engine for every interval (§2.1); each statistic reports point, 95% CI, draws kept and draws dropped with
the reason. The three confirmatory steps are a fixed sequence at α = 0.05 each (inside step 2, AFFINE then LAST3);
nothing else is confirmatory, so no FDR correction applies. Absolute differences in points stand beside every S and ρ;
per-seed S and gain give the seed spread. Systematic terms: the R1 decision variant and the G-BATCH difference.

## 8. Threats to validity

| threat | effect on the result | mitigation |
|---|---|---|
| decoder extraction wrong; hub revision drift (audit 1.2) | an arm measures a different model than VLAT's | G-PIN, G-BANK, G-PRE (a) on the same extracted decoders; strict loads |
| tied head (audit 1.11) | "affine" moves the input embedding | head frozen; AFFINE acts after the final norm |
| π0/PG1 tokenizer or table differs | ids misread | `tokenizer_parity` on every string (G-PIN); each shell's own rows |
| sdpa mask defect (audit 2.15); no-BOS windows (audit 2.9) | wrong logits; an unstable forward | eager asserted in `env.json`; BOS in every window, asserted offline |
| under-delivered budget (W17 retain: 2.048M of 5.9M) | a rung is not its budget | realized tokens logged; G-DATA fails below 0.98 × N |
| `[:64]` hash collisions (audit 2.11) | halves differ in subject mix; hash keys collapse items | pairing by position; D and F never mixed |
| contamination | FLOOR or any arm learns MMLU text | 8-token filter with a planted control; G-FLOOR |
| thin margin | INDETERMINATE | room check §6.2; three seeds at 16M |
| recipe too weak (rank, lr) | a false NOT-RECOVERABLE | G-RECIPE on VLM-HOP; widened grid once (LoRA rank limits, Biderman et al. 2405.09673) |
| recipe too strong; lr tuned on VLM-HOP | PARENT damaged; step 3 favours VLM-HOP | G-IDENTITY (b), PARENT per rung; the lr bias is a stated limitation |
| SHUFFLE learns format or statistics anyway | gain over SHUFFLE understated | the intended subtraction; SHUFFLE's R2 reported |
| FLOOR learns from 16M tokens | S's zero rises | FLOOR per rung enters S; G-FLOOR ceiling |
| LAST3 layer choice | 3 of 18 is a convention, stated, not tuned | no FIRST3 arm; LAST-LAYERS reads "three late layers suffice" |
| R3 in-distribution; single seed on the ladder | low ppl without capability; 1M/4M and step 3 rest on one seed | R3 is a fit check only; seeds at 16M carry steps 1–2 |
| OOM, throughput, eval cost | budget overrun | smoke measurement; G-BATCH; ceiling §12.1 |
| D/F split file lost; spot interruption | split not rebuildable; lost work | the split is a pure hash rule, hashes banked; `pg` is on-demand only (§0.1-1) |

## 9. Runbook and blind protocol

### 9.1 Infrastructure checklist (read before the first launch)

Launcher `./infra/aws_pg/pg` (read `.claude/skills/aws-pg/SKILL.md`, `infra/aws_pg/pg.py`); profile `fuelos`, region `us-east-1`
on every AWS call. `g6e.2xlarge` (L40S 48 GB) on demand, AMI `ami-0cee78ee4b1c24614` (`infra/aws_pg/config.py:39`), four
at once. `--weights models--google--gemma-2b,models--google--paligemma-3b-pt-224`; π0/π0.5 from the S3 derived objects.
Artifacts `s3://pg-lineage-769063704696/results/relearn/<run>_a<k>/`, fresh per attempt. Watch `metrics.json` and
`pg watch`, never `job.log`; liveness by instance id or artifact time; `pg kill`; `--budget-min` = 1.5 × estimate.

### 9.2 NEW / REUSED record (verified against the tree at `9183806c3`, 2026-11-02)

| item | file:line | status |
|---|---|---|
| `adapter_target_names`, `make_adapter`, `attach_adapters` | `infra/pg/relearn.py:92-136, 293-312` | REUSED (FULL); filtered copy for LAST3 NEW |
| `_bare_decoder`, `_random_decoder_sd`, PG1 extraction | `infra/aws_pg/jobs/vlat_retention.py:35-57, 76-84` | REUSED; `revision=` added (NEW) |
| `_own_head_key`, `_extract_own`, `_build_ownembed_model`; `remap_backbone_lm` | `infra/aws_pg/jobs/ownembed_retention.py:29-78`; `infra/pg/pi0_port.py:16-28` | REUSED; pins and S3 source NEW |
| swap-back shell; ERLANGEN ppl; `load_pg1` | `infra/pg/vlat_swapback.py:36-133`; `infra/aws_pg/jobs/erlangen_c6b.py:81-106`; `infra/pg/lacuna_shell.py:104` | REUSED (G-PRE, P-PRE only) |
| `mmlu_cloze` and helpers; `mmlu_choice_logits` | `infra/pg/text_eval.py:632-829; 258-345` | REUSED; batching, `'A'` surface, top token NEW |
| BOS window pattern; `tokenizer_parity` | `infra/pg/text_eval.py:349-405; 548-559` | pattern for R3 (NEW); REUSED |
| `is_discovery`, `is_confirmation`; `boot_s_text`; `hf_online_setup` | `infra/pg/w16_probes.py:210-216`; `infra/pg/swap_back.py:134-150`; `infra/pg/diff_harvest.py:30` | REUSED; joint multi-arm resampling NEW |
| data pipeline, filter, SHUFFLE, chunked CE, AFFINE, trainer, R3, samples, banking; analysis (lr pick, room check, thresholds, verdict, seal); one dry-run test per registered failing input | `infra/pg/relearn_core.py`, `infra/aws_pg/jobs/relearn_cell.py`; `scripts/relearn_analyze.py`; `infra/pg/test_relearn_core.py` | NEW (S-A) |

### 9.3 Session S-A — substrate (no F file opened)

1. Write the NEW code. Offline gate, local, no weights: `pytest infra/pg/test_relearn_core.py` green — every §6.1
   failing input fails; chunked CE = unchunked on a tiny vocabulary; wrappers at init are the identity; LAST3 targets
   21 linears plus the norm; SHUFFLE keeps multisets; R3 scores each token once; the verdict tree returns every label on
   planted data; samples are written for R1, R2, R3 and continuations. Write the budget note; run `pg ps`, `pg audit`.
2. J1a, the designated banking job: download π0 and π0.5 at their pins, record sha256, extract decoder + head, upload the
   derived objects; G-PIN, G-BATCH, G-PRE (a, b); budget-0 R1/R2/R3 for PARENT and FLOOR, D in the open, F to `sealed/`.
   J1b, once the derived objects exist: the same for VLM-HOP, ROBOT-HOP, ROBOT-HOP-2. Then open the D samples and
   journal G-SAMPLE's three answers per readout × object.
3. J2 smoke on VLM-HOP at 0.25M (FULL, AFFINE, LAST3): tok/s per arm type; G-IDENTITY (a) on PARENT and ROBOT-HOP;
   200-item D samples. The measured throughput replaces the §12.1 estimate in a dated journal entry.
4. J3 (FULL ×3 lr) and J4 (AFFINE ×3 lr) on VLM-HOP at 1M, D readouts; `relearn_analyze.py --phase lrpick`. J5:
   PARENT@1M and FLOOR@1M at the chosen FULL lr, D readouts; then G-RECIPE (P-RECIPE reruns J3 and J5 at the new lr).
5. `--phase thresholds`: G-RANGE, the room check, `thresholds.json`; commit `JOURNAL.md` with its sha256; tag
   `relearn-thresholds-v1`, record SHA and UTC. Write `HANDOFF.md`.

### 9.4 Session S-B — the ladder (seed 1337)

Nine jobs, at most four at once, in this order: ROBOT-HOP, ROBOT-HOP-SHUFFLE, ROBOT-HOP-AFFINE, ROBOT-HOP-LAST3, PARENT
(4M, 16M), FLOOR (4M, 16M), VLM-HOP (4M, 16M), then VLM-HOP-AFFINE (4M, 16M) and ROBOT-HOP-2. Each job trains its rungs in
order, banks `adapters/<rung>.safetensors` inside the loop, reads D (R1, R2, R3) and writes samples; the 4M checkpoints of
ROBOT-HOP, VLM-HOP, PARENT, FLOOR also write F to `sealed/`, unopened. Each arm's first D samples are opened (G-SAMPLE);
`--phase discovery` journals G-IDENTITY (b), G-FLOOR, G-FIT and any pivot; `HANDOFF.md`.

### 9.5 Session S-C — seeds, unblind once, close

1. Ten seed jobs (ROBOT-HOP, AFFINE, LAST3, SHUFFLE, FLOOR × 1338, 1339) at 16M: D readouts, F to `sealed/`; two F-eval
   jobs load the banked seed-1337 16M weights of the seven starred arms and write F to `sealed/`.
2. G-SHUFFLE, G-READOUT; restate GRID.md's predictions in the journal and commit. `relearn_analyze.py --phase unblind
   --thresholds-sha256 <sha>`, once; open the F samples; journal G-SAMPLE for F.
3. A different model reads the artifacts before any result is written. Then fill GRID.md, retag CLAIMS.md, write
   `RESULT.md`, regenerate every figure, write the closeout README and `HANDOFF.md`.

### 9.6 Blind protocol, journal, handoff, closeout

F per-item files live only under `results/<run>/sealed/`; jobs print no F aggregate (G-SEAL). Journal entries: date ·
what changed · why · what is open; predictions before the unblind, never backfilled. G-SAMPLE answers, per readout ×
arm: is the input as specified (header, five shots, BOS, half); is the output in the expected format; is the scored
quantity what the model produced. Every status report opens with `run / unrun / parked` over the 46-checkpoint roster.
No question is asked mid-run. Closeout: no imported threshold; no frozen rule reinterpreted after the unblind (a wrong
rule is reported with both readings and a dated amendment); a critic's change regenerates every table and figure.

## 10. Artifacts

- **Samples**, at `results/<run>/samples/<readout>_<arm>_<rung>_<seed>.json` (D) and `results/<run>/sealed/samples/…`
  (F, opened at the unblind). R1/R2: the first right and first wrong item, plus D positions 0 and 1000 through every
  checkpoint, each with the prompt as the model saw it (ids and text), the four candidates with summed log-prob, token
  count and per-token mean (R1) or both letter surfaces (R2), the top token and its probability, prediction, gold. R3:
  the first and the highest-NLL window. `continuations_<arm>_<rung>_<seed>.json`: P1–P3. `samples_index.json`: sha256s.
- **Per run** (`out/`): `metrics.json` (D numbers and gate values; F only after the unblind), `per_item_<readout>_<half>.json`,
  `train_log.jsonl` (step, loss, lr, tokens), `adapters/<rung>.safetensors`, `data_manifest.json`, `env.json`,
  `events.jsonl`, `progress.json`. Closeout `registry.json`: every number and figure → script, input sha256, label.
- **Figures** (PNG and PDF; title states the finding; null drawn; provenance footer): F1 R1 accuracy vs budget on D, all
  arms, chance line; F2 S at 16M on F with CI and seed points, θ_low line; F3 ρ_affine, ρ_last3 with the 0.30/0.70 bands;
  F4 Δ at 4M; F5 R2 against R1 per arm; F6 R3 vs budget.

## 11. Prediction grid

`GRID.md` holds the empty grid (hypothesis × readout × rung, frozen rule, blank verdict), restated in the journal before the
unblind and filled one to one after it. `RESULT.md` table 1: arm | seeds | acc_D 0/1M/4M/16M | acc_F | S_F | gain | ρ | R2 | R3 | label.

## 12. Compute budget and references

### 12.1 GPU-hours and run counts, then dollars

Inputs: full arm 4,000–5,500 tok/s on L40S (audit 5.3, 5.7, estimate); AFFINE 0.4×, LAST3 0.5× (estimates, measured in
the smoke); per checkpoint and half R2 6 min (audit 5.5), R1 8 min batched or 25 unbatched, R3 3 min (estimate, D only);
0.12 h per job (REALIZEDNULL's 6.3–7.3 min per launch). Runs: 44 training (S-A 11, S-B 23, S-C 10); D readouts 46
(13/23/10); F readouts 26 (5/4/17); 27 launches (6/9/12); 281.9M full-arm-equivalent tokens.

| session | training GPU-h | eval GPU-h (batched) | total GPU-h batched | total if G-BATCH fails | dollars batched (unbatched) | wall-clock, 4 boxes |
|---|---|---|---|---|---|---|
| S-A | 0.34–0.47 | 5.65 | 7.4–7.6 | 12.5–12.7 | $17 ($28) | ≈ 4 h |
| S-B | 7.59–10.43 | 7.45 | 16.1–19.0 | 23.8–26.6 | $36–43 ($53–60) | ≈ 6–8 h |
| S-C | 6.31–8.67 | 6.80 | 14.5–16.9 | 22.2–24.6 | $33–38 ($50–55) | ≈ 4–5 h |
| **total** | 14.2–19.6 | 19.9 | **38.1–43.4** | **58.5–63.8** | **$85–97 ($131–143)** | |

Ceiling: 63.8 GPU-h plus one P-PRE relaunch (2 h), the widened lr grid (1.4 h), one FLOOR rerun (3.2 h) and one lost
ROBOT-HOP ladder (3.8 h) = 74.2 GPU-h ≈ $166; **study ceiling $170** at $2.24208/h, recorded in the dated note
`infra/aws_pg/operations/relearn/<date>_budget.md` with one row per job (prefix, instance id, type, hours, dollars) after
each job; no launch that would cross it starts; unrun arms are parked in roster order. vast.ai is blocked ($4.49 headroom).

### 12.2 References — read for the specific claim (literature memo; tags as the memo gives them)

- Zhang et al., *Pattern Shifting or Knowledge Losing?*, CCL 2024 (PDF pp.1–9): "we control the overall tokens of the
  restoring training data to be the same as those of IFT data in one epoch" (Sec. 3.1). consistent-with H-RECOVERABLE.
- Dominguez-Olmedo et al., 2407.07890 (HTML<100k): "the standard MMLU evaluation conflates knowledge-testing with
  testing a models’ ability to answer multiple choice questions." (Sec. 3.2). predicted-by the letter/cloze split.
- Feng et al., 2506.00688 (HTML): letter scoring "tend[s] to recover the base model's MCQ accuracy on WMDP-Bio"; for text
  probability "an analogous trend does not hold, particularly for NPO models." (Sec. 4.3). predicted-by the split.
- Hong et al., 2410.06606 (HTML): methods "alter the way knowledge is extracted by changing activations or model's attention"
  (Sec. 5); unembedding/norm cosine > 0.999. consistent-with H-BODY, H-LAST-LAYERS; the prior against H-READOUT (unlearning).
- Jain et al., 2311.12786 (HTML<100k): "even minimally changing the fine-tuned model’s parameters is sufficient to regain
  the pretraining capability!" (Sec. 5.1). consistent-with H-RECOVERABLE; source of the never-learned control.
- Lin et al., VILA, 2312.07533 (PDF pp.4–5): "temporarily hidden, but not forgotten" (Sec. 3.3). consistent-with VLM-HOP recovering.
- Guruprasad et al., MultiNet, 2512.11315 (HTML<100k): π0 "has completely lost its language generation capability after
  post-training on action" (Sec. 1). consistent-with H-ERASED at budget 0; read through PaliGemma's head, not π0's own.
- Biderman et al., 2405.09673 (HTML<100k): "full finetuning learns perturbations with a rank that is 10-100×greater than
  typical LoRA configurations." (Abstract). consistent-with the "recipe too weak" threat.

Queries (2026-11-02; 39 in the memo) include `pi0 PaliGemma MMLU text capability loss robot fine-tuning`; `fine-tune only
lm_head unembedding recover capability lost after fine-tuning language model`; `relearning text-only fine-tuning restores
MMLU in vision-language-action model text data amount`; `"Pattern Shifting or Knowledge Losing" ... restore base model`.
