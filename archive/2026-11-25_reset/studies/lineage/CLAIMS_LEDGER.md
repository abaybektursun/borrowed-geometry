# CLAIMS LEDGER — one line per load-bearing claim (read this before quoting anything)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Rule: specs, summaries, the application, and compaction notes cite claims by ID and copy the
status tag. A claim is quotable only with its tag. Status ∈ {VALID, VALID-scoped, VOID, UNTESTED,
HYPOTHESIS, NEGATIVE, **SUSPECT-instrument**}. A SUSPECT-instrument claim MAY NOT BE QUOTED AT ALL —
not in a spec, not in the application, not in a summary — until the named resolving measurement runs. "Validity triple" = (instrument fit on both sides · positive control fired ·
identity-pair floor). Every number here was read at the named artifact on the date shown.
"lost" = fraction of the above-floor margin lost. Numeric comparisons never cross generations.

---

# ✅ INSTRUMENT ALARM OF 2026-09-03 — RAISED AND RESOLVED THE SAME DAY

**Resolution first: no claim changed.** The alarm's mechanism was real (the blank-image letter readout
scores an off-format token surface) but its effect on every reported number is nil: re-measured on both
surfaces, the same items give the same accuracies (healthy 0.421 vs 0.421; fine-tuned 0.333 vs 0.316;
confirmation half 0.193 vs 0.193), because the four-way ranking is surface-invariant. The pipeline also
reproduces the banked CARREL per-item vectors exactly (agreement 1.000, |Δacc| 0.000). All I1 tags are
lifted. What survives is a *forward-condition* confound, not a readout defect: the blank-image shell costs
the healthy model 0.158 accuracy (0.579 text-only → 0.421 in the shell, on both surfaces), so the shell
baseline is not the model's true ability and every install claim must carry the text-only number beside
it. Detail: `2026-09-03_INSTRUMENT_INCIDENT.md`. The original alarm text is kept below.

## Original alarm text (kept; its conclusion was wrong and its mechanism was right)

Two instrument defects have been verified at the artifact. Between them they cover **every load-bearing
behavioural, causal and recovery claim this program has ever made**. Both were found by controls this
program added *after* the claims were made, which is the process working — and both mean the claims must
stop circulating until they are re-measured.

## I1 — the blank-image shell reads a surface the model never uses (found 2026-09-03, smoke 4)
Measured, n = 57, `results/mdl/S1/2_beh/smoke4/out/metrics.json`:

| model, forward | p(next token ∈ " A".." D") | argmax is a letter | MMLU letter acc |
|---|---|---|---|
| gemma-2-2b, text-only | 0.9967 | 100 % of items | 0.579 |
| the SAME decoder, PaliGemma-2 shell + blank image | 1.79e-07 | 0 % of items | 0.421 |
| PaliGemma-2 (after), same shell | 5.73e-05 | 0 % of items | 0.333 |

Cause: the PaliGemma processor appends a trailing newline after `Answer:`, so the on-format answer in the
shell is the NO-SPACE letter (`A`, id 235280), while the instrument
(`text_eval.mmlu_blankimg`, and `mmlu_cloze` with a processor) reads the space-prefixed one (`▁A`, id 586).
Both models are therefore scored by a **forced choice among four tokens neither of them would ever emit**.

What this does and does not establish:
- **Established beyond doubt:** the healthy model is off-format in the shell. The gap is seven orders of
  magnitude; no sample size makes that noise. The healthy model's letter margin is measured through a
  degraded read (0.42 in the shell vs 0.58 text-only on the same items).
- **Established:** every blank-image comparison is internally consistent — the same degraded instrument on
  both sides — so the *measurements* happened and reproduce.
- **NOT established, and now in doubt:** that "the fine-tune destroys answer production". Part of the
  measured letter loss may be the shell, not the fine-tune. The split that the whole program rests on
  (letter dies, content survives) has never been measured on the surface the models actually use.
- **CORRECTION (same day, from the artifact): the cloze arm is NOT affected, and that is worse.** REPRICE
  found this exact trailing separator in June 2026 — `mmlu_cloze` has a prompt-is-a-prefix assertion that
  fired on the image path — and FIXED the cloze scoring window, with a test. The letter readout has no such
  assertion and was never fixed. So the correctly-measured arm is cloze and the off-convention arm is the
  letter — and the claimed result is exactly "letter falls, cloze survives". The instrument-quality
  asymmetry aligns with the claimed effect. (My first reading also called a 0.544-vs-0.456 cloze parity gap
  a failure; at n = 57 that is inside noise and was not a detected effect.)
- **Not affected:** vision-skill numbers (RefCOCO/VQAv2), CKA, and any text-only readout.
- **The error does not cancel.** The fine-tuned model puts 5.73e-05 on the scored surface, the healthy one
  1.79e-07 — a factor of 320. The two models are off-format to *different* degrees, so "same broken
  instrument on both sides" does not rescue the contrast.
- **We had already recorded this trap twice.** `memory/reference_code_traps.md` carries both "the processor
  appends a trailing newline" and "never prepend a space to a target — punishes sharply-fitted models
  hardest (two published claims retracted)". The primary readout does exactly that and was never audited
  against the note. The failure was applying a known trap as a coding rule instead of an instrument gate.

**Resolving measurement (already built, running):** every letter readout now banks the no-space surface
from the same forward as `<col>-native`, plus the argmax token and its probability — four extra logit
columns, zero extra compute. The parity gate is computed on both surfaces. If parity is restored on the
native surface, the shell letter loss is a prompt-format artifact and `H_format` — the boring null this
program keeps as a live hypothesis — wins that comparison.

## I2 — the crosscoder that licensed "features are preserved" never fit (found 2026-09-02)
`C6`: FVU 8.6. A reconstruction error above 1.0 is worse than predicting the mean; the dictionary
explained nothing. Every statement of the form "the crosscoder says the features survive the fine-tune"
traces to that object. It is VOID and its retired phrasings are listed below. The only well-fit crosscoder
on this pair (`C7`) was fitted on multimodal activations that are 96 % image tokens and says nothing about
the text forward; the text-forward version (`C8`) has never been run.

## Standing order until the resolving measurements land
1. No SUSPECT-instrument claim appears in the MATS application, a spec, a figure, or a summary.
2. Any document that already quotes one carries this alarm at the top or is rewritten.
3. The re-measurement is the first confirmatory spend of MENDELEEV, ahead of any new row.

---

| ID | status | plain sentence | numbers | artifact | validity triple | checked |
|---|---|---|---|---|---|---|
| C1 | VALID — I1 tested and lifted 2026-09-03 | On gemma-2-2b → PaliGemma-2, the MMLU letter answer nearly dies while the content answer is only dented. | MCQ 47.0→28.1 % (lost 0.86); cloze 44.2→36.8 % (lost 0.38); 285 items, blank-image forward | `paligemma1-pi0/research/2026-09-01_helmholtz_session2_result.md:17-19`; `cross-lineage/results/broca_metrics.json` baselines | behavioural readouts; identity pair = same model twice; per-item pairing asserted | 2026-09-02 |
| C2 | VALID — I1 tag lifted 2026-09-03 | On gemma-1-2b → PaliGemma-1, the same split: letter answer mostly dies, content answer dented, reading intact. | MCQ 40.54→27.16 % floor 24.79 (lost 0.85, n=14042; LACUNA S=0.21); cloze 41.6→33.8 % (S 0.546, lost 0.45); RFP reading 0.995→0.634 vs floor 0.27 | `paligemma1-pi0/results/xgen/deletion.json`; `paligemma1-pi0/research/2026-07-28_lacuna_result.md:257-290` | matched-ΔW and random-decoder floors; identity ceiling | 2026-09-02 |
| C3 | VALID — I1 tag lifted 2026-09-03 | The robot-policy hop (PaliGemma-1 → π0) kills letter, content and reading together; π0.5 keeps a trace. | π0: MCQ S 0.088, cloze S 0.000, RFP 0.25 (=floor); π0.5: MCQ S 0.109, cloze S 0.120, RFP 0.31 partial | `lacuna_result.md:257-290`; `2026-06-19_policy_content_readout_result.md:35-63`; `2026-06-20_read_from_passage_control_result.md:11-71` | own tied head (OWN-EMBED) and base head both measured | 2026-09-02 |
| C4 | VALID — I1 tested and lifted 2026-09-03 | Pasting the healthy model's activations into the broken PaliGemma-2 decoder restores all of MMLU from layer 22 on and nothing before layer 15; content is restored above the healthy baseline. | R ≤ 0.06 at L0–14; first-above-null L16; L*=21; R 0.96–1.00 at L22–25; converse graft D≈1.0 from L10; attn-only 0.06 / MLP-only −0.02 at L21; cloze 0.368→0.467 (healthy 0.442); null band 0.13 → T 0.26 | `cross-lineage/research/2026-09-02_broca_result.md`; `cross-lineage/results/broca_metrics.json` | self-patch identity exact; mismatched-item null band; positive control at last layer | 2026-09-02 |
| C5 | VALID — I1 tested and lifted 2026-09-03 | Copying the healthy model's *weights* for the same layers restores nothing, and removes the fine-tune's vision skill. | R(16–22) 0.019 [−0.13, 0.14]; R(16–25) 0.00; every single layer 16–23 ≈ 0; attn-only −0.02 / MLP-only −0.09; ctrl 0–15 = 0.204 = BROCA R(15) exactly; RefCOCO acc@0.5: broken 0.31 [0.245, 0.38] → hybrid 0.00 | `cross-lineage/research/2026-09-02_carrel_result.md`; S3 `results/carrel_transplant/out/metrics.json`, `results/carrel_tail/out/metrics.json` | restore-after-each-config wiring gate exact; sanity none/all reproduce baselines per item | 2026-09-02 |
| C6 | VOID | The HELMHOLTZ-1 crosscoder's "survival 1.0 / preserved" on the text harvest of the PaliGemma-2 pair. | FVU 8.6 on the fine-tune side (worse than predicting the mean) | `helmholtz_session2_result.md:25-33` | fit FAILED → readout void by rule | 2026-09-02 |
| C7 | VALID-scoped-method-suspect (2026-09-04: L1 crosscoders misattribute concepts as unique to the fine-tune — arXiv 2504.02922; not re-fit with BatchTopK) | A well-fit crosscoder on the same pair, on multimodal-prompt activations (96 % image tokens), finds no new features above the achievable null. | FVU 0.02–0.13; emergent 0 above null at L5/L12/L20; 3 widths × 2 seeds; "re-weighting" | `paligemma2/results/w4_crosscoder/delta_crosscoder.json`; `paligemma2/research/2026-05-26_lineage_journal.md:35-40` | fit OK; shuffle null ≈ 0; scope: NOT the MMLU-text forward | 2026-09-02 |
| C8 | UNTESTED | A well-fit crosscoder on MMLU-text activations of the PaliGemma-2 pair reports "preserved" while the letter answer is destroyed. | — | the only text attempt is C6 (void) | needs FVU < 0.3 both sides + plant + identity floor; hypothesised C6 cause: BOS/position-0 outliers in the text harvest | 2026-09-02 |
| C9 | VALID | Linear CKA at layer 12 says the PaliGemma-2 install moved the representation, and CKA can see a planted change. | CKA 0.592; plant control 0.734 < 0.9 fires | `helmholtz_session2_result.md:23-24` | identity 1.0; plant fired | 2026-09-02 |
| C10 | VOID | The shuffled-label-LoRA successor run's "representation preserved" reading. | CKA 0.99979 but plant control 0.99914 FAILED | `2026-09-01_helmholtz_successor_result.md:16-23` | positive control failed → void | 2026-09-02 |
| C11 | NEGATIVE — **clear of I1** (text-only forward) | On gemma-3-4b, our own LoRA / full fine-tune lesions never reached the pre-registered damage bar. | best MCQ margin lost 0.30 (LoRA 80M tok); permuted-label runs destroy content too (cloze lost up to 0.997) | `cross-lineage/research/2026-09-02_helmholtz2_result.md:12-31` | H_dose branch fired as pre-registered | 2026-09-02 |
| C12 | HYPOTHESIS (basis C4/C5 intact) | The mid-stack change is a co-adapted change of representation format ("gauge drift") rather than lost content; repair needs healthy late weights plus a seam adapter. | predicted by C4's converse curve + C5 | `cross-lineage/research/2026-09-02_noether_spec.md` (frozen, unrun) | to be tested by aligned grafts with matched-capacity and wrong-item nulls | 2026-09-02 |
| C13 | VALID — **clear of I1** (text-only forward) | A benign production tune (gemma-3-4b pt → it) barely moves either readout. | MCQ 65.61→62.46 (lost 0.078); cloze lost 0.116; n=570 | `cross-lineage/research/2026-09-01_helmholtz2_journal.md:65-70` | behavioural | 2026-09-02 |
| C14 | VALID — I1 tag lifted 2026-09-03 | On PaliGemma-2, fine-tuning on MMLU brings the letter answer back fast while the content answer does not move (it was never lost much). | sealed n=7453: MCQ 23.3→40.9 % by 16k items = +80.7 % of the lost margin [74.4, 87.1]; cloze 33.4→31.1 % = −49.4 % [−84.6, −22.2] (CI entirely below 0); ceiling MCQ 45.15 / cloze 38.15 | `paligemma2/research/2026-06-15_reprice_journal.md:214-228` (REPRICE) | sealed confirmation half; pre-registered prediction (MCQ ≳ +60 %, cloze ≤ 0) | 2026-09-02 |
| C15 | VALID-scoped (2026-09-04: substrate clause only — the RANK clause is STRUCK: SHARP-1 shows r64→r512 flat 0.623/0.652/0.660/0.646, W17's r64 ran α=512; the 0.016-vs-0.646 pair is a cross-run splice, FAIRSCRATCH's own pg = 0.658) | The recovery needs the pretrained substrate and enough adapter rank; a fair scratch init recovers nothing. | r512 LoRA @16k S = 0.646 (seeds 0.620/0.670/0.646); r8/r64 never leave chance CE; fair-scratch S = 0.016 → ΔS 0.642 [0.596, 0.693]; n_half ≈ 8–10k items | `paligemma2/research/2026-06-10_w17_result.md:55-70`; `…fair_scratch_access_result.md:24-49` | scratch control at matched budget; seed band | 2026-09-02 |
| C16 | VALID-scoped (2026-09-04: n ≤ 8k, chimera shell, single seed. 'Erases re-learnability' is REFUTED in-house by SHARP-2 (2026-06-13): π0 S 0.052/0.090/0.149/0.360 at 1k/4k/16k/64k vs random 0.025/0.025/0.047/0.122, train-CE 1.229→0.913 — slower, not terminal. ENDOW-R never cited it) | On the gemma-1 lineage, PaliGemma-1 re-learns MMLU far faster than scratch, and the robot-policy hop erases that re-learnability; no component of the network carries it. | r512 relearn @ n=8000: PG1 S 0.77 [0.70, 0.86], scratch-relative +0.745 [0.64, 0.86]; π0 0.01 [−0.07, 0.09] (= scratch); π0 − PG1 = −0.765 [−0.89, −0.65]; 8-cell component ladder all ≈ random (H_holistic) | `paligemma1-pi0/research/2026-07-03_endow_program_result.md:53-78` (ENDOW-R) | powered n=8000 after an n=1000 seed-noise false start (reported); random-init anchor | 2026-09-02 |

| C17 | VALID-scoped | PaliGemma-2-10b keeps the vision skill its install bought (the A1 battery at 10B). | VQAv2 78.85 [78.62, 79.08]; per-tower swap S_A 0.9167 / S_B 0.1496 | `paligemma2/results/a1_10b/aggregate.json:17-106` (matrix audit 2026-09-02) | battery ceilings/floors from the A1 program | 2026-09-02 (from the audit; not re-read by the primary — re-verify before quoting in a result) |

| C18 | VALID-scoped — **read the scope note below before quoting** | The knowledge readout (K, closed-book option-text scoring) is not floor-pinned: it falls when the model is damaged. | K-lost 0.9775 discovery / 1.0000 confirmation on row 5c (`gemma-3-4b-pt` vs itself + a permuted-label MMLU LoRA r16 α16 n=16000), threshold ≥ 0.5, n=285 per half; `MC.k_positive_control` returns "K column VALID" on both halves | `cross-lineage/results/mendeleev_verdicts.json` → `5c:K.halves.<half>.K_positive_control`, from `cross-lineage/results/mdl_metrics/5c_K/metrics.json`; account `cross-lineage/research/2026-09-03_mendeleev_wave1_result.md` §7.2 | K shuffle-null at floor (max 0.2982); tokenizer gate VALID and on-format; per-item pairing positional on identical hash lists. **The positive control fired — but on a globally destroyed model (see scope)** | 2026-09-03 |

### Scope note on C18 — the K positive control establishes less than it has been used for

The §6.2 gate asks one thing: does K fall on a pair whose content was destroyed? It did, and by the
frozen rule the K column is VALID program-wide. That licenses the K-dependent cells. It does **not**
license reading a K drop as evidence about *knowledge*.

The reason is what else fell on the same row. The damaged model also lost **reading**: RFP
(read-the-answer-out-of-the-passage) went 1.0000 → 0.2565 against a floor of 0.27, lost 1.000. It lost
**fluency**: wikitext perplexity 10.38 → 9.85e9. It lost the **letter** readout and every format variant
(S, F1, F3, F4, F5 all at floor). In the banked samples it assigns about **−17 to −26 nats per token** to
plain English where the healthy model assigns **−0.01 to −0.93** (RFP gold option −0.0111 → −25.5364; K
−0.9346 → −17.4386; F5 −0.4702 → −18.2171; `results/mdl_samples/…_5c_beh/samples.json`), and it scores
every candidate about equally impossible. That model is **globally destroyed, not selectively stripped of
knowledge**.

So two claims must be kept apart, and the program has been leaning on the stronger one:
- **Established (C18):** K *can fall* — the readout is sensitive, not pinned at floor. This is the check
  the C6 lesson demanded and it passed exactly as specified.
- **NOT established:** K is *content-selective* — that it falls because knowledge was removed rather than
  because the model stopped working. A pair where everything fell cannot separate those.

A control that WOULD establish content-selectivity has to damage content while leaving a working model:
(a) fluent — perplexity ratio after/before ≤ ~2, not 9.5e8; (b) still reading — RFP at or near healthy
(≥ 0.9, floor 0.27); (c) still on-format — tokenizer gate `after_on_format` true, letter histogram off
floor; (d) content gone — K-lost ≥ 0.5 with a paired-item CI excluding 0. It is (b) ∧ (d) — reading intact,
closed-book content lost — that does the separating; (a) ∧ (c) are what make the readouts trustworthy
while it happens. Candidates: a dose ladder on the permuted-label LoRA (the recipe used here is far past
the point where anything survives), or a targeted unlearning edit on a named fact set. Until one exists,
cite C18 as **"K is not floor-pinned"** and never as "K measures knowledge".

## Retired phrasings (do not reuse)
- "The crosscoder said features were preserved while MMLU broke" → C6 is VOID; the well-fit
  statement is C7 (scoped) and the text-forward version is C8 (untested).
- "The K positive control shows K tracks knowledge" / "K fell on a content-destroyed pair, so a K fall
  means content loss" → C18 is scoped to *K is not floor-pinned*. The control pair lost reading, fluency
  and every other readout too. Say "K is sensitive, not pinned"; content-selectivity is untested.
- "The lesion is a late reader band of weights" → C4 localises *activations*; C5 shows the
  weights of that band do not carry the repair. Say "activation-level locality, not weight-level".

## Change log
- 2026-09-02 · created after the FVU-8.6 narrative drift was caught (see BROCA/CARREL journals).
- 2026-09-03 · C18 added (K positive control) with its scope note, after the MENDELEEV wave-1 fold showed
  the control pair was globally destroyed rather than content-damaged. Added in the same pass that fixed
  the two unreachable verdict paths in `scripts/matrix_verdicts.py` (H_format/H_stage read a key the job
  never wrote; `k_positive_control` was never called) — `2026-09-03_mendeleev_wave1_result.md` §5 D-C/D-D.

## I1 tag reasons (per claim) — three tiers, by what has actually been checked

**Confirmed (the producing job calls the shell readout):** `broca_sweep.py` and `carrel_transplant.py` both
call `text_eval.mmlu_blankimg` and `mmlu_cloze` with a processor; C1's own ledger line states "blank-image
forward".

**Cleared by inspection:** `helmholtz2_arm.py` — the gemma-3 claims call `mmlu_accuracy` (text-only) and
`mmlu_cloze(processor=None)`. C11 and C13 are NOT affected by I1. The benign-control result stands.

**Untraced:** the producing job for these has not yet been read. They are tagged VERIFY-forward, not
SUSPECT: unquotable until traced, but not asserted to be defective. Method to resolve, per claim: find the
job behind the artifact named in its row and grep it for `mmlu_blankimg` / `mmlu_cloze(processor=` /
`score_prompts_blankimg` versus `mmlu_accuracy` / `score_prompts`. Note that
`recovery_eval.score_prompts*` takes the answer surface as an argument, so the recovery claims need the
surface checked too, not just the forward.

**Wider than the ledger:** `mmlu_blankimg` is called by roughly a dozen PaliGemma-2-era jobs beyond these
claims (w14, w11, latmech, flens, invariant_core, rmask, latablate, relaw, trainscaffold, comwrite,
stencil). Any number from those carries the same caveat even though it is not a ledger claim.



| claim | why it carries the tag |
|---|---|
| C1 | VALID — I1 tested and lifted 2026-09-03 |
| C2 | VALID — I1 tag lifted 2026-09-03 |
| C3 | VALID — I1 tag lifted 2026-09-03 |
| C4 | VALID — I1 tested and lifted 2026-09-03 |
| C5 | VALID — I1 tested and lifted 2026-09-03 |
| C14 | VALID — I1 tag lifted 2026-09-03 |
| C15 | VALID-scoped (2026-09-04: substrate clause only — the RANK clause is STRUCK: SHARP-1 shows r64→r512 flat 0.623/0.652/0.660/0.646, W17's r64 ran α=512; the 0.016-vs-0.646 pair is a cross-run splice, FAIRSCRATCH's own pg = 0.658) |
| C16 | VALID-scoped (2026-09-04: n ≤ 8k, chimera shell, single seed. 'Erases re-learnability' is REFUTED in-house by SHARP-2 (2026-06-13): π0 S 0.052/0.090/0.149/0.360 at 1k/4k/16k/64k vs random 0.025/0.025/0.047/0.122, train-CE 1.229→0.913 — slower, not terminal. ENDOW-R never cited it) |
| C11 | gemma-3 lesion readouts — verify whether they used a VLM shell forward |
| C13 | gemma-3-4b pt→it — gemma-3 is a VLM class; verify whether the readout used a shell |
| C12 | HYPOTHESIS (basis C4/C5 intact) |

Unaffected by I1 and still quotable with their own tags: C6 (VOID for I2), C7 (VALID-scoped), C8 (UNTESTED), C9 (CKA, not a letter readout), C10 (VOID), C17 (vision battery).
