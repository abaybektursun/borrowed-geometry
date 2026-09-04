# The lineage matrix — the research program as of 2026-09-02
> ## ✅ 2026-09-03 — instrument alarm raised and resolved the same day; no number in this document changed.
> A control found that the blank-image MMLU letter readout scores an off-format token surface (the image
> processor appends a newline, so the model answers with the no-space letter). Re-measured on both surfaces,
> same items, same forward: the accuracies are identical (healthy 0.421 vs 0.421; fine-tuned 0.333 vs 0.316;
> confirmation half 0.193 vs 0.193) because the four-way ranking is surface-invariant, and the pipeline
> reproduces the banked per-item vectors exactly. The claims stand.
> One real caveat survives and belongs in any write-up: the blank-image shell itself costs the healthy model
> 0.158 accuracy (0.579 text-only → 0.421 in the shell, on both surfaces), so the shell baseline is not the
> model's unconstrained ability and install claims should carry the text-only number beside them.
> A separate, older defect is unaffected and still stands: the crosscoder behind "the features are preserved"
> had FVU 8.6 and is VOID (C6). Detail: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.



Supersedes `SCALE_UP_PLAN.md`. Claims are cited by ID from `studies/lineage/CLAIMS_LEDGER.md`.

## 0. The question (the applicant's words) and the one-sentence goal
*As a model gets fine-tuned into a production model, does it preserve the skill and the knowledge
behind MMLU? Does that change with scale, since capacity and capability change the dynamics? And
at every scale, how much fine-tuning on MMLU does it take to get the skill and the knowledge back?
Mechanistic implications: where and how the fine-tune changed the network. Safety implications:
if we want a model to forget dangerous things, is the knowledge gone or only unreadable, and how
cheaply does it come back?*

Goal: on every public base → production-fine-tune hop we can run, measure what the fine-tune did
to MMLU along two readouts (letter answer = skill, content answer = knowledge), locate the damage
causally by grafting where the capability died, and measure the **dose to recover** each readout
by fine-tuning on MMLU — across three scales. The matrix is the claim; one pair is an anecdote.

## 1. Rows (hops) and columns (readouts)

| row | hop | kind | scale | status |
|---|---|---|---|---|
| 1a | gemma-1-2b → PaliGemma-1-3b | vision install | 2–3B | behaviour done (C2); recovery done (C16: relearns fast, holistic); graft column MISSING |
| 1b | PaliGemma-1 → π0 / π0.5 | robot-policy install | 3B | behaviour done (C3); recovery done (C16: re-learnability erased); graft column MISSING |
| 2 | gemma-2-2b → PaliGemma-2-3b | vision install | 2–3B | behaviour (C1), activation graft (C4), weight transplant (C5), recovery (C14, C15) done; CKA (C9); crosscoder C7 scoped / C8 untested |
| 2-10B | gemma-2-9b → PaliGemma-2-10b | same install, larger scale | 9–10B | own-skill only (A1); MMLU cells MISSING (cheap: ~1 GPU-h) |
| 3 | Qwen3-4B-Instruct-2507 → Molmo2-4B → Molmo2-ER → MolmoAct2 (+ Qwen3-4B-Base → Instruct as benign control) | vision install → robot policy, 2025 base, Apache end to end | 4B | NOT STARTED |
| 4 | DeepSeek V4-Flash-0731 → V4-Flash-Vision-Exp | vision install on a frontier-scale open model (284B / 13B active, MIT) | 284B MoE | NOT STARTED |
| ctrl | pt → it in each generation (gemma-3-4b done, C13; gemma-2-2b, Gemma 4 31B pending) | benign | — | partial |

Columns, each as before / after / fraction of above-floor margin lost, with bootstrap CI:
1. MMLU 5-shot letter accuracy (the "answer-production" readout).
2. MMLU cloze (answer text scored with choices hidden — the content readout).
3. Read-from-passage (RFP): the answer is in the prompt — separates reading from recall.
4. The fine-tune's own skill (VQA / RefCOCO / LIBERO) — what the hop bought.
5. Causal graft column, once validated per pair: prefix graft R(L), converse graft D(L), weight
   transplant of the located band, skill retention of the hybrid.
6. **Recovery column — dose to get it back.** Fine-tune the damaged model on MMLU train items
   (frozen recipe: LoRA r512, the REPRICE/W17 recipe; n ∈ {1k, 4k, 16k}); report the recovered
   fraction of the lost margin for the letter readout and the content readout separately, with a
   fair-scratch control at matched budget and the n_half of each curve. The row-2 answer today:
   letter comes back (+0.81 at 16k), content never moved (C14, C15); on row 1 the robot hop erased
   re-learnability itself (C16). Safety reading: if "forgetting" only broke the reader, the dose to
   recover is small and behavioural unlearning evals are measuring the reader.
7. **Scale axis.** Rows already span 2B → 4B → 284B (active 13B). Within-row scale where it
   exists: PaliGemma-2 3B vs 10B; the recovery curve is where scale is expected to bite hardest.
8. (last priority) Instrument column: CKA, transferred shipped SAE, well-fit crosscoder — each
   with its validity triple, VOID otherwise.

## 2. Confound register (must be stated in every document that quotes a cell)
1. **DeepSeek V4 precision.** The Base ships FP8 experts, every post-train FP4 experts. `Base →
   Flash` is therefore quantization-confounded and is NOT a hop in this matrix. `Flash-0731 →
   Flash-Vision-Exp` is used because both are post-trains; same-precision must be re-verified at
   both `config.json`s before any spend. Models are run at their released precision; we add no
   quantization of our own.
2. **Molmo2's parent is an instruct model** (Qwen3-4B-Instruct-2507), not a pretrained base, unlike
   PaliGemma. The hop is instruct → VLM. The Qwen3-4B-Base → Instruct hop is added as the benign
   control so the two kinds of change are not conflated.
3. **Forward-condition parity holds within a row only.** VLM rows are scored with a blank image
   present (in-distribution for the VLM); text-only rows without. Across rows only normalised
   drop fractions are compared, never raw accuracies. No numeric comparison crosses a model
   generation.
4. **Resolution.** 285 items give SE(acc) ≈ 0.03, i.e. SE ≈ 0.16 on a restoration fraction.
   Frozen rules use margins (0.6 / 0.3) and multi-layer requirements; row 4 uses ≥ 570 items.
5. **π0 has no language head.** Its readouts use either its own tied head or PaliGemma-1's
   reattached head; each cell states which, and "readable by the old head" is the definition.
6. **The letter readout is a format, not a knowledge oracle.** The split letter-vs-content is the
   object of study; cloze is a second format; RFP separates reading from recall; free generation
   would be a fourth readout (its production readout failed construct validation on the base —
   `reexpress`, so it is not used).
7. **Cached-donor grafting.** For row 4 the donor's residuals are cached to disk and the recipient
   is run alone. Equivalence to co-resident grafting is proven per pair by the self-patch identity
   gate (same dtype, same attention implementation) before any cut is scored.
8. **MoE.** Residual-stream grafts are well-defined (the residual is dense); any per-module
   transplant must move routers with experts; expert-level weight deltas are precision-confounded
   (see 1) and are not compared.
9. **Instrument validity.** A dictionary or CKA readout is quotable only with its validity triple
   (fit on both sides, positive control fired, identity-pair floor). C6 is the cautionary case.
10. **Text-harvest outliers.** BOS / position-0 activations have outlier norms; text harvests for
    any dictionary must exclude or handle them and report fit per position class (hypothesised
    cause of C6).
11. **Weight-transplant anatomy.** A "layer" = attention + MLP + that layer's norms; tied
    embeddings; the final norm is its own config. Sanity configs `none`/`all` must reproduce the
    baselines per item, and the restore-after-each-config gate must be exact.
12. **Provenance of the row-4 pick.** Chosen from an external ledger read on 2026-09-02
    (`outputs/frontier_lineage_ledger_2026-09-02.html`); tower identity, tokenizer and precision are
    re-verified at the HF configs by us before launch (§0 gate).

## 3. Gates every spec in this program passes before money is spent
- **§0 already-done audit**: the cells the spec touches and every prior measurement on them, with
  paths (`scratchpad/matrix_audit.md` is the 2026-09-02 baseline).
- **Validity triple** computed before unblinding; miss → VOID stamped in `metrics.json`.
- **Claims ledger** citation for every number in prose; retired phrasings are not reused.
- **Cold-reader five questions** answered from the spec alone by a different model: what is the
  instrument and what number proves it works here; what would a broken instrument output; has this
  cell been measured before, where; is the headline about the world or about our tool; restate the
  claim in one sentence a non-expert could check.
- Frozen thresholds on control data; predictions journaled before unblinding; unblind once.

## 4. Order and cost (GPU-hours → $ at list; L40S ≈ $2.5/h, H100 ≈ $3.5/h, 4×H100 ≈ $15/h)
1. Rows 1–2 gap cells (~$5): CKA on the gemma-1 hops; RFP on the gemma-2 lineage; gemma-2-2b
   pt → it control; **prefix/suffix graft on gemma-1 → PaliGemma-1** (does the late band replicate
   one generation earlier?).
2. Row 3 (~$15): seed five 4B checkpoints; behaviour columns on all five; grafts on the two install
   hops; band transplant; skill retention (LIBERO / VQA); recovery curves (r512, 1k/4k/16k, scratch
   control) on the two install hops (~$5 of the $15).
2b. Row 2 at 10B (~$3): MMLU letter/cloze on gemma-2-9b vs PaliGemma-2-10b (weights need seeding).
3. NOETHER Wave 1 (~$7): aligned grafts on the row-2 pair — tests C12.
4. Row 4 behaviour (~$50–70; needs a top-up): two ~280 GB downloads dominate wall-clock; MCQ,
   cloze, RFP on Flash-0731 and Flash-Vision-Exp at ≥ 570 items.
5. Row 4 grafts (~$40): cached-donor prefix/suffix curves; band transplant if a band appears.
5b. Row 4 recovery (~$30–60): LoRA on MMLU at 1k/4k/16k on a 284B MoE (13B active) — the
   scale cell the question is really about; hosted LoRA (Fireworks/Together list V4-Flash) may be
   cheaper than self-hosting; confound: the adapter recipe must be the same shape as rows 1–3.
6. Instrument column last (~$3–15): well-fit crosscoder on MMLU-text activations (C8), shipped SAE
   transfer, CKA — reported raw and, if C12 holds, aligned.

## 5. What the filled matrix can claim
If rows 3 and 4 show the row-1/row-2 shape (letter margin mostly lost, content dented, reading
intact) and the graft column shows activation-level locality without weight-level locality, the
claim is: *production vision installs break answer production, not knowledge, by re-coding the
mid-stack and co-adapting late layers* — across four bases from 2024 to 2026 and two scales. If
row 3 or 4 breaks the pattern, that is the finding, reported with the same weight.

## Master spec (2026-09-02)
The full pre-registration is `studies/lineage/cross-lineage/research/2026-09-02_mendeleev_spec.md` (branch science/mendeleev). This file is the short version.
