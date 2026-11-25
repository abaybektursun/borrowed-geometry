# forgetting-locus — result: VL fine-tuning's general-competence forgetting is in the complement of the q/k invariant core

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Confirmatory.** Fills the frozen prereg `2026-06-18_forgetting_locus_prereg.md`. Unblinded 2026-06-19.
Source: `results/forget_locus/forgetting_locus.json` (run `forget_locus_eager`) — base
`google/paligemma-3b-pt-224 @ 35e4f464`, 24 fine-tunes, 18 layers, k ∈ {32, 128}, eager forward
(base blank-image ppl 22.426 = the FUNC anchor; correctness gate clean). Every number is recomputed
from that JSON. Adversarially audited (verdict **SOUND-WITH-CAVEATS**, below).

## Verdict — COMPLEMENT-LOCUS (core-locus not demonstrated)
Post-hoc weight surgery `W_surg = W_ft − ΔW·QQᵀ` on q/k (remove a fine-tune's reading of subspace Q,
keep the base's) finds **no evidence** that the load-bearing invariant core `U_unt` (from
`invariant_core-FUNC`) is where VL fine-tuning's general-LM-competence forgetting lives. The forgetting
is large, and it is overwhelmingly in the **complement** of the attention q/k weights.

**Decision informed:** an invariant-core-protected (q/k-U_unt) anti-forgetting method is **not
motivated** — the forgetting lever, if any, is in the complement (v/o/mlp/embeddings), not the
load-bearing attention core.

## Robust findings (independent of the underpowered formal test)
1. **VL fine-tuning catastrophically forgets general LM competence.** Blank-image wikitext ppl rises
   over base (22.4) for 12/24 fine-tunes; the magnitudes are large and stable across window counts:
   refcoco-seg **+42365**, scicap **+1429**, screen2words **+191**, vqav2 **+33**, infovqa +8.3,
   docvqa +7.7, textcaps +3.3, gqa +3.2, and 4 more at +1.3..+3.2. Output-format / task specialization
   destroys general text modeling. (Figure F1.)
2. **The forgetting is largely NOT recoverable from the attention q/k weights.** Removing *all* q/k ΔW
   (q/k → base) recovers only a minority for the biggest forgetters and most tasks — q/k share
   = `rec_full_qk / Δppl(ft−base)`: refcoco-seg **7.9%**, vqav2 2.0%, infovqa 2.3%, most < 12%. So the
   bulk lives in the complement (v/o/mlp/embeddings). The share is **task-dependent (2–59%)** — scicap
   23%, widgetcap 19%, screen2words 59% — so this is a magnitude-weighted / most-tasks statement, not a
   blanket one. All 12 surgered `rec_full_qk` are positive (no coherence/Frankenstein confound under eager).
3. **The invariant core is not the efficient forgetting locus.** Across the 4 fine-tunes with q/k-
   recoverable forgetting ≥ 1 ppl, U_unt does not capture a disproportionate share of it: median frac
   captured U_unt 0.023 vs random 0.075 vs bottom-σ 0.059 at k=128. The pre-registered core-locus rule
   (paired lower-CI > 0 AND U_unt frac ≥ 1.5× both nulls) is not met → COMPLEMENT. (Figure F2.)

## What is NOT claimed (post-critic)
- The efficiency-contrast bootstrap is **uninformative** (vs-random CI [−72948, +2495], n=4, dominated
  by the refcoco-seg outlier). It *fails to support core-locus*; it is not positive evidence *for*
  complement. The COMPLEMENT decision is sound because a wide CI maps to not-CORE by the frozen rule
  (no demonstrated core effect), not because the core is shown to be worse than nulls.
- "U_unt recovers **less** than both nulls" is **not asserted** — it holds for 3/4 valid ft at k=128
  (scicap breaks it) and the median sign-flips at k=32. The safe statement is "U_unt is not
  disproportionately efficient," not "U_unt is worse."
- The refcoco-seg "removing U_unt worsens ppl" effect (−570) is **shared by bottom-σ** (−467) → a
  generic low-σ-direction effect on one outlier, not a U_unt-specific signal.

## Controls
- **Recovery positive control (full q/k ΔW removal):** defines the maximum q/k-recoverable forgetting
  per ft (rec_full_qk); all positive, so the readout detects recovery where it exists.
- **Null #1 matched-random** (band over 3 draws) and **Null #2 bottom-σ**: U_unt does not beat either on
  fraction-captured. The forgetting-set gate (rec_full_qk ≥ 1.0) yields 4 valid ft.

## Limitations / honest scope
- **Low formal power:** n_valid = 4, outlier-dominated; the core-vs-complement bootstrap cannot make a
  tight statistical claim. The robust content is descriptive (findings 1–2) + the non-demonstration of
  core-locus.
- **Post-hoc surgery, not retraining.** This is the cheap gate; the cleaner training-time test (fine-tune
  WITH U_unt protected) is not run — and per the pre-registered gate logic, this post-hoc null gates
  AGAINST investing in it.
- **Scope = general LM perplexity**, q/k only. The forgetting of the *fine-tune's own* capability is not
  measured; v/o/mlp/embedding subspaces are not tested (only attention q/k, where U_unt is defined).
- **sdpa retraction:** an earlier sdpa "speedup" gave wrong forwards (base ppl 36.8 vs eager 22.4),
  caught by the base_ppl anchor at preflight; a probe result computed under it was retracted. This result
  is the eager (correct) re-run. A hard base_ppl preflight gate now guards against forward-breaking changes.

## Relation to the program
Consistent with `invariant_core-FUNC` (U_unt is load-bearing) and `invariant_core` (fine-tunes barely
write to U_unt): the invariant core is **preserved and load-bearing, yet not where forgetting lives**.
The two together say the load-bearing attention core is routed *around* by fine-tuning and is not the
site of its catastrophic general-competence loss — that loss is in the complement.

## Provenance
- Result JSON: `results/forget_locus/forgetting_locus.json` (input hash `9fcb38b17146`).
- Instrument: `infra/aws_pg/jobs/forgetting_locus.py`; figures: `infra/pg/forgetting_locus_figures.py`;
  weight-free gate: `infra/aws_pg/tests/test_forgetting_locus.py` (4 tests).
- Compute: one self-terminating AWS `pg` job, g6e.8xlarge (L40S), ~92 min, `results/forget_locus_eager`.
- Parents: `invariant_core-FUNC` (`2026-06-18_invariant_core_func_result.md`), `invariant_core`, `-TRIV`.
