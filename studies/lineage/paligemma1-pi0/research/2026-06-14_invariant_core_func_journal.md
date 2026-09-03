# Invariant-core FUNCTIONAL test — is the untouched q/k residual band LIVE or INERT? (DISCOVERY)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> Follow-up to the weight-space invariant-core probe (`science/invariant-core` + `-triv`). That
> work CONFIRMED a per-layer, q/k-shared, mildly-low-σ residual INPUT subspace that all 24 same-init
> PaliGemma-1 fine-tunes leave essentially untouched (bottom-k eigvecs of the consensus Gram
> G=Σ_i ΔWᵢᵀΔWᵢ/‖ΔWᵢ‖²_F, far below a matched-random rotation null; σ̄_unt/σ̄_global 0.65→0.91, NOT
> dead-weight). This branch (`science/invariant-core-func`) asks the FUNCTIONAL question that the
> weight-space result cannot answer on its own.
> Exploratory, discovery-grade (no pre-reg). FAIL LOUD.

## THE decisive question
Is the untouched residual band FUNCTIONALLY LIVE or INERT?
- **INERT** (gradient-starvation in data space): the band carries little ACTIVATION on real data →
  no gradient flows there → untouched BY CONSTRUCTION → behaviorally meaningless. A diagnostic null.
- **LIVE**: the band carries real activation AND removing it costs capability MORE than removing
  matched-size random / matched-bottom-σ subspaces → a genuinely preserved functional invariant.

## The band (U_unt) — reused construction
Per layer L, k∈{8,32,128}: `U_unt(L,k)` = the k SMALLEST eigvecs of the **q_proj** consensus Gram
`G_q(L) = Σ_i ΔWᵢᵀΔWᵢ/‖ΔWᵢ‖²_F` over the 24 `google/paligemma-3b-ft-*-224` fine-tunes of
`google/paligemma-3b-pt-224`. q_proj is the PRIMARY confirmed object (18/18 layers BEYOND_NULL) and
is q/k-shared (q-vs-k same-layer overlap 114× random @k8), so the q-defined band IS the shared band.
2048-dim residual-input space. Load+ΔW path imported VERBATIM from `infra/aws_pg/jobs/invariant_core.py`.

## Capability readout — dynamic-range note (VERIFIED from artifacts, not assumed)
The base `google/paligemma-3b-pt-224` is a captioner/VQA checkpoint; its **text-only / blank-image
MMLU is at CHANCE** — native blank-image MMLU = **25.49** (`studies/.../xgen/controls.json`,
freeze `d8caace`; chance=25). So **MMLU accuracy alone is a degenerate instrument on the native
base** — all ablation arms would read ~25% and the contrast would be pure noise. (The ~27–41% "PG1"
numbers elsewhere are the swap-back SHELL = gemma-2-2b embeddings + PG1 decoder, NOT native pt-224.)
The graded readout with real dynamic range on the native base is **blank-image wikitext-2
perplexity** — a continuous LM-capability score, well-defined at any accuracy level. We report BOTH:
blank-image MMLU (shown to sit at chance, a sanity floor) AND blank-image perplexity (the decisive
graded contrast). Forward is the model's IN-DISTRIBUTION path (uniform-gray 224 image present), per
`text_eval.mmlu_blankimg`.

## Pipeline (one self-terminating GPU job; the cheap gate runs first and CAN end the verdict)
`infra/aws_pg/jobs/invariant_core_func.py`.
1. **PRE** — load full pt-224; projector idempotency assert; reproduce native blank-image
   MMLU ≈ 25.49 (±3.0) → the capability harness is wired before any contrast.
2. **ACT (cheap, decisive-if-INERT)** — forward pt-224 (blank-image) over a few hundred MMLU
   prompts; `forward_pre_hook` on each layer's q_proj captures the shared post-input_layernorm
   residual (the band's space); accumulate its Gram; compute fraction of activation ENERGY inside
   `U_unt(L,k)` vs a matched-random k-subspace. **If U_unt holds ≤ ACT_LIVE_RATIO=2× the random
   energy at every k ⇒ gradient-starved ⇒ INERT, STOP.**
3. **ABL (only if LIVE-candidate)** — `forward_pre_hook` on q_proj AND k_proj of every layer
   projects the shared input onto the COMPLEMENT of the ablated subspace (x' = x − QQᵀx, removing
   the band from what attention reads). Capability under (a) U_unt, (b) matched-random k, (c)
   base-bottom-σ k, (d) none. Sweep k. **VERDICT = THE CONTRAST**: U_unt-ablation ppl-rise ≈
   random/bottom-σ ⇒ INERT; ≫ both (≥1.5× margin at the largest k) ⇒ LIVE / load-bearing.

## Validation before GPU spend
- `py_compile` green; pure-numpy logic checked offline (synthetic planted-band): U_unt recovers the
  planted band (overlap 1.0); LIVE-activations → energy ratio 6.3 (proceeds), INERT-activations →
  ratio 0.00 (stops); projector idempotent (resid 1e-15) and removes the band (inside 1e-15);
  bottom-σ orthonormal.
- Forward-hook contract copied from the repo's verified precedent (`infra/pg/head_patching.py`:
  `pre_hook(module, args)` → return `(new,)+args[1:]`); no `with_kwargs`.
- Perplexity self-aligns fail-loud (processor text-tail == direct text tokenization) — no fragile
  decode/re-encode assumption.

## Runs
- Smoke (3-ft cloud for valid-shaped U_unt, tiny eval; validates GPU-forward + hook + capability
  WIRING on real pt-224): `results/invcore_func_smoke`. [result pending]
- Full (24-ft cloud, all 18 layers, k=8/32/128): `results/invcore_func`. [pending smoke PASS]

## CPU vs the protected run
The weight-space `invcore_full2` run (instance `i-0fe1767…`, r7i CPU) is LEFT UNTOUCHED — different
quota bucket (CPU r-family vs my GPU G/P), no contention.

## 2026-06-18 — frozen → run → unblinded: LIVE
- **Froze** the prereg (`2026-06-18_invariant_core_func_prereg.md`) at `99df74d` after landing the
  three §13 amendments (top-σ positive control + per-k validity gate; random null as a band over
  `N_RAND_DRAWS=3`; paired-contrast bootstrap CI superseding point-estimate ratios + BH-FDR across k).
  Weight-free dry-run gate: 15 tests green (`infra/aws_pg/tests/test_invariant_core_func.py`).
- **Smoke caught a real instrument bug.** The first GPU smoke aborted in the reused `_ppl_blankimg`:
  it asserted the wikitext tokens were the exact tail of the processor output, but PaliGemma's
  processor appends a trailing `\n`, so the off-by-one tripped self-alignment. Fixed by anchoring on
  the exact text-token block (`_locate_text_block`, rightmost exact match, fail-loud) — a pre-data
  wiring fix, estimand unchanged. Re-smoke passed end-to-end (preflight, ACT, ABL, top-σ, band,
  paired CI all fired). The fail-fast preflight did its job.
- **Full run** (`results/invcore_func`, g6e.8xlarge L40S, ~50 min, 24 ft × 18 layers × k=8/32/128):
  preflight native MMLU 22.81 (|Δ| 2.68 < tol 3.0); ACT gate **PROCEED** (U_unt/random energy ratios
  43.97 / 14.65 / 4.44 — far from gradient-starved); ablation contrast **LIVE** at the largest valid
  k=128 — Δppl(U_unt) +49.14 vs rand-mean +2.06 (23.8×) and bottom-σ +1.11 (44.4×), paired-CI lower
  bounds +43.9/+44.9, BH p=0; all k pass the top-σ validity gate (+1.5k–3.7k ppl, finite).
- **Prediction (logged before unblind):** the program's house failure mode said this elegant geometry
  could be behaviorally empty (INERT). It is not — it is LIVE with large margins.
- **Adversarial critic:** SOUND-WITH-CAVEATS, no fatal flaw. Circularity refuted by the L0 falsifier
  (same selection rule, ~0 activation) + the bottom-σ dissociation.
- **Open / not closed here:** q/k-only sensitivity arm not run (q+k ablation licensed by the parent's
  verified q_proj 18/18 ∧ k_proj 18/18 untouched bands, but the q-vs-k split is unresolved); scope is
  general perplexity, not the deleted MMLU capability; the read-substrate-for-elicitation reading is
  hypothesis-only. Result: `2026-06-18_invariant_core_func_result.md`.
