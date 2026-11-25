# forgetting-locus — is the load-bearing invariant core where fine-tuning forgets?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Pre-registration (confirmatory).** Direct child of `invariant_core-FUNC` (the untouched q/k input
subspace `U_unt` is LIVE / load-bearing, `2026-06-18_invariant_core_func_result.md`). Status:
**FROZEN** — the weight-free dry-run (§9, 4 tests in `infra/aws_pg/tests/test_forgetting_locus.py`)
is green. Substrate reused from the FUNC freeze `197daf9`.

## 0. Status + provenance
- Worktree `../ntm-frozen-gemma-forget`, branch `science/invcore-forget`, off the FUNC freeze `197daf9`.
- Instrument: `infra/aws_pg/jobs/forgetting_locus.py` (NEW) reusing the FUNC substrate VERBATIM
  (`invariant_core_func.{_consensus_gram_qproj,_bottom_eigvecs,_base_bottom_sigma,_base_top_sigma,`
  `_random_subspace,_ppl_blankimg,_locate_text_block}` and `invariant_core.{_load_decoder,`
  `_decoder_matrices,_delete_cache,PG1_REPO,N_LAYERS}`). Launcher: AWS `pg`.
- **Provenance rule:** every number recomputed from `forgetting_locus.json`; nothing from prose. Base
  blank-image ppl recomputed in-run (the FUNC value 22.43 is a cross-check anchor, not a baked input).
- Firewall: PaliGemma-1 / Gemma-1 (18-layer). No numeric transport to/from Gemma-2.

## 1. Question + hypotheses
FUNC established U_unt is load-bearing (ablating it costs +49 ppl). `invariant_core` established
fine-tunes write *little* to U_unt. So when fine-tuning forgets a base capability, the forgetting is
either **(core-locus)** carried by ΔW's small component that reads U_unt, or **(complement-locus)**
carried entirely by the rewrite in U_unt's complement. FUNC cannot tell these apart.

*Decision informed:* if **core-locus**, removing ΔW's U_unt-reading recovers base capability
disproportionately → motivates an invariant-core-protected fine-tuning method (the practical
anti-forgetting win the program lacks — GATE-3 is failing only on the *install* axis; this is the
untested *preservation* axis). If **complement-locus**, the invariant core is load-bearing but **not**
the forgetting locus → protecting it will not help; report and stop (do not build the method).

| ID | hypothesis | killed by |
|---|---|---|
| **H_core-locus** | ΔW's U_unt-reading carries the forgetting: post-hoc removal of `ΔW·P_unt` recovers base LM competence disproportionately (more recovery per unit ‖ΔW‖ removed than matched-random / bottom-σ) | U_unt recovery efficiency ≤ both nulls (paired CI of the difference ≤ 0) |
| **H_complement-locus** (boring/null) | forgetting lives in U_unt's complement; the small U_unt writes are irrelevant | U_unt recovery efficiency > both nulls (paired CI > 0) |
| **H_no-signal** (the trap) | no fine-tune forgets general LM ppl, or removing *any* slice of ΔW recovers nothing → the recovery readout has no dynamic range → both verdicts uninterpretable | the **forgetting pre-check** (≥1 ft has ppl_ft − ppl_base > FORGET_MIN) **and** the **full-ΔW-removal positive control** (W0 recovers the full ppl_ft − ppl_base) |

## 2. Estimand (ICH E9 + instrument)
- **Population:** the 24 `google/paligemma-3b-ft-*-224` fine-tunes of `pt-224`, in the native
  blank-image multimodal forward, scored on wikitext-2-raw test windows (general LM competence).
- **Contrast (treatment):** post-hoc weight surgery on q_proj **and** k_proj of every decoder layer:
  `W_surg = W_ft − ΔW·QQᵀ` (= `W0 + ΔW(I − QQᵀ)`, removing the fine-tune's reading of span(Q) while
  keeping the base's), for `Q ∈ {U_unt, matched-random, base-bottom-σ, top-σ}` at k ∈ {32, 128}, plus
  `Q = full` (remove all ΔW → W0, the recovery positive control).
- **Variable:** blank-image wikitext per-token CE → **perplexity**. **Recovery** = ppl(W_ft) −
  ppl(W_surg) (positive = base competence restored). **Removal fraction** = ‖ΔW·QQᵀ‖²_F / ‖ΔW‖²_F (the
  fraction of the fine-tune's q/k write removed). **Recovery efficiency** = recovery / removal-fraction,
  *and* the raw (removal, recovery) pair (no division when the denominator is tiny — see §7).
- **Intercurrent events:** a fine-tune with no forgetting (ppl_ft ≤ ppl_base + FORGET_MIN) carries no
  recoverable signal → excluded from the recovery headline, reported separately. Preflight failure
  (native MMLU off chance, projector non-idempotent) → abort.
- **Summary measure:** across the *forgetting* fine-tunes, the paired contrast
  [efficiency(U_unt) − efficiency(random)] and [efficiency(U_unt) − efficiency(bottom-σ)] at the
  headline k, each with a 95% bootstrap CI over fine-tunes; and the fraction-of-recoverable-forgetting
  captured, (ppl_ft − ppl_surg) / (ppl_ft − ppl_base), per arm.
- **Instrument identity:** `_ppl_blankimg` (self-aligned via `_locate_text_block`); per-fine-tune
  pairing key = the fine-tune repo id (every arm of a given ft scored on the same wikitext windows →
  paired). U_unt rebuilt from the 24-ft consensus Gram exactly as FUNC.

**Scope (load-bearing limit):** the forgetting readout is **general LM perplexity**, not a specific
deleted fact. "core-locus" means the invariant core carries the *general-competence* forgetting. The
practical claim (a method) is deferred to a confirmatory retraining arm gated on this result (§3).

## 3. Design — the Minimum Decisive Experiment
**The MDE is the post-hoc surgery on cached weights — no retraining.** For each forgetting fine-tune,
removing ΔW's U_unt-reading vs matched-random / bottom-σ readings and reading the ppl recovery answers
"is the invariant core the forgetting locus?" decisively and nearly free (cached weights + the FUNC
instrument). The retraining arm (fine-tune with U_unt protected vs unconstrained, measure forgetting at
matched new-task performance — the actual method) is **specced only if the gate shows core-locus**;
it is corroboration, not the MDE.

## 4. Data
- 24 `google/paligemma-3b-ft-*-224` (SHAs pinned in the JSON); base `pt-224 @ sha`. U_unt = bottom-k
  eigvecs of the q_proj consensus Gram over the 24 (verbatim FUNC).
- Capability: `Salesforce/wikitext` wikitext-2-raw test, n_ppl_seq ≥ 120 windows × 512 tok. Native
  blank-image MMLU (preflight chance anchor) + content hashes logged.
- Forward parity: identical blank-image gray=128 multimodal forward across every arm, ft, and base.

## 5. Controls (each gates a specific claim)
- **Recovery positive control (full ΔW removal → W0):** must recover the entire ppl_ft − ppl_base →
  proves the recovery readout has dynamic range for that fine-tune. A fine-tune whose positive control
  recovers < FORGET_MIN is excluded (no recoverable forgetting).
- **Null #1 matched-random:** remove ΔW·P_rand (k random orthonormal input dirs), band over ≥3 draws.
  Controls "removing any k-dim slice of ΔW's q/k reading."
- **Null #2 base-bottom-σ:** remove ΔW·P_bots — controls "removing a *low-σ* slice" specifically
  (U_unt is itself mildly-low-σ, so bottom-σ is the sharp null).
- **Specificity (the verdict):** U_unt recovers MORE base capability per unit ‖ΔW‖ removed than BOTH
  nulls. Reported as the (removal-fraction, recovery) pair and the efficiency contrast.
- **Top-σ reference:** removing ΔW's top-σ reading (largest base-σ dirs) — expected to hurt the new
  task most / recover little base competence; bounds the other end.

## 6. Metrics + frozen decision rules
Frozen on the FUNC substrate + dry-run **before** the surgery contrast:
- `FORGET_MIN = 1.0` ppl. A fine-tune "forgets" iff ppl_ft − ppl_base ≥ FORGET_MIN (else excluded from
  the recovery headline).
- **Pre-check gate:** ≥1 fine-tune forgets (else H_no-signal — report "VL fine-tunes do not forget
  general LM ppl", pivot to the deliberate-deletion retraining setup; no core/complement verdict).
- **Positive-control validity (per ft):** full-ΔW removal recovers ≥ FORGET_MIN; else that ft is VOID.
- **H_core-locus** iff, at the headline k=128, across the forgetting fine-tunes: the paired-bootstrap
  **lower** CI of [efficiency(U_unt) − efficiency(random)] > 0 **and** of [efficiency(U_unt) −
  efficiency(bottom-σ)] > 0, **and** median fraction-of-recoverable-forgetting captured by U_unt ≥ 1.5×
  that of both nulls.
- **H_complement-locus** otherwise (with valid positive controls and a real forgetting signal).

## 7. Statistical analysis plan
- **Bootstrap over fine-tunes** (the unit): resample the forgetting fine-tunes with replacement, recompute
  the median efficiency contrast → CI. n_boot = 1000, seed 1337 logged. (Per-ft ppl is a point estimate
  from 120 windows; the across-ft bootstrap is the inferential layer.)
- **Efficiency robustness:** report the raw (removal-fraction, recovery) per arm AND the ratio; when a
  removal-fraction < 1e-3, report recovery directly (flag the ratio as unstable) — the verdict must hold
  on the raw (removal, recovery) comparison, not only the ratio.
- **Random null as a band** over ≥3 draws; verdict must be draw-stable.
- **Multiplicity:** BH-FDR across {k}. Headline = k=128.

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| VL fine-tunes don't forget general ppl | no signal (H_no-signal) | pre-check gate + full-ΔW positive control; pivot to deliberate-deletion arm if dry |
| ΔW·P_unt tiny ⇒ recovery≈0 by construction | spurious complement-locus | the question IS recovery-per-removal; tiny removal with large recovery = core-locus, tiny removal with ~0 recovery = complement-locus — both interpretable against the positive control |
| efficiency ratio unstable (small denominator) | over/under-call | verdict on raw (removal, recovery) pair + the ratio, not the ratio alone |
| surgery changes new-task performance | "matched task" unverified at the gate | gate uses removal-fraction as the task-impact proxy; the real new-task eval is in the retraining arm (§3) |
| q-defined band, surgery on q+k | q/k asymmetry | parent verifies q_proj 18/18 ∧ k_proj 18/18 untouched; q/k-only deferred |
| bf16 roundoff | ppl noise | logits→fp32 CE; ΔW + projector in fp64 |

## 9. Blind protocol + runbook (strict order)
1. **Weight-free dry-run (pre-freeze gate):** on tiny synthetic tensors — the surgery identity
   `W0 + ΔW(I−QQᵀ) == W_ft − ΔW·QQᵀ`; removal-fraction = ‖ΔW QQᵀ‖²/‖ΔW‖²; planted core-locus (a ΔW whose
   forgetting lives in span(U) → removing U·component recovers a planted "base" output, random does not);
   removal-fraction monotone in k; positive control (full removal) = exact base. No GPU.
2. **Fail-fast preflight (first GPU step):** load base pt-224; projector idempotent; native blank-image
   MMLU within ±3 of recomputed chance; base ppl recomputed (cross-check ≈ 22.4). Abort on fail.
3. **Pre-check:** ppl_ft for all 24 fine-tunes → forgetting set. If empty → H_no-signal, stop+report.
4. **Controls before contrast:** full-ΔW positive control per forgetting ft, then the surgery arms.
5. **Unblind once:** fill §11 grid whatever the result. Complement-locus / VOID reported, not relabelled.
6. Critic-before-belief; fail-loud (no try/except, no synthetic fallback).

## 10. Artifacts + figures
- `forgetting_locus.json` (base/ft ppl, forgetting set, per-ft per-k per-arm recovery + removal-fraction
  + efficiency, verdict_basis, verdict).
- **F1** per-ft forgetting (ppl_ft − ppl_base, sorted). **F2** recovery vs removal-fraction scatter,
  one point per (ft, arm), U_unt vs random-band vs bottom-σ vs full — the headline (up-and-left = the
  efficient forgetting locus). CI + null overlaid + provenance footer.

## 11. Pre-registered prediction grid (filled at unblind)
| k | #forgetting ft | median removal-frac U_unt | median recovery U_unt | recovery random-band | recovery bottom-σ | eff contrast vs rand (CI) | eff contrast vs bot-σ (CI) | verdict |
|---|---|---|---|---|---|---|---|---|
| 32 |  |  |  |  |  |  |  |  |
| 128 |  |  |  |  |  |  |  |  |

## 12. Compute budget + references
- One self-terminating AWS `pg` GPU job (p5.4xlarge / g6e.8xlarge, `--no-weights`). Gram (24 ft) +
  pre-check (24 ppl) + surgery (forgetting subset × {U_unt,3×rand,bottom-σ,top-σ,full} × {32,128}).
  ~3–5 GPU-h; cached weights, no training. Budget 420 min.
- References: `invariant_core-FUNC` result (the LIVE finding this builds on); `invariant_core` +
  `-TRIV` (the band). Anti-forgetting framing — positive substantive claim, no method asserted until
  the retraining arm.
