# W6 PT→Mix — RESULT (enrichment; heavily hedged after adversarial critic)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Prereg.** [`2026-05-30_w6_ptmix_prereg.md`](2026-05-30_w6_ptmix_prereg.md).
**Freeze of record.** tag `w6-ptmix-prereg` → commit **`44737fb`** (`infra/aws-pg`). ⚠️ The prereg
prose was first written citing `350f513`; the tag was then re-pointed to `44737fb` after two
**pre-unblind, control-data-only** corrections (the subspace positive-control readout + the
capacity-fallback launcher). No real `Δa_mix` was observed before the re-point; unblind ran
strictly after. The authoritative freeze SHA is **`44737fb`** — see `2026-05-30_w6_critic.json`
finding [provenance].
**Critic.** [`2026-05-30_w6_critic.json`](2026-05-30_w6_critic.json) — 4 adversarial lenses + lead
synthesis. **This document adopts the critic's hedging in full; the earlier draft over-stated.**
**Compute.** `pg` launcher, g6e.8xlarge, controls + unblind (L20, then L5+L12), self-terminating,
~12 GPU-h. Reuses the W9 Diff-SAE pipeline verbatim; only the model pair differs.
**Scope.** NO confirmatory weight (enriches W7).

---

## TL;DR (the honest version)

On the **RefCOCO-testA + TextVQA probe**, a second independent sparse instrument (Diff-SAE)
trained on `Δa_mix = a(PG2-mix) − a(PG2-pt)` finds **survivor counts at or near the FDR
false-positive rate** at L5/L12/L20 — **consistent with re-weighting, on this probe** — and the
crosscoder is behaviourally faithful (cc_recon ≫ cc_error). This **points the same direction as
W9** (Gemma→PT) but, per the critic, **does NOT establish "the re-weighting mechanism generalizes
across both training stages"**: the two studies have non-comparable `before` models, different
instrument-validation gates, a probe that likely misses what *instruction*-tuning changes, and a
ρ_novel metric with no resolution at the 0–2-survivor scale where the signal actually lives. **W6
is admissible as enrichment, scoped to this probe; the strong cross-stage claim is withdrawn.**

---

## 1. What was measured

AFTER = `paligemma2-3b-mix-224` LM residual; BEFORE = `paligemma2-3b-pt-224` (the W9 "after").
Both released models, identical arch/tokenizer → token-paired residuals, `Δa_mix` isolates the
**second** fine-tune (task/instruction tuning). Same probe, layers, sealed-half firewall, N3/N4
controls, ρ_novel + R_KL readouts as W9. Controls passed (`instrument_works=True`; subspace
positive-control recovery 0.977/1.0/1.0; N4 collapse 0.045–0.053; N3 floors L5≈0.867/L12≈0.894/
L20≈0.757).

## 2. ρ_novel — reported as SURVIVOR COUNTS (not the fraction; the critic was right)

ρ_novel = survivors / full-dict-size dilutes 1 survivor (of 36864/73728) to ~1e-5 → rounds to 0,
so the fraction has **no resolution** at the scale the signal lives. The discriminating quantity is
the integer cross-check survivor count out of the (small) candidate pool. Sealed confirmation half,
3 seeds; **confirmation cross-check (cc_conf) / text-stratified (cc_text)** survivors:

| layer | width | cc_conf survive/cand (s0/s1/s2) | cc_text survive/cand (s0/s1/s2) |
|---|---|---|---|
| L5  | x16 | 0/0, 0/0, 0/0 | 0/0, 0/0, 0/0 |
| L5  | x32 | 0/1, **1/2**, 0/3 | 0/1, **2/2**, **1/3** |
| L12 | x16 | 0/0, 0/0, 0/0 | 0/0, 0/0, 0/0 |
| L12 | x32 | 0/0, 0/0, 0/0 | 0/0, 0/0, 0/0 |
| L20 | x16 | 0/2, 0/1, 0/4 | 0/2, 0/1, 0/4 |
| L20 | x32 | 0/4, 0/1, 0/0 | 0/0 … all 0 |

**Reading (honest).** L12 and L20: **zero** survivors in both strata, every cell — clean
re-weighting. L5 x32: the candidate pools are tiny (1–3) and the **text stratum has 0/2/1
survivors** — i.e. at seed 1, 2 of 2 candidates survive. Per the prereg's **own prediction grid**,
text-stratum survivors > 0 is the H_new_mix signature. So L5 x32 is **not clean-zero**. Whether
those 0–2 survivors exceed the BH-FDR false-positive expectation on a 1–3-candidate pool is
**unresolvable at this count** — they are at/near the floor. We report them rather than bury them
under the (zero) image-dominated cc_conf headline. This is the one place W6 is not unambiguously
re-weighting; it is a 2-direction, single-seed, single-(layer,width) wrinkle on the wide dictionary.

## 3. R_KL — with bootstrap CIs + absolute nats (the critic's must-fix)

Patch recon through the MIX model at L; KL over kept text positions; baseline = patch a_pt;
ceiling = patch a_mix (=0, hook-identity check). `base_gap` = baseline KL in nats.

| layer | base_gap | cc_recon [CI] | cc_error [CI] | diffsae_x16 [CI] | diffsae_x32 [CI] |
|---|---|---|---|---|---|
| L5  | 0.90 | 0.951 [.944,.956] | −0.024 [−.072,.022] | 0.945 [.934,.953] | 0.955 [.944,.963] |
| L12 | 0.96 | 0.826 [.805,.844] | 0.040 [.003,.077] | 0.864 [.849,.877] | 0.895 [.880,.908] |
| L20 | 2.54 | 0.940 [.932,.948] | 0.055 [.040,.069] | 0.950 [.943,.957] | 0.960 [.954,.965] |

**Reading.** cc_recon ≫ cc_error at every layer (non-overlapping CIs) → **crosscoder behaviourally
faithful** for PT→Mix — but note **L12 cc_recon = 0.826 is materially weaker** than L5/L20 (~0.94)
and than every W9 value (0.97+), so "faithful too" is genuinely weaker at L12. cc_error CIs are
near-zero (L5 includes 0) — expected: cc_error is near-tautological (the error buffer → a_before as
crosscoder FVU→0), so cc_recon≫cc_error is a **consistency check, not independent** faithfulness
evidence; the load-bearing comparison is cc_recon-vs-diffsae.

**Claim "Diff-SAE ≥ crosscoder" — restricted to L12.** Only at L12 are the diffsae CIs
(x16 [.849,.877], x32 [.880,.908]) **above** cc_recon CI ([.805,.844]). At L5 diffsae_x16 (0.945)
is *below* cc_recon (0.951) and CIs overlap; at L20 it's marginal. And the L12 gap is most likely a
**single-stream-target-easier-to-fit artifact** (the Diff-SAE fits one stream Δa; the crosscoder
fits two) amplified by the tiny base_gap denominator — **not** "the delta is captured better." We do
not generalize it.

## 4. The W6-vs-W9 comparison — qualitative direction-agreement ONLY

| | W9 (Gemma→PT) | W6 (PT→Mix) |
|---|---|---|
| BEFORE | **synthetic** decoder-reset-to-base-gemma2 (never a coherent VLM) | **real** released PT VLM |
| novel survivors (sealed) | ≈0 (tiny image-only tail) | ≈0 (L5 x32 text tail 0–2) |
| crosscoder faithful | yes (cc_recon 0.97–0.99) | yes, weaker at L12 (0.83–0.95) |
| base_gap (nats) | 3.35 / 3.69 / 4.29 | 0.90 / 0.96 / 2.54 |

**Both point toward re-weighting** — but the comparison is **qualitative direction-agreement, not an
apples-to-apples mechanism test**, on three grounds the critic raised:
1. **Non-comparable befores.** W9 asks "does multimodal pretraining add directions outside a
   *never-trained surrogate's* span"; W6 asks "does task-tuning add directions outside *real PT's*
   span." Different questions sharing a scalar.
2. **base_gap confound (Claim 3 downgraded).** The probe (RefCOCO/TextVQA) is **in-distribution for
   the MIX tuning mixture**, so a small MIX-vs-PT divergence is *expected by construction*. The
   smaller base_gap is **NOT** evidence that "task-tuning perturbs the LM far less than multimodal
   pretraining." Restated: *on the in-distribution probe, MIX-vs-PT behavioural divergence is small
   (0.9–2.5 nats).* The cross-stage "lighter touch" claim is **withdrawn.**
3. **Different instrument gates.** W9 controls validated with single-cosine ≥0.8; W6 with
   subspace-recovery ≥0.8 (swapped in because the small mix delta splits a planted direction across
   columns, under-reading single-cosine). The subspace metric is more correct, but **W9 was not
   re-run on it**, so the two arms' "instrument_works" certifications are on different axes. Stated,
   not papered over.

## 5. Load-bearing limitations (read before any use)

- **Probe blindness (the most likely to flip the conclusion).** MIX is **instruction-tuned**; its
  changes should surface on instruction-following, formatting, verbosity, multi-task diversity —
  **none of which this image-grounded probe (96.4% image tokens, ~1872 sealed text tokens) samples.**
  Both the novelty readout (image-dominated) and the only behavioural bound (text-only R_KL on the
  same narrow probe) are evaluated near the *wrong* distribution for an instruction tune. A new
  instruction-following direction could be flat on RefCOCO/TextVQA and **invisible to both ρ_novel
  and R_KL.** Every W6 claim is scoped "on the RefCOCO/TextVQA probe." An off-MIX-distribution probe
  is the #1 follow-up.
- **Shared sparse-instrument blindness.** Both readouts are BatchTopK k=100; a dense/distributed
  PT→Mix change is invisible to both ρ readouts — bounded only behaviourally by R_KL, and L12
  cc_recon=0.826 leaves ~17% (~0.16 nats) unexplained, exactly where a dense change could hide.
- **ρ_novel resolution.** Candidate pools of 0–4 mean the test cannot resolve novelty at the
  survivor scale regardless of ground truth; the verdict rests on counts at/near the FDR floor.
- **method-(ii) base dict** = gemma-2-2b, two fine-tunes upstream of MIX → meaningless for PT→Mix
  novelty; excluded from all claims (as in W9).
- **No pt-mix-specific preflight.** W9's preflight validated `build_before_after` (state-dict swap),
  not the `build_pt_mix` path; controls passing is the de-facto pipeline-intact check here.

## 6. Verdict + W7-fold phrasing

**Verdict: QUALIFIED re-weighting on the RefCOCO/TextVQA probe; enrichment only; cross-stage
generalization NOT established.** Fold into W7 with exactly this phrasing:

> A second sparse instrument (Diff-SAE) trained on the PT→Mix activation delta independently
> reports cross-check survivor counts at or near the FDR false-positive rate (L12/L20 exactly
> zero; L5×32 a 0–2-survivor text-stratum wrinkle at one seed), consistent with re-weighting **on
> the RefCOCO/TextVQA probe**, and the crosscoder is behaviourally faithful there (cc_recon ≫
> cc_error, weaker at L12). This **points the same direction as the Gemma→PT result (W9)** but does
> **not** establish that the mechanism generalizes across training stages: the two arms have
> non-comparable `before` models, different instrument gates, and a probe that likely misses where
> instruction-tuning actually differs. No confirmatory weight.

Do **not** write "task-tuning also re-weights, mechanism confirmed across both stages."

## 7. Figures + artifacts

`../figures/w6_figures/*.{png,pdf}` (5; LFS) — rendered from the v2 merged metrics. Deferred (as
W9): cross_instrument, delta_map. S3: `results/w6_ptmix_unblind/{L20,L5_12}/out/metrics.json`,
`results/w6_ptmix_unblind/metrics_merged.json`, `results/w6_ptmix_controls/out/controls.json`,
`results/w6_figures/`. Freeze tag `w6-ptmix-prereg` @ `44737fb`.

## 8. Disposition of the critic's must-fixes

- **[1 provenance]** reconciled — freeze SHA `44737fb` recorded here + in the prereg, re-point
  reason + "no Δa_mix before re-point" assertion stated. ✓
- **[3 R_KL CIs + nats]** done — §3 reports CIs + base_gap nats; Claim 4 restricted to L12 +
  reframed as artifact. ✓
- **[4 survivor counts + text stratum]** done — §2 leads with counts, folds in cc_text, adjudicates
  L5×32 against the prereg grid. ✓
- **[2 equalize instrument gate]** disclosed (§4.3) rather than re-run, *because the mechanism-
  equivalence claim it would support is withdrawn*; the subspace metric is the more correct one.
- **[5–10]** disclosed as limitations in §4–§5 (synthetic-before, probe-blindness, claim-3
  downgrade, cc_error tautology, method-ii, no pt-mix preflight). Probe-blindness flagged as the
  #1 follow-up.
