# W6 PT→Mix — adversarial critic synthesis

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

**Provenance.** Workflow `w6-critic`, 4 lenses + lead synthesis, run 2026-05-30 against the frozen pt-mix result (tag `w6-ptmix-prereg` @ `44737fb`). Lenses verified findings against the frozen code. Raw: [`2026-05-30_w6_critic.json`](2026-05-30_w6_critic.json). The result doc adopts this hedging in full.

## Lens verdicts

| lens | verdict | conf | crit | maj |
|---|---|---|---|---|
| Statistical validity | supports_claims | 0.74 | 0 | 2 |
| CROSS-STUDY COMPARABILITY | undermines | 0.78 | 0 | 2 |
| OVERCLAIM / MECHANISM | inconclusive | 0.72 | 0 | 3 |
| COMPLETENESS / WHAT IS MISSING | inconclusive | 0.8 | 1 | 4 |

## Lead-scientist synthesis (verbatim)

All load-bearing technical claims confirmed: `mask.mean()` is the full-dict denominator (rho is a dilution artifact at the 0-2-survivor scale), the positive-control gate at 44737fb is the subspace readout (changed post-prereg-text), and rho is gated on cc_conf only. I have what I need to write the verdict.

LEAD SCIENTIST VERDICT — W6 PT→Mix (synthesis of four adversarial lenses)

Verified independently against the frozen code at tag w6-ptmix-prereg (which resolves to 44737fb, NOT the 350f513 the prereg doc cites — confirmed via git rev-list; the tag commit is also not an ancestor of the prereg-doc HEAD 03757d6). Confirmed: rho is gated on cc_conf only (w9_unblind.py:250-255, cc_text mask discarded), rho denominator is full-dict mean (diff_metrics.py:80), both instruments are BatchTopK k=100 (diff_sae.py:19, diff_harvest.py:395), positive-control gate is the subspace readout swapped in post-prereg-text (w9_controls.py:150,166).

(1) Does W6 support "the second fine-tune also re-weights; mechanism generalizes across both stages" — as enrichment, no confirmatory weight?

Partially, and only in the weak form. As ENRICHMENT with no confirmatory weight, the rho_novel≈0 result is admissible and points the same direction as W9. But three of four lenses converge that the strong reading ("mechanism generalizes") overreaches what the data carry, for reasons that are not just hedging:

- rho_novel≈0 is substantially a low-power / denominator artifact, not a positive "we looked hard and found nothing." The discriminating signal lives entirely in integer survivor counts (0-2), which a full-dict denominator (36864/73728) dilutes to ~1e-5 → rounds to 0.0. At L20 the candidate pool is 1-4; the test cannot resolve novelty at that scale regardless of ground truth.
- Shared-instrument blindness is real and only partially closed: both readouts are BatchTopK k=100 by deliberate design, so a dense/distributed PT→Mix change is invisible to BOTH rho readouts. The only non-sparse guard is R_KL, and at L12 cc_recon=0.826 leaves ~17% (~0.16 nats) of the delta unexplained — exactly where a dense change could hide.
- The text stratum (where the behavioral claim lives) is NOT folded into the headline rho: cc_text survivors at L5 x32 are [0,2,1] across seeds, which the prereg's own prediction grid reads as pointing toward H_new, while the headline (image-dominated cc_conf [0,1,0]) reads as clean re-weighting.

Verdict on (1): Admit as enrichment, bound to the exact W9 phrasing — "a second sparse instrument independently reports near-zero novel fraction on the PT→Mix pair, consistent with re-weighting on this probe; dense-change blindness is bounded only behaviorally by R_KL." Forbid "mechanism generalizes / confirmed across both stages" unconditionally. No confirmatory weight is correct and must stay.

(2) Is the W6-vs-W9 comparison fair, or must it be hedged?

Must be hedged, on two independent grounds — this is the weakest part of the package.

- Non-comparable "before" distributions. W9's before is a synthetic decoder-reset Frankenstein (PG decoder overwritten with base gemma-2-2b; a decoder that never saw the projector's visual tokens). W6's before is a real released PT VLM. So "rho≈0 in both" compares "does real task-tuning add directions outside real-PT's span" against "does multimodal pretraining add directions outside a never-trained surrogate's span." These are mechanistically different questions sharing only a scalar. The comparison is qualitative direction-agreement, not an apples-to-apples mechanism test.
- The base_gap comparison underlying Claim 3 is confounded by probe selection. base_gap is KL at TEXT positions on a RefCOCO/TextVQA probe that is in-distribution for the MIX tuning mixture but is a never-coherent surrogate for the W9 before. A small MIX-vs-PT divergence is the EXPECTED outcome of MIX having been tuned for exactly these tasks — it is not evidence that "task-tuning perturbs the LM far less." Claim 3 must be downgraded to: "On the RefCOCO/TextVQA probe (in-distribution for MIX), the MIX-vs-PT behavioral divergence is small (0.9-2.5 nats)." Drop the cross-stage generalization.
- Threat (b) (different N3 floors) is correctly handled and does NOT undermine — floors are pair-specific by construction; comparability rests on the post-cross-check ~0 null, not equal floors. State this in wording; no remediation.

One comparability defect is more than a wording fix: the instrument-validation gates differ across arms. W9 validated with single-cosine ≥0.8; W6 validated with subspace-recovery ≥0.8, swapped in AFTER the prereg text, BECAUSE the W6 mix-pair would have failed the cosine gate (~0.76 at 0.5x plant per commit 7ba53c5). The subspace readout is the more correct metric (BatchTopK genuinely splits a planted direction across columns), so the fix likely strengthens both arms — but W9 was never re-run on it, so "instrument_works" is certified on different axes for the two arms whose equivalence is the deliverable.

(3) Load-bearing caveats

a. Synthetic-before non-comparability (W9 Frankenstein vs W6 real PT) — load-bearing for the entire cross-study claim. Caps it at qualitative direction-agreement.

b. tiny base_gap underpowering — load-bearing for Claims 3 and 4. R_KL = 1 − recovered/base_gap; at base_gap=0.90 nats (W6 L5) the small denominator amplifies tiny absolute KL into large R_KL swings. The diffsae≥cc_recon "inversion" (Claim 4) is +0.004 (L5, x16 actually BELOW cc_recon), +0.069 (L12), +0.020 (L20) — only L12 plausibly exceeds the ~0.01-0.015 bootstrap CI; L5/L20 are inside noise. The inversion is also mechanistically expected: Diff-SAE fits one stream (Δa), the crosscoder must fit two — a smaller target is easier to fit, which has nothing to do with "the delta being captured better." R_KL CIs were a W9 MUST-FIX; only widths (not seeds) were added. W6 numbers are reported as bare points with no CI in the RESULTS summary.

c. probe blind to where Mix differs — load-bearing for Claims 1 and 2, and arguably the single most important scientific caveat. The probe is image-grounded RefCOCO/TextVQA, img_frac=0.964 (~1872 text tokens sealed). MIX is an INSTRUCTION-tuned model; its changes should surface on instruction-following, formatting, refusal/verbosity, multi-task diversity — precisely what this probe does not sample. So both the novelty readout (image-dominated cross-check) and the only behavioral bound (text-only R_KL on the same narrow probe) are evaluated near the wrong distribution. A new instruction-following direction could be flat on RefCOCO/TextVQA text and invisible to rho_novel AND under-weighted in R_KL. This is C5 inherited from W9, but strictly worse for an instruction tune.

Additional real (not fatal) caveats: cc_error is near-tautological by construction (error buffer → a_before as FVU→0), so cc_recon≫cc_error is a consistency check, not independent faithfulness evidence — the load-bearing faithfulness comparison is cc_recon-vs-diffsae. L12 cc_recon=0.826 is materially weaker than every W9 value (0.973-0.986), so "faithful too" is genuinely weaker at L12. The method-(ii) base dictionary is base gemma-2-2b, two fine-tunes upstream of MIX — meaningless for PT→Mix novelty (excluded from claims in both studies; just never cite its max-cos for W6). No persisted results/w6_ptmix_*/metrics.json was located in this worktree (task still in_progress) and there is no pt-mix-specific preflight gate — the W9 preflight validated build_before_after (state-dict swap), NOT the build_pt_mix path actually exercised here.

(4) Ranked: MUST-FIX before W7 vs DISCLOSE-AND-PROCEED

MUST-FIX (block folding into W7 until done):

1. Reconcile provenance. Prereg doc cites freeze @350f513; tag points to 44737fb (3.5h later, after the entire positive-control change). Amend the prereg/result to record both SHAs, the re-point reason, and a timestamped assertion that no real Δa_mix was observed before the re-point and that unblind ran strictly after. A frozen prereg whose recorded SHA ≠ its tag is exactly the provenance gap the project's baseline-discipline rule exists to prevent. Cheap; non-negotiable for a "frozen-before-unblind" trust anchor.

2. Equalize the instrument-validation gate across arms. Re-run the W9 positive control under the subspace readout (or report W6 under both), so both arms share one gate, and state whether W6 would have passed W9's cosine gate. Until then, do not assert mechanism equivalence; frame as "W6 holds under a feature-split-robust control W9 did not use." Also correct the subspace docstring floor (claims ~0.06/13× headroom; empirically ~0.23-0.25/~3.4× at the actual dict width).

3. Report R_KL with bootstrap CIs (they exist in the output, are absent from the summary) and add absolute KL in nats alongside the ratio so small-denominator amplification is visible. Then restrict Claim 4 to where the gap exceeds the CI (L12 only) and reframe it as a single-stream-target-easier-to-fit effect, NOT "captured better." Drop the inferential framing.

4. Restate rho_novel as raw survivor counts with per-cell candidate denominators (e.g. "0/179", "0/3") plus the across-seed CI the code computes, not the full-dict fraction. Fold the TEXT stratum in as a second headline number and explicitly adjudicate the L5 x32 cc_text [0,2,1] against the prereg's own prediction grid. The verdict must read "survivor counts at/near the FDR false-positive rate," not "rho≈0."

DISCLOSE-AND-PROCEED (state as limitations; do not block, given enrichment-only status):

5. Synthetic-before non-comparability — disclose; bind the cross-study claim to qualitative direction-agreement; forbid quantitative apples-to-apples mechanism language. (Could be promoted to must-fix if W7 wants any quantitative cross-stage claim.)

6. Probe blindness to instruction-tuning behaviors — disclose prominently; scope every W6 claim to "on the RefCOCO/TextVQA probe." Promote the off-(MIX)-distribution R_KL probe from W9 "future work" to a stated limitation that gates claim strength. (Strongly consider promoting to must-fix — this is the caveat most likely to flip the conclusion if Mix's real changes live off-probe.)

7. Claim 3 downgrade — disclose the probe-selection confound; restate "small divergence on the in-distribution probe," drop "task-tuning perturbs the LM far less."

8. cc_error semantics — disclose as a near-tautological consistency check; report its CI; make cc_recon-vs-diffsae the load-bearing faithfulness statement; flag L12 cc_recon=0.826 as a real drop.

9. method-(ii) base-dict mismatch (two stages upstream) — disclose and exclude from every W6 claim (same disposition as W9).

10. Persist results/w6_ptmix_*/metrics.json with the freeze SHA and verify headline numbers are read from JSON not prose; add a cheap pt-mix-specific pipeline-intact gate (the W9 preflight did not cover build_pt_mix).

Bottom line, no spin: W6 is admissible as enrichment but is currently over-stated. Its genuine signal — survivor counts at/near the FDR floor on the PT→Mix pair — is consistent with re-weighting on this probe and pointed the same direction as W9. It does NOT establish "the mechanism generalizes across both training stages": the two arms have non-comparable befores, different instrument gates, a probe that likely misses what instruction-tuning changes, and a rho metric with no resolution at the scale where the signal lives. The diffsae≥cc_recon inversion (Claim 4) is most likely a small-denominator + single-stream-target artifact, not a finding. Fix the four provenance/statistics items (1-4) before W7; disclose 5-10 as bounded limitations, with probe-blindness (6) the one I would most seriously consider promoting to must-fix.