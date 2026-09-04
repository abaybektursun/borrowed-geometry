# FLENS — result: the SAE feature lens does NOT rescue localization of the L16 deletion (Gemma-2)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Workstream `flens`. Result for the frozen prereg `2026-06-29_functional_lens_prereg.md`; live journal
`2026-06-29_functional_lens_journal.md`; figures `figs/flens_F*`. Numbers recompute from the banked JSONs
(`results/flens_disc2/out/flens.json`, `results/flens_confirm2/out/flens.json`) — never from this prose.

## §0 Status + provenance
- **Status:** RESULT (discovery + sealed confirmation). Prereg FROZEN `f5504b2`, amended `ecf3c4d`
  (SAE-faithfulness gate re-specified on control data, pre-contrast — §0 amendment; see below). Discovery
  run `results/flens_disc2` (instance i-0c39e8ec895674dae, g6e.8xlarge, s_sha `403d5ea7768bf06e`).
  Confirmation run `results/flens_confirm2` (instance i-02386a5a07c5611ad, g6e.2xlarge).
- **Generation firewall:** Gemma-2 only; the 26-layer assert passed (`firewall 26==26`). SAE pinned at
  `layer_16/width_16k/average_l0_78` (the LATLOC/LATABLATE locus); `layer==16` assert passed.
- **Provenance:** floor/intact/ceiling recomputed on the SAME items @ the run; figures from the banked JSONs.

## §1 The question and the answer
**Question.** LATABLATE showed the Gemma-2 blank-image MMLU-MCQ deletion at L16 is not a low-rank removable
LINEAR direction. Every program instrument is linear; a transformer computes in features. Does swapping only
the LENS — linear subspaces → the Gemma Scope SAE feature basis the network learned — reveal the deletion as
**sparse / structured** in the feature basis where it was structureless in the linear one?

**Answer (discovery, n=1904).** No. Setting the top-K (intact−deleted)-differing SAE features to their intact
per-item values at L16 restores essentially nothing at every K, and **setting ALL features to intact (K=full)
restores nothing either: RF=+0.018 (acc 0.244 ≈ chance/floor 0.240)**. The minimal restoring K* is **None** (no
K reaches τ=0.50, none beats the matched-random null). The SAE-feature patch shows **no advantage over the
linear SVD controls** — at most K the raw/whitened SVD patches are equal to or above the feature patch. The
feature lens localizes the deletion no better than the linear lens.

This is a **null for the hoped-for "lens rescues it."** It REINFORCES, not breaks, the program's
"instruments-blind → irreducible" leg: the network's own (SAE) feature dictionary — at least as read by this
lens — does not contain the deletion's readout-relevant change either. Reconciled with the preserved SAE
round-trip (below), the *difference* (deletion) lives in the residual's SAE-orthogonal complement (the
reconstruction-error directions), not in the feature dictionary.

## §2 The verified SAE-OOD limitation (bounds the interpretation)
The frozen `EV ≥ 0.70` faithfulness gate aborted the first discovery run (intact L16 EV = −1.17) while the
behavioral round-trip MCQ was preserved. A diagnostic (`flens_faith_diag.py`) verified the cause is NOT a bug:
the text-trained Gemma Scope SAE is **partially OOD on the PG2 blank-image MULTIMODAL forward**.

| residual distribution | EV | cosine | mean L0 |
|---|---|---|---|
| TEXT-only gemma-2-2b L16 (SAE in-distribution) | **+0.55** | 0.85 | 80 |
| all-position PG2 multimodal L16 | −0.31 | 0.86 | 90 |
| last-token PG2 multimodal L16 (the patch site) | −0.99 | 0.90 | 71 |

On its training distribution the SAE reconstructs well (EV+0.55, normal L0); on the multimodal forward the
residual is mean-dominated so variance-normalized EV goes negative, while the recon stays directionally
faithful (cosine 0.90) and **preserves the MCQ readout** (round-trip MCQ 0.497 ≈ intact 0.476). The gate was
re-specified on control data, pre-contrast, to the robust study-aligned criteria (round-trip MCQ + cosine ≥
0.50; EV reported) — a labeled amendment, verdict rules unchanged.

**Consequence for the read:** the SAE is a usable but OOD lens here. A POSITIVE (feature-sparse) would have
been informative-by-behavior despite OOD; the observed NULL is **ambiguous** — the deletion may be genuinely
un-feature-localizable, OR invisible to *this* text-trained lens on the multimodal forward. Pre-registered as
such (§8 threat 2b). A text-native re-lens (where the SAE is in-distribution) is the staged follow-on that
would disambiguate.

## §3 Discovery descriptors (recompute from `results/flens_disc2/out/flens.json`)
- **Preflight:** intact MCQ 0.476, deleted 0.240 (≈chance), gap 0.236; eval-loop ≡ mmlu_blankimg at K=0 ✓.
- **Faithfulness (re-specified gate):** round-trip MCQ 0.497 ≥ intact−0.05 ✓; cosine 0.900 ≥ 0.50 ✓; EV −1.17
  (reported); deleted-side EV −2.97 (the fine-tuned residual is *further* OOD than intact).
- **Positive control FIRES:** zeroing the top-64 differing features in the INTACT model drops MCQ
  0.476 → 0.327 (−0.149) — the chosen features ARE causally relevant to the readout (so the null is not "we
  picked irrelevant features").
- **Feature activation drops under fine-tuning:** mean L0 intact 69.6 vs deleted 49.2.
- **Direction split:** 64.5% of the top differing features are SUPPRESSED (intact>deleted; the deletion
  silenced them) vs 35.5% corrupting (deleted>intact).
- **The complete K-sweep (F1):** RF_real ∈ [0.007, 0.038] across K∈{1..256}, every CI includes 0,
  beats_random=False at every K; raw/whitened SVD ∈ [0.009, 0.036]; K=full ceiling 0.018. Flat null.

## §4 Confirmation (sealed half, n=7453, K=64 — the K_small sparse boundary)
*Pre-registered (journal, committed `85c7540` before the run): confirm at K=64 = K_small. Blind prediction:
RF(64) CI-lo < 0.50, lens-margin CI-lo ≤ 0.20 vs BOTH controls, verdict_H_sparse = False.* Run
`results/flens_confirm3` (i-0fc4592508b76519e). **B1 freeze integrity verified:** loaded S sha
`403d5ea7768bf06e` + SAE path matched discovery. Faithfulness gate passed (round-trip MCQ 0.472 ≥
intact−0.05, cosine 0.901 ≥ 0.50; EV −1.218 reported). The eval-loop≡mmlu_blankimg gate agreed within **6 of
7453 items** (0.08%, acc_diff 0.0003 — the near-tie batch noise the gate was relaxed to tolerate, §0 amend b).

**Headline (sealed):**
- **RF(K=64) = 0.028, 95% CI [−0.004, 0.060]** — includes 0, far below τ=0.50. No restoration on held-out items.
- **Lens margin vs RAW-SVD = +0.043, CI-lo +0.014**; **vs WHITENED-SVD = +0.041, CI-lo +0.012** — both
  positive but **~15× below δ_lens=0.20**, so `beats_*_svd_by_delta_lens = False` for both.
- margin over random +0.026 (beats_random_by_delta False); **K=full sealed ceiling RF = 0.010**.
- **verdict_H_sparse = False.** The blind prediction held on every cell.

The raw/whitened SVD patches are themselves slightly NEGATIVE on the sealed half (−0.015 / −0.014), so the
feature patch's small positive margin (~0.04, CI-lo just above 0) is a **sliver of feature-specific signal —
the feature lens captures marginally more than the linear lens — but it is trivially small and far below the
threshold for any "structured in the feature basis" claim**. No restoration; no meaningful lens advantage.

## §5 Pre-registered prediction grid (filled at unblinding — prediction held on every cell)
| Cell | H_sparse | H_irreducible | Observed (discovery) | Observed (confirmation K=64) | Verdict |
|------|----------|---------------|----------------------|------------------------------|---------|
| minimal K* (disc RF ≥ τ) | ≤ 64 | none | **None** | — | **H_irreducible** |
| RF(K*) CI-lo vs τ=0.50 | > 0.50 | ≤ 0.50 | RF_full 0.018; all K < 0.04 | **−0.004 ≤ 0.50** | H_irreducible |
| lens margin vs RAW-SVD CI-lo vs δ=0.20 | > 0.20 | ≤ 0.20 | ≤ 0 (feature ≤ SVD) | **+0.014 ≤ 0.20** | H_irreducible |
| lens margin vs WHITENED-SVD CI-lo vs δ=0.20 | > 0.20 | ≤ 0.20 | ≤ 0 | **+0.012 ≤ 0.20** | H_irreducible |
| top-K feature survival | present | present | present (L0_del 49) | present (L0_del 49) | features present |
| RF(K) − random vs δ_rand (descriptor) | > 0.20 | ≤ 0.20 | beats_rand False ∀K | **+0.026, False** | H_irreducible |
| SAE faithfulness gate (round-trip + cosine) | pass | pass | **pass** (0.497 / 0.900) | **pass** (0.472 / 0.901) | pass |

**Verdict: H_irreducible (OOD-bounded).** Every confirmation cell matched the H_irreducible column and the
pre-committed blind prediction (`85c7540`). No post-unblind rule was changed.

## §6 Verdict + what it forces us to revise (truth-first; no mission-bar grading)
**Verdict: H_irreducible, OOD-bounded.** Swapping the lens — linear subspaces → the Gemma Scope SAE feature
basis — did NOT reveal the L16 deletion as sparse or structured. On the sealed half, setting the top-64
differing SAE features to intact restores nothing (RF 0.028, CI spans 0); setting ALL features to intact
restores nothing (ceiling 0.010); and the feature patch beats the raw/whitened linear SVD controls by only
~0.04 (CI-lo ~0.012, ~15× below δ_lens). The functional lens localizes the deletion no better than the
linear lens. This **reinforces, not breaks, the program's "instruments-blind → irreducible" leg**: the
network's own feature dictionary — as read by this lens — does not contain the deletion's readout-relevant
change either; reconciled with the preserved SAE round-trip, the change lives in the SAE-orthogonal
reconstruction-error complement.

**What we ASSERT (held at the predictive ∧ novel ∧ practical bar) — narrowly:** nothing positive about a
mechanism. The hoped-for "the feature lens rescues localization" is **refuted** for this lens on this forward.
We do NOT claim "provably irreducible" — the verified SAE-OOD-on-multimodal limitation (§2) means the null is
ambiguous between *genuinely un-feature-localizable* and *invisible to this text-trained lens*.

**The banked, honest findings:**
1. **Methodological (the most transferable result):** text-trained Gemma Scope SAEs are substantially OOD on
   the PaliGemma2 blank-image multimodal forward — in-distribution text L16 EV +0.55 → multimodal EV<0, yet
   cosine 0.90 and the MCQ readout survives a round-trip. Anyone applying Gemma Scope to a multimodal Gemma-2
   derivative must gate on behavior/cosine, not variance-EV. (Caught a frozen gate that would have aborted the
   study on a metric artifact.)
2. **The bounded null** for the feature-lens-rescue hypothesis, confirmed on a sealed half with the
   pre-committed blind prediction holding on every grid cell.
3. **Descriptors:** the chosen features are causal (positive control −0.149); fine-tuning REDUCES L16 feature
   activation (L0 70→49) and pushes the residual further OOD (deleted EV −2.97/−2.65); 64.5% of the top
   differing features are suppressed (silenced) vs 35.5% corrupting.

**The follow-on that would disambiguate** un-localizable vs OOD-lens: a functional lens that is in-distribution
on the deployed forward — a SAE trained on the PaliGemma2 (or π0) residual stream, or a non-SAE functional
probe. Staged, not claimed here. This is the genuine open remnant the linear-lens program left, now sharpened:
the deletion is invisible to BOTH the linear basis AND a text-native feature basis applied OOD; whether a
forward-native feature basis would see it is the next question.

## §7 Provenance + cost
Discovery `results/flens_disc2` (g6e.8xlarge) + confirmation `results/flens_confirm3` (g6e.8xlarge);
faithfulness diagnostic `flens_faith_diag.py` (i-058…/i-0e58…). Substrate frozen `f5504b2`, amended `ecf3c4d`
(faithfulness gate) + `13168a8` (near-tie gate). All instances self-terminated (in-OS shutdown on completion);
one reaper deadline was extended once (a slow sweep), no idle burn. Figures F1–F4 regenerate weight-free from
the two banked JSONs.
