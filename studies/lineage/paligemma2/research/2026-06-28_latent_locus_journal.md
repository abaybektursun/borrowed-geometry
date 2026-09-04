# Latent-Locus (`latloc`) — live research journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Companion to the frozen prereg `2026-06-28_latent_locus_prereg.md`. Append at every milestone
(never backfill in batch). Each entry: `date · what changed · why · what's now open`.
Predictions are pre-registered in the prereg §11 grid and must be filled there **before** any
confirmation unblind.

---

## 2026-06-28 · prereg authored (DRAFT, not yet frozen)

**What.** Authored the Latent-Locus prereg: causal, depth-resolved localization of the Gemma-2
latent head-only MMLU deletion via cross-model residual patching, with the item-specific contrast
**ΔRF(L) = RF(correct-donor, L) − RF(wrong-donor, L)** as the primary readout. Arms: (1, MDE)
depth-resolved ΔRF profile + step statistic on Gemma-2; (2) localized weight-restore "surgical
un-forgetting", conditional on a localized verdict; (3, exploratory, by-analogy across the firewall)
latent-vs-erased restoration band on Gemma-1 π0; (4) cloze + control-task readout-vs-content at L*.

**Why.** Every prior workstream characterized the fine-tuning change by weight-space *statistics*;
none located the *function*. The central tension — generic distributed weight change → specific
reversible behavioral deletion — implies the specificity lives in the input-conditioned computation.
This is the first forward, causal localization of a deletion in this program.

**Provenance of the design (artifact-verified this session).**
- Instrument real: `lm_patching.ResidualCache:38` / `PatchHook:71` (`output[0]` capture/patch,
  never-zero `torch.where:110`), `recovery:177`, `make_pairs:200`.
- The design-pivot fact real: intact and deleted share a bitwise-identical `embed_tokens`/`lm_head`
  (`diff_harvest.py:133-141`, extended-vocab interface) while the decoder differs — this is exactly
  what makes raw RF(L) a monotone-depth wiring artifact and forces the depth-matched wrong-donor ΔRF.
- Scope check: the activation-patching-of-a-deletion experiment is genuinely UNRUN here (prior causal
  work is intra-model q/k input ablation `invariant_core_func.py` and weight surgery
  `forgetting_locus.py`, not cross-model activation patching).

**What's now open (before freeze).**
- The honest expected-value caveat: REPRICE already established this deletion is a readout-only
  collapse (cloze ~85% retained), so the *expected* Arm-1 outcome is a late/final-layer locus, which
  §6's **novelty gate** pre-commits to report as *trivial-confirmed, not a discovery*. The novel
  branches are: a mid-stack/single-head locus, a surprisingly-not-late locus, or Arm-3's
  latent-vs-erased contrast. Whether this expected-value profile justifies the spend is a PI call.
- NEW code to build before freeze (§13): the cross-MODEL accuracy-RF transplant driver, the
  Modal→aws_pg port of the patch hooks, the depth-matched wrong-donor ΔRF assembler, the
  matched-size random-LAYER null, the greedy + selected-vs-selected null, the frozen step statistic
  (k=3, calibrated on synthetics), the symmetric corrupt-direction driver.
- Weight-free dry-run (§13) must pass before freeze; fail-fast preflight (§9 step 1) reproduces the
  intact/deleted/floor anchors on the pinned `latloc` bucket before any patching.

---

## 2026-06-28 (cont.) · instrument BUILT + weight-free dry-run GREEN + design refinements

**What.** Built the NEW code (§13) and ran the §13 weight-free dry-run to completion on a pg CPU
instance (`--no-weights`, r7i.large; final green run `i-0049f324fcfa64f13`, S3
`results/latloc_dry_v6`). Two modules:
- `infra/pg/latloc.py` — PURE numpy core (no torch/GPU): frozen thresholds, RF math + paired
  bootstrap, ΔRF, `step_statistic`, `stable_onset_depth` (NEW adjudicator, see below),
  greedy minimal-set + selected-vs-selected null, random-layer null, donor permutation, BH-FDR,
  length-bucket index logic, a `SyntheticStack` linear model with a SHARED readout, and `dry_run()`.
- `infra/aws_pg/jobs/latloc_cell.py` — GPU orchestration (eager loader, firewall assert, length-
  bucketed correct/wrong-donor patch sweep banking RAW per-item arrays) + `dry_run_torch()` (the
  real `ResidualCache`/`PatchHook` on a tiny stack) behind a `--dry-run` entrypoint.
- `infra/pg/diff_harvest.py` — added a backward-compatible `attn_impl="sdpa"` kwarg to
  `build_before_after` (default unchanged for W9/W6; latloc passes `"eager"`).

**Why.** "Carefully implement, validate, test — no confounds, mistakes, wrong assumptions" (user).
The dry-run is the gate that proves the analysis LOGIC before any GPU spend.

**Dry-run result (GREEN, all §13 checks).** RF math; planted locus recovered (L\*=6); item-specific
margin 0.752 (correct RF 1.0 − wrong-donor RF 0.247); content-free ΔRF = 0.0 at every non-final
layer and ~1.0 at the final layer (Catch-6 demonstrated directly); minimal-|S| weak under BOTH
hypotheses (both =1); answer-leak guard; both real torch-hook checks (middle-layer patch non-trivial
vs intact AND deleted; `torch.where` patches exactly the masked positions and never zeros; shape
mismatch RAISES). It took FIVE iterations; each failure was a real catch (skewed-answer synthetic →
balance answers; over-strict wrong-donor-inert check → assert the correct−wrong δ margin instead;
no-op middle patch → corrupt every layer; and the step-statistic finding below).

**Catches folded in (these were "wrong assumptions" in the draft, now corrected in code + prereg).**
1. **Firewall not enforced (load-bearing).** §0/§13 claimed `relaw.n_decoder_layers` asserts ==26/==18.
   It does NOT (only asserts the index set is non-empty — verified against the tree). The numeric
   firewall now lives in `latloc_cell.assert_generation_layers` (asserts the live decoder count == 26).
2. **sdpa→eager.** The only cited loader `build_before_after` hard-coded `attn_implementation="sdpa"`,
   which mishandles PaliGemma's prefix-LM mask (memory `reference_paligemma_sdpa_wrong_forward`); the
   §4 read-out requires eager. Added the `attn_impl` kwarg; latloc forces eager.
3/5. **Same-length-bucket wrong-donor (position alignment).** A wrong-donor patches item j's residual
   into item i; with `padding="longest"`+left-pad, different-length items misalign image↔text. The
   sweep draws wrong-donors WITHIN an exact-token-length bucket (zero pad → position-for-position
   aligned; only content differs). This is the correct item-shuffled null.
4. **MCQ has no answer-suffix.** `mmlu_blankimg` reads the next-token letter logit (no suffix fed),
   so the W5 `labels==-100` answer-suffix carve-out is a CLOZE-only concern; for MCQ the full attended
   prompt is legitimately patchable. The dry-run asserts both the cloze-style exclusion and the MCQ
   no-suffix case.
6. **ΔRF removes content-free-ness, NOT depth (the load-bearing framing fix).** §1.4/§8-row-1 implied
   ΔRF "subtracts the depth-injection baseline." It does not: at the final layer the correct donor
   gives THIS item's answer (RF≈1) and the wrong donor a DIFFERENT item's answer (RF≈0), so ΔRF≈1
   there too, trivially (the content-free synthetic shows exactly this: ΔRF 0.0 non-final, ~1.0 final).
   What ΔRF removes is content-free-ness (item-specificity); the localized-vs-distributed (depth)
   question is the NOVELTY GATE + the concentration adjudicator below.

**Design REFINEMENT driven by the dry-run (a real fragility found, not papered over).** The §6
second-difference STEP STATISTIC does NOT separate localized from distributed: a genuinely
distributed deletion yields a JAGGED ΔRF curve (discrete-argmax restoration flipping in/out with
depth — STRUCTURAL, unchanged by averaging 5 donor seeds), whose max-second-difference is high.
Planted step 11.0 vs distributed step ~4.1; k=3 does not separate (and even k≈7 rests on a crude
synthetic). The robust signature the dry-run shows: a LOCALIZED deletion crosses δ once and STAYS
above it (clean mid-stack onset); a DISTRIBUTED one oscillates in/out of δ and only stabilizes at the
trivial final layer. So the concentration ADJUDICATOR is now `stable_onset_depth` (earliest layer from
which ΔRF stays ≥ δ); validated planted_onset=6 (mid-stack → novel), distributed_onset=11
(final-only → trivial per the §6 novelty gate). The step statistic is DEMOTED to a descriptive
secondary. §6/§7/§11 updated.

**Split reconciliation (resolved).** The draft invented `split_seed=20260627`; an ESTABLISHED lineage
split (`w16_probes.is_confirmation`, used by REPRICE/latmech) already exists. To keep latloc on the
SAME sealed items as the lineage (comparability), the job uses `w16_probes.is_confirmation`. §4 to be
updated to cite this rather than a new seed.

**What's now open (before freeze).** (a) the GPU MDE itself is unrun — `latloc_cell` main() is written
but only the dry-run path is validated; the preflight structural gates + bucketed sweep run on GPU
next. (b) k is no longer the adjudicator, so no k re-freeze is needed; record the step values as
descriptors only. (c) the prereg edits (Catches 1/2/3/4/5/6 + step-demotion + split) are being folded
now; the doc is still DRAFT (not frozen). (d) Arms 2/3/4 remain conditional/later.

---

## 2026-06-28 (cont.) · CONTEMPORANEOUS PREDICTION (logged BEFORE any GPU result — blind protocol)

Logged before the preflight/discovery/confirmation runs, per §9 blind discipline (the strongest
evidence against HARKing). Hypotheses held lightly; whichever lands is the result.

**Primary expectation (held lightly):** REPRICE established this deletion is a readout-only collapse
(blank-image MCQ to ~chance, cloze ~85% retained), and the intact/deleted decoders share a bitwise
lm_head, so I expect the **stable-onset depth to be LATE (final 1–2 layers)** → reported as
**trivial-confirmed, NOT a novel mid-stack locus** (§6 novelty gate). I expect the **item-specific
margin ΔRF(onset) CI-lower > δ=0.20** to HOLD (patching the correct item's late residual restores its
own MCQ answer; a wrong-donor does not) — i.e., restoration is genuinely item-specific, just not
mid-stack. Under that outcome **Arms 2/4 do NOT trigger** (conditional on a mid-stack localized
verdict) and are reported as not-run; **Arm 3** (pi0 latent-vs-erased, exploratory) is the live
interest.

**What would surprise me (and would be the novel result):** a mid-stack stable-onset (ΔRF stably ≥ δ
from a non-final layer), or a NOT-late onset. I also flag two ways the run could land in "cannot
adjudicate": (i) the preflight aborts for want of dynamic range (intact−deleted MCQ gap < 0.15 on the
eager forward); (ii) same-length-bucket retention is so low that the effective N is too small for a
CI. Both are reported as findings, not smoothed over.

Grid mapping: ΔRF(L*) CI-lower vs δ → **> 0.20 (expected)**; stable-onset → **final-layer (trivial)**;
earliest L* → **late**; wrong-donor at onset → **≪ correct**; corrupt patch item-specific → **yes
(expected)**; Arm 2/4 → **not run (expected)**; Arm 3 → **the open question**.

---

## 2026-06-28 (cont.) · GPU pipeline validated (smoke) + preflight dynamic range CONFIRMED

**Smoke run** (`results/latloc_smoke`, g6e.8xlarge, n_per_subject=30 discovery, 1-seed): the full GPU
pipeline is green end-to-end — eager loader OK, firewall 26==26, **preflight intact=0.467
deleted=0.213 gap=0.254** (the deletion is real and there IS dynamic range — pre-mortem worry (i)
resolved), sweep produces sensible floor/intact (0.253/0.446, matching the preflight), ΔRF profile
shows the expected **late ramp** (L22–25 ≈ 0.87→1.0). Banked cleanly.

**Retention finding (pre-mortem worry (ii)).** Same-length-bucket retention on the small smoke
(244 items) was 34% — a small-N artifact (≈4 items/subject → mostly unique lengths). The full
discovery (~33/subject) and confirmation (~130/subject) will retain far more; the job now logs
`retention=` and a `length_bias` (used vs dropped mean length) so the cost and any length-bias are
reported, not assumed.

**Design decisions folded into `latloc_cell.py` (production).**
- 5 wrong-donor seeds {201..205} per layer (the §6 null + the F1 seed band).
- **Confirmation sweeps ONLY the frozen onset layer** (`--headline-layer L_d`), not all 26 — this is
  both the correct blind discipline (test once at the frozen L_d) AND ~25× cheaper than re-sweeping
  all layers on the ~7453-item confirmation set.
- Discovery (`--eval-split bucket`, no headline-layer): full 26-layer profile + per-layer bootstrap
  CI + 5-seed SD band + `stable_onset` + BH-FDR → nominates the onset.
- Confirmation (`--eval-split confirmation --headline-layer L_d`): ΔRF(L_d) bootstrap CI (headline) +
  the symmetric corrupt patch at L_d (item-specific degradation, paired bootstrap CI-lower > 0).
- New analysis validated weight-free (dry-run v7: `bootstrap_delta_rf_profile` CI-lower 0.71 at the
  planted locus, −0.275 at L0).

Next: a quick new-code smoke (5-seed, `results/latloc_smoke2`), then the full discovery → freeze the
onset in this journal BEFORE confirmation.

---

## 2026-06-28 (cont.) · DISCOVERY running — preflight anchors + retention (blind; onset not yet seen)

Run `results/latloc_disc` (g6e.8xlarge, `i-0795a8700b87979ed`, 5-seed all-26-layer sweep on the
`is_grid_subset` discovery half). smoke2 had caught a real bug — `torch` not imported in the module-level
`_bucket_tensors`/`_letter_acc` helpers (NameError) — now fixed; the discovery confirms the fix on real
weights (eager loader OK, firewall 26==26).

**Preflight anchors (recomputed, not quoted):** intact (base-Gemma-2 decoder) blank-image MCQ = 0.476,
deleted (PG2 decoder) = 0.240, **gap = 0.236** (≥ 0.15 gate; deleted near chance). Dynamic range
present — pre-mortem worry (i) resolved.

**Retention = 81.04%** (1904 items → 389 length-buckets covering 1543; 361 unique-length singletons
dropped). Pre-mortem worry (ii) resolved — the tiny-smoke 19–34% was a small-N artifact; at scale the
same-length-bucket null retains 81% (a mild length-bias on the dropped 6th, quantified by `length_bias`).
1543 paired items is ample for the ΔRF profile + onset.

The 26-layer × 5-seed sweep over 389 buckets is the long step (~1.5–2 h). I have NOT seen the ΔRF profile
or onset (blind). When it banks I read the onset, FREEZE it here, then run confirmation at that frozen
layer ONLY. All downstream code (confirmation flow, Arm 3 `latloc_arm3.py`, figures incl. F7, result
scaffold) is built + de-risked and waiting.

---

## 2026-06-28 (cont.) · DISCOVERY ONSET FROZEN = **L16** (blind; surprising vs the prediction)

Discovery `results/latloc_disc` banked (exit=0; run `i-0795a8700b87979ed`, SHA uncommitted). On 1543
paired discovery items (5 seeds), the ΔRF profile:
- L0–2: small FDR-significant signal (~0.09–0.15), BELOW δ=0.20.
- L3–12: a dead zone (ΔRF ≈ 0, CIs include 0).
- L13–15: rising (0.078, 0.159, 0.170) — approaching but below δ.
- **L16: ΔRF = 0.419, CI [0.343, 0.504]** — the earliest layer that crosses δ AND stays ≥ δ for all
  deeper layers ⇒ **stable_onset = L16** (= L\*). step = 7.23 (descriptive). FDR-significant from L13.
- L17–25: 0.353 → 0.96 (the late ramp).

**FROZEN for confirmation: headline layer L_d = 16.** (`is_confirmation` half, `--headline-layer 16`.)

**This is the SURPRISE branch.** I predicted a late/final-layer onset (trivial readout-collapse). The
discovery nominates **L16 — mid-stack** (Gemma-2 bands: early 0–8, mid 9–17, late 18–25; L16 is upper-mid,
BELOW the late band). Mechanistic read (HELD LIGHTLY, hypothesis-to-kill): injecting the intact residual
at L≤12 is re-broken by the deleted layers; from ~L13–16 it survives ⇒ the damage that blocks
item-specific restoration sits MID-STACK (~13–16), NOT at the shared-head readout. If this survives the
sealed confirmation it is a NOVEL locus per the §6 novelty gate (mid-stack / surprisingly-not-late).

**Scrutinize HARDER (no favorite hypothesis; premature unification is the house failure):**
- It is a GRADED ramp (0.08→0.96 over L13–25), NOT a single-layer spike. "Onset L16" = the
  information-set depth (earliest stable δ-crossing), not "only L16 matters."
- **Length-bias is large:** used items mean length 805 tok, dropped (unique-length singletons) 1475 tok.
  The same-length-bucket null keeps the SHORTER questions; the result is on shorter MMLU items. Reported
  as a population limit, not smoothed over.
- The verdict is the CONFIRMATION ΔRF(L16) CI-lower on the SEALED half + the corrupt-patch directionality
  — not this discovery number. Running confirmation next.

---

## 2026-06-29 · CONFIRMATION UNBLIND (sealed half) — mixed: ΔRF confirms, corrupt-patch SATURATES

Confirmation `results/latloc_confirm2` (run `i-03ac5305131fddabc`, sealed `is_confirmation` half, 6918
paired items, retention 92.8%; the first confirmation OOM'd on a 200-item bucket → fixed by chunking the
sweep to ≤16 items + capturing only the swept layer). Tested ONLY the frozen layer L16 (blind).

**Primary readout — CONFIRMS.** ΔRF(L16) = **0.365, bootstrap 95% CI [0.331, 0.401]** → CI-lower
**0.331 > δ=0.20**. The item-specific restoration at the **mid-stack** locus L16 replicates on the
independent sealed half (discovery was 0.419; mild winner's-curse shrinkage, still far above δ). Per the
§6 novelty gate this is a **NOVEL** locus (mid-stack, not final 1–2 layers) — the SURPRISE branch, contra
my pre-registered prediction of a late/trivial readout-collapse onset.

**Corrupt-patch directionality — SATURATED (inconclusive), not a positive null.** intact_clean MCQ =
0.452; patching THIS item's deleted residual into intact at L16 → 0.231; a DIFFERENT item's →
0.233. item-specific gap = 0.0023, CI [−0.0012, 0.0060] (includes 0) → item_specific = **False**. But
this is a **floor effect**: *any* deleted residual injected at L16 collapses intact MCQ to **chance
(~0.23)**, so the correct-vs-wrong gap has no dynamic range to express item-specificity. The corruption
the deletion installs at L16 is **item-GENERIC and saturating**; the *recovery* (intact→deleted) is
**item-SPECIFIC**. The control is uninformative here, NOT evidence against the ΔRF result.

**Verdict against the FROZEN §6 rule (no post-unblind rule swap — `feedback_no_post_unblind_rule_swap`).**
H_localized = (ΔRF CI-lower > δ ✓) AND (mid-stack onset ✓) AND (corrupt-patch item-specific ✗-saturated).
The third conjunct is NOT met, so the **full pre-registered H_localized verdict is NOT formally
declared.** What IS established and confirmed: **item-specific restoration at a novel mid-stack locus
(L16)**, with the corrupt-direction control saturating (a generic-corruption signature). Both readings
are reported; the rule is not reinterpreted to force a clean H_localized.

**Mechanistic read (HYPOTHESIS-TO-KILL, held lightly):** the deletion installs a generic (item-
independent) corruption around mid-stack L16 that collapses the MCQ readout to chance; recovery requires
injecting the item-specific intact residual. "Generic corruption + specific recovery." The conditional
arms test this: Arm 2 (is the mid-stack localization weight-exploitable?), Arm 4 (is content/cloze
retained while MCQ collapses — readout-vs-content?), Arm 3 (does the erased π0 differ from this latent
case, by-analogy).

**Caveats carried forward (scrutinize, don't smooth):** (a) length-bias — the same-length-bucket null
keeps SHORTER questions (used 805 vs dropped 1475 tok); the locus is established on shorter MMLU items.
(b) graded ramp — ΔRF rises L13→25 (0.08→0.96); "onset L16" is the information-set depth, not a
single-layer spike. (c) the corrupt-patch saturation limits the directionality claim.

---

## 2026-06-29 · Arm 2 (weight-restore NULL) + Arm 4 (readout-vs-content dissociation CONFIRMED)

`results/latloc_arm2` (run `i-011b05dd80c8b3d3f`, sealed `is_confirmation` half). Combined PG2 job:
weight-restore (Arm 2) + no-patch cloze (Arm 4).

**Arm 2 — localized weight-restore: NULL.** Copying the intact (base-Gemma-2) weights for layers
S={13,14,15,16} into the deleted decoder gives MCQ acc 0.234 (RF **0.008**) — at chance, no un-forgetting
— and does **not** beat the size-matched random-layer restore null (accs [0.238,0.237,0.251,0.231,0.262],
RF mean **0.053** ± 0.052; `beats_random=False`). The mid-stack localization is therefore **functional
(activation-space), not exploitable as a small-weight surgery**. CAVEAT: splicing 4 intact layers into a
deleted (holistically fine-tuned) decoder may be partly incoherent (layer 13 receives deleted-style
upstream residuals), so this is a lower bound on weight-exploitability; the clean practical test is the
relearn-cost baseline (§3.2), left as the open practical question. This is consistent with the program's
recurring finding that ΔW is generic/distributed while function localizes.

**Arm 4 — readout-vs-content: DISSOCIATION CONFIRMED (RF-level).** MCQ intact 0.449 / deleted 0.232
(chance 0.25) → MCQ RF(deleted) = **−0.089** (collapsed to chance). CLOZE intact 0.407 / deleted 0.340 →
CLOZE RF(deleted) = **0.571** (content retained above chance). So the deletion collapses the **MCQ
readout to chance while preserving cloze content** — REPRICE-consistent, now shown on this sealed half.
NOTE: the job's banked boolean `dissociated=False` is a MIS-CALIBRATED threshold (it used raw
retention-ratios `cloze_ret 0.834` vs `2×mcq_ret`, and intact MCQ is itself low at 0.449, inflating the
MCQ ratio) — the correct, RF-level reading (MCQ RF≈0 vs cloze RF≈0.57) shows the dissociation IS present.
Flagged so the result doc reports the RF reading, not the boolean.

**Unified mechanism (hypothesis-to-kill, held lightly):** the VL fine-tuning installs a GENERIC,
SATURATING, mid-stack (~L16) corruption that **collapses the blank-image MCQ readout to chance while
preserving content (cloze RF 0.57)**; the collapse is reversible by injecting the **item-specific intact
residual at L16+** (Arm 1, functional localization) but **not** by a small weight-restore (Arm 2 null,
distributed in weights). The corrupt-direction saturates (Arm 1 corrupt-patch). This sharpens "measure is
not the mechanism": weight-space measures + weight-restore miss the activation-space functional locus.

Next: Arm 3 (π0 erased, by-analogy) for generality, then regenerate figures + finalize the result doc.

---

## 2026-06-29 · Arm 3 (π0 erased, EXPLORATORY) — latent-vs-erased distinction HOLDS (verdict-level)

`results/latloc_arm3` (run `i-05d7d771e60c61884`, π0 sha 25c379…). Gemma-1, 18-layer (firewall 18==18).
Both ceiling (base Gemma-1 decoder) and subject (π0 decoder) in the SAME base-embed swapback shell →
shared base embed+head (head-sharing matched, §3.3 confound resolved). Text-only, `is_grid_subset`
(1543 used, 81% retention). vocab-parity OK (max_id 235657 < 256000).

**Dynamic range present:** MCQ intact(base-G1) 0.422 / deleted(π0) 0.247 (chance 0.25), gap 0.175 ≥ 0.10
→ adjudicable.

**π0 ΔRF profile is decisive:** ≈ 0 (CI-lo < 0) for EVERY layer 0–16, then **0.95 ONLY at the final
layer L17**. The single δ-crossing is the trivial shared-head injection (inject the intact FINAL residual
→ intact answer). So the erased π0 has **NO non-trivial recoverability** — `within-G1 stable_onset = 17`
(its own last layer), band = **late/trivial-final-only**.

**Latent-vs-erased (TWO INDEPENDENT categorical labels — firewall: NO numeric cross-gen comparison):**
- **LATENT (Gemma-2 PG2):** onset MID-band (L16/26), ΔRF ramps from mid-stack → **non-trivial mid-stack
  recoverability**.
- **ERASED (Gemma-1 π0):** onset at its own FINAL layer only (L17/18), ΔRF≈0 elsewhere → **only trivial
  final-layer recovery**.
The labels DIFFER (mid/non-trivial vs late/trivial-only) → the distinction does NOT collapse (the §1.6
killer is not triggered). The prereg's loose conjecture "latent=late, erased=early/none" was wrong in
FORM, but the distinction holds in a cleaner, mechanistically sensible direction: **a recoverable
(latent) deletion is restorable from mid-stack; a genuine erasure is restorable only by the trivial
final-layer injection.** Reported by-analogy, verdict-level only — no Gemma-1 number/layer-index is
compared to a Gemma-2 one (16 vs 17 are NEVER differenced; F7 shows two separate per-generation panels).

**All arms in.** Headline: a CONFIRMED, NOVEL, mid-stack item-specific functional **restoration locus**
(PG2 L16); generic saturating corruption collapses the MCQ readout while content (cloze) is retained;
NOT weight-exploitable (Arm 2 null); the latent-vs-erased distinction holds by-analogy (Arm 3). Clears
predictive ∧ novel; the practical leg is a null (weight-restore) with the relearn-cost baseline UNRUN.
Next: regenerate the full figure suite (F1 title fix + F7 with π0) and finalize the result doc + grid.

---

## 2026-06-29 · CLOSEOUT — Latent-Locus executed end to end

Result doc `2026-06-28_latent_locus_result.md` complete (§11 grid filled 1:1, verdict, mission-bar
assessment, provenance). Figures F1/F3/F4/F7 generated weight-free (`results/latloc_figs*`), each tied to
a number+CI+null; F1 = the mid-stack onset profile, F4 = the corrupt-patch saturation, F7 = two
firewall-separate per-generation panels.

**What the program learned (truth gained, no kill/funnel framing):**
1. The Gemma-2 latent MMLU-MCQ deletion has a **novel mid-stack (L16) item-specific RESTORATION locus**,
   confirmed blind on the sealed half (ΔRF CI-lower 0.331 > δ) — overturning the pre-registered prediction
   of a late/trivial readout-collapse onset.
2. The corruption it installs is **generic + saturating** (corrupt-patch floor: any deleted residual →
   chance) and **collapses the MCQ readout while preserving content** (Arm 4: MCQ RF≈0, cloze RF 0.57).
3. The localization is **functional (activation), NOT weight-exploitable** (Arm 2 null; splice caveat) —
   "measure is not the mechanism," sharpened: ΔW is distributed, the function localizes mid-stack.
4. **Latent ≠ erased** by-analogy (Arm 3): latent → non-trivial mid-stack recoverability; genuine erasure
   (π0) → trivial final-layer-only.

**Honest scope / what did NOT clear the bar:** the full pre-registered §6 H_localized verdict is NOT
declared (corrupt-patch leg saturated; frozen rule not swapped). Practical leg = a null (weight-restore);
the relearn-cost baseline is UNRUN — the open practical question. Length-bias (shorter questions) and the
graded ramp (onset = information-set depth, not a single-layer spike) are stated limits.

**Process wins (a caught error is a win of the process):** the §13 dry-run + GPU smokes caught a skewed
synthetic, an over-strict check, a no-op-patch, a `torch`-scope NameError, and a confirmation OOM (→
chunking); the **step statistic was found fragile and replaced by the stable-onset adjudicator**; the
mid-stack onset was a genuine surprise that survived blind confirmation; the corrupt-patch saturation and
Arm-2 null were reported, not smoothed. Code uncommitted on `main` (`infra/pg/latloc.py`,
`infra/aws_pg/jobs/latloc_{cell,arm2,arm3,figures}.py`).
