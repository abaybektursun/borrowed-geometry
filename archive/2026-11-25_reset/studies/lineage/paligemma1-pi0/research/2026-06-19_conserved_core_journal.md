# conserved-core — live research journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Lab notebook for `2026-06-19_conserved_core_prereg.md` (Tier 1 = name what `U_unt` computes).
Append at every milestone; never backfill. Each entry: `date · what changed · why · what's now open`.
Predictions for the §11 grid are logged **before** the confirmation contrast unblinds (a contemporaneous
prediction is the blind-analysis provenance + anti-HARK guard).

---

## 2026-06-19 — substrate resolved + reuse ledger verified (pre-freeze)

**What changed.**
- Merged `science/invariant-core-func @ 197daf9` into `science/conserved-core` → worktree HEAD `a091845`.
  This satisfies spec §13 **gate 2** (substrate dependency): the FUNC harness
  (`infra/aws_pg/jobs/invariant_core_func.py`, 711 lines), its test template
  (`infra/aws_pg/tests/test_invariant_core_func.py`), the figures module, and the cached result JSON
  (`results/invcore_func/invariant_core_func.json`) now live in the impl worktree. Clean merge
  (invfunc only ADDs files; no conflict with main). Chose merge-into-feature-branch over
  merge-FUNC-to-main: more contained, no main/PR decision required, harness fully available.
- Verified the §13 reuse ledger **line-by-line against the merged tree** (recompute-don't-transcribe,
  principle #13). All REUSED functions present with the cited signatures: `_consensus_gram_qproj`,
  `_bottom_eigvecs`, `_InputProject`, `_InputCapture`, `_paired_contrast_ci`, `_load_full_pg1`,
  `_decoder_layers`, `_ppl_blankimg`, `_locate_text_block`, `_random_subspace`,
  `_base_top_sigma`/`_base_bottom_sigma`, `_load_decoder`/`_decoder_matrices`/`_ftype`/`_delete_cache`
  (invariant_core.py), `text_eval.{mmlu_blankimg, _q_block, mmlu_cloze, mmlu_choice_logits, MMLU_REPO}`,
  `entities.resolve_submodule_paths`. FUNC result JSON reproduces the spec anchors EXACTLY: base
  blank-image wikitext **ppl = 22.4258**, `U_unt` k=128 ablation **Δppl = +49.14**, base blank-image
  MMLU 22.81 (at chance, no dynamic range — confirms ppl is the graded axis, MMLU the sanity floor).

**Three reuse-ledger corrections (caught at gate 2; the gate did its job):**
1. **`U_unt` eigenvectors are NOT cached.** `band_info` holds only `{layer, k, eig_min, eig_max}` (54
   rows = 18L × 3k). The eigenvectors are rebuilt in-run from `_consensus_gram_qproj` over the 24
   PG1 fine-tunes (24 decoder loads + delete-cache). ⇒ My job must rebuild `U_unt`; the 24-ft Gram is
   the cost driver. **Compute budget revised up: ~2–4 GPU-h** (the FUNC full-run cost), not the
   spec §12 "1.5–2 GPU-h (cached weights)". Design consequence: build `U_unt` ONCE per process, then
   run preflight gate + all probe arms in the same forward pass — no re-download. (Optional later
   optimization: persist `U_unt` to S3 so per-layer-isolate reruns skip the rebuild.)
2. **PCR per-item banks live in S3, not the worktree.** Spec §13 names
   `policy_content_readout_banks.json` (per-arm `per_item_hash` / `mcq_per_item` / `cloze_per_item`,
   written by the PCR job at line 479). It exists but only the *summary* JSONs
   (`policy_content_readout.json`, `..._baseembed.json`) were copied into `research/`. ⇒ Tier 2 needs
   an **S3 fetch** of the banks file (control-plane, ~0 GPU). PCR pairing is "by POSITION
   (sorted-subject, row)", so subjects re-derive by replaying `mmlu_cloze`'s `sorted(by_subj)` order
   — exactly as spec §2/§13 specify.
3. **sklearn is not installed locally.** ⇒ Implement the function-probes in **pure numpy** (ridge
   closed-form for position-R²; regularized least-squares linear classifier for induction-F1) so the
   weight-free dry-run runs on the laptop and the GPU job shares identical probe code. No new dep.

**Probe-eval design decision (locked before freeze).** For the necessity (causal) readout, the
position/induction probe is **trained once on the no-ablation (baseline) forward** (discovery tokens),
then **evaluated on each arm's ablated activations** (confirmation tokens, same windows/token order →
paired). Degradation(arm) = metric(baseline) − metric(arm); contrast = Degradation(`U_unt`) −
Degradation(matched-random); dose-response over k∈{8,32,128}. This is the standard ablation-probe
paradigm and avoids the refit-recovers-redundancy false-negative. A cheap **encoding complement**
(exploratory): decode the function from the `U_unt`-projection `QQᵀx` of baseline activations vs a
matched-random projection — directly reads what `U_unt` *holds* (same forward, free).

**Open.**
- The **RoPE-position threat** (§8) is real: RoPE rotates q/k *after* q_proj, so token position lives
  in the residual only implicitly → the linear position-R² probe may be low-power even if `U_unt` is
  positional. Mitigation per §8: the synthetic explicit-position task is the backstop; H_pos can be
  supported by (R²-null small) ∧ (synthetic Δacc large). Must verify dynamic range at preflight.
- Synthetic-task base-accuracy risk: PG1 (a captioner) may be at floor on explicit-position retrieval
  → uninterpretable. The repeat-3 copy (induction) task is safer (induction is universal). Ceiling/
  floor check is a preflight gate; flag low-power, do not relabel.
- Implement: NEW per-token activation capture (post-`_InputProject`, ordering-aware) + attention-prob
  capture for sink-mass; the two synthetic corpora + scorers; the k-only/q-only projection variant;
  `conserved_core.py` orchestration; the weight-free unit tests (gate 1).

## 2026-06-19 — implemented Tier 1 + gate 1 GREEN

**What changed.**
- Wrote the pure probe core `infra/pg/conserved_core_probes.py` (numpy-only: ridge position-probe,
  LS induction-classifier, R²/F1, induction/position labels, salted disc/conf split, block-bootstrap
  contrast, the two synthetic corpora) and the GPU job `infra/aws_pg/jobs/conserved_core.py`
  (rebuild U_unt via FUNC's `_consensus_gram_qproj`; `_TokenCapture` for per-token q/k input captured
  AFTER `_InputProject` ablates — registration order enforced; `_InputProjectSided` for k-only/q-only;
  `_probe_forward` mirrors `_ppl_blankimg`'s windowing EXACTLY so the 22.43/+49.1 ppl gate validates
  my forward path; sink-mass from `output_attentions`; `_synth_acc`; the `_verdict` naming rule).
- **Gate 1 (§13 weight-free dry-run) GREEN:** 21/21 pure-logic tests pass on the laptop (0.9s),
  incl. planted position-R²>0.95 (shuffle→<0.1), planted induction-F1>0.9 (shuffle→<0.7), the paired
  block-bootstrap brackets a planted positive contrast & straddles 0 when exchangeable, the sided
  projector removes the band on the chosen side only, and **every branch of the frozen `_verdict`
  rule** (H_pos/H_indu/H_sink/H_compound/H_other/INSTRUMENT_BROKEN + the construct-validity VOID guard
  + the random-band-disagreement block). FUNC harness tests still 13/13 (merge intact).

**Probe-eval = baseline-trained, arm-evaluated (locked).** Probe trained ONCE on baseline DISCOVERY
tokens; evaluated on each arm's ablated activations over the SAME sealed CONFIRMATION tokens (paired).
contrast = metric(matched-random) − metric(U_unt) (= degradation(U_unt) − degradation(random); the
shared baseline cancels). Positive ⇒ U_unt-ablation degrades the probe MORE than random-ablation.

**Key threat flagged for review — the energy confound.** FUNC showed `U_unt` holds ≥2× a
random k-subspace's *activation energy*. So ablating `U_unt` removes more variance than random ⇒ a
baseline-trained probe could degrade more under `U_unt`-ablation for ALL probes, generically, not
function-specifically. The control is the **single-dominant** verdict rule (a pure energy effect
degrades all three probes ∝ energy; a function-specific effect degrades ONE). If all three clear →
H_compound (cautious, not a function claim). This is the load-bearing interpretive guard; adversarial
review must confirm it holds (and that the bottom-σ low-energy null is the right second control).

**Open.** Adversarial code/design review (hook ordering, contrast sign, output_attentions/sink for
blank-image PaliGemma, ppl-gate windowing match, the energy confound) → fix → GPU smoke (gate 3:
construct validity + synthetic ceiling on real weights) → freeze → full MDE.

## 2026-06-19 — adversarial review: 3 blockers + 10 majors → revising spec §6 + impl (pre-freeze)

A 6-dimension adversarial review (background workflow) **confirmed the load-bearing risk and found the
spec's own §6 under-implemented.** A caught error is a win of the process; reporting in full:

**Blockers (science-wrong if unaddressed):**
1. **Energy confound NOT controlled** (the one I flagged). FUNC artifact: at k=128 `U_unt` holds
   **27.6%** of the q/k-input activation energy vs a random k-subspace's **6.2%** (4.4×; +49.1 vs +2.1
   ppl, 23.8×). So ablating `U_unt` strips ~4–5× the variance a baseline-trained probe reads — for
   EVERY probe, generically. The single-dominant rule vs a *k-matched* random null conflates "X is the
   function" with "X is the most energy-sensitive probe." **Bottom-σ is ALSO low-energy → not a fix.**
   The spec's θ_X (95th-pct of *k-matched* random contrast) is itself insufficient AND was dropped from
   the executable verdict. → **Fix: add an ENERGY-MATCHED null** (a random subspace whose captured
   activation-energy fraction matches `U_unt`'s at each (L,k), built from the activation-Gram eigenbasis);
   the binding contrast is `U_unt` − energy-matched. Name only if `U_unt` beats the *energy-matched* null.
2. **Synthetic readout same confound** + single random draw + no CI + never adjudicates pos-vs-indu.
   → run synthetic under the energy-matched null too; paired item-bootstrap CI on the contrast; make the
   opposite-prediction an explicit verdict gate.
3. **Sink = key position 0 = first IMAGE patch, not BOS.** H_sink is mass-to-BOS. PaliGemma seq is
   `[256 image][BOS][text][\n]` → BOS at the position right before the located text block (`pos-1`).
   → sink = attention to `pos-1` (BOS); also bank image-prefix mass as a separate readout.

**Majors folded in:** monotone-in-k never checked (restore as a §6 conjunct); ppl arm-Δ subtracts a
full-window base from a confirmation-only arm (population mismatch) → use a confirmation-subset base;
the +49.1 INSTRUMENT_BROKEN replication gate defined but never enforced → assert it; §6 four-conjunct
naming (θ_X ∧ monotone ∧ synthetic-collapse) not implemented → implement; BH-FDR across the probe family
(§7) absent → apply `_bh_adjust`; sink one-sided → two-sided (disrupted routing can raise OR lower mass);
k-only arm captured q_proj while ablating k_proj → capture the ABLATED side (q_proj input == k_proj input
at baseline, so the same baseline-trained probe transfers); §8 floor gates logged not enforced → gate;
H_generic mislabeled H_other → distinguish via raw degradation-vs-baseline banking; remove dead
`base_conf_blocks`; strengthen the pairing assert (carry window text).

**Decision (allowed — spec NOT frozen):** revise §5/§6/§10/§11 to make the **energy-matched null the
primary control** and the naming rule the four-conjunct §6 rule, then bring the impl to match, re-run
gate 1, re-review the energy-matched core, then smoke → freeze → full. This is a pre-freeze refinement
driven by a validity finding, not a post-unblind rule swap (nothing is unblinded).

## 2026-06-19 — v2 (energy-matched) implemented; gate 1 re-GREEN; spec updated → launching smoke

**What changed.** Rewrote the job + pure core to the energy-matched design and fixed every real review
finding: **energy-matched null** (`energy_matched_subspace` = random k-subspace of the activation-Gram
top-eigenvector span, removed-energy fraction matched to `U_unt`'s per (L,k); the binding contrast is the
energy-controlled excess; θ_X = ematch-vs-ematch 95th pct on discovery); **BOS sink** (attention to
`pos-1`, the BOS before the located text block — not image-patch-0; image-prefix mass banked separately);
**two-sided sink**; **ablated-side capture** (`_TokenCapture(capture_proj)` — k-only captures k_proj,
which == q_proj input at baseline so the baseline probe transfers); **conf-base ppl + enforced +49.1
replication assert** (arms run over ALL windows → FUNC population for Δppl, conf subset → headline,
disc → θ); **four-conjunct §6 verdict** (excess-CI ∧ θ_X ∧ monotone-k ∧ synthetic-collapse) + construct-
validity + §8 sink-floor + **BH-FDR**; **synthetic contrast CI** (`synth_contrast_bootstrap`) + the
opposite-prediction gate (H_pos needs posq collapse; H_indu needs copy collapse); **H_generic vs H_other**
distinction (core-live banking). Spec §0/§2/§5/§6/§8/§10/§11/§12/§13 updated to match.
- **Gate 1 re-GREEN:** 43/43 (30 conserved-core v2 + 13 FUNC). The frozen four-conjunct verdict is tested
  on every branch incl. each gate's veto (θ, monotone, synthetic, construct-validity, sink-floor, BH).
**Open.** GPU smoke (gate 3) is the empirical validator the review couldn't be: does energy-matching hit
~e_unt on the REAL activation Gram? does `output_attentions`/BOS-sink wire? do the synthetic tasks have
baseline dynamic range? is baseline pos-R² high or RoPE-suppressed (→ lean on synthetic, §8)? Launching now.

## 2026-06-19 — GPU smoke (gate 3) PASSED wiring; two pre-freeze instrument findings → fixed

Smoke `i-0e25a06875cd7cbb5` ran end-to-end, **exit 0, self-terminated** (3-ft U_unt ⇒ science null;
plumbing only). **All wiring + the load-bearing control validated:**
- **Energy-matching works on the REAL activation Gram:** L9 k32 `e_unt=0.391`, the 3 energy-matched draws
  hit `[0.373, 0.396, 0.365]` — within ~0.03. The energy-confound control is empirically real.
- `output_attentions`/BOS-sink wired: `sink_BOS=0.194` (BOS *is* the sink; image-patch-0 fix vindicated).
- Probes construct-valid: `pos-R²=0.781` (shuf −0.518), `indu-F1=0.805` (shuf 0.577) — clean≫shuffle.
  **Position is strongly linearly decodable** from the q/k residual; the RoPE worry is NOT fatal.
- ABL arms + ppl gate (`dppl U_unt > em > rand`, TOPσ valid), θ, monotone, synthetic CIs, k/q-only sided
  arms, BH-FDR, four-conjunct verdict → a valid label. Base ppl ≈ 21 (24-window subset of FUNC's 120).

**Two instrument findings (fixed pre-freeze — both downstream pure logic, dry-run-covered, NOT a wiring
change, so re-validated by a quick re-smoke not a redesign):**
1. **Position-R² craters to ≈ −6 under ablation** (R² is unbounded-below + distribution-shift-sensitive;
   the baseline-trained probe on heavily-ablated activations extrapolates wildly). → switched the position
   metric to **bounded, shift-invariant Pearson correlation** (`corr_score`): drops only when the ablation
   destroys the position SIGNAL, not when it merely shifts the activation distribution. F1/sink already bounded.
2. **posq synthetic at floor (0.000)** — PG1 (a captioner) cannot do zero-shot symbolic position retrieval.
   → the synthetic conjunct is **WAIVED when a task lacks baseline dynamic range** (flagged low-power), per
   §8's backstop logic; naming then rests on the energy-matched probe excess + θ + monotone + construct-
   validity + BH. The working **copy** task (0.979) still adjudicates the induction side.
- Also **banked raw per-arm point metrics** (base/U_unt/em/rand/bots) — the review's robustness-reporting
  major: the result doc shows per-probe degradation magnitudes side-by-side (an energy-only hit is uniform).
- **Gate 1 re-GREEN: 49/49** (incl. corr bounded/shift-invariant + the synthetic-waiver verdict branch).
**Open.** Re-smoke validates the corr path on real weights → then FREEZE (commit + tag) → full MDE (24 ft).

## 2026-06-19 — FROZEN @ 21ec9df; full MDE + Tier-2 launched

All three §13 gates green → **prereg frozen at commit `21ec9df`** (status line + §13 updated; §6 rule + §11
grid locked). The re-smoke confirmed the corr path: `pos-corr=0.886`(shuf −0.026), `pos_ex` bounded
(+0.098 k8 → +0.200 k32, monotone, CI excludes 0, > θ), synthetic CIs bounded, verdict runs, exit-0.

**PRE-UNBLIND PREDICTIONS (logged before the confirmation contrast — §9.0 anti-HARK).** With baseline
pos-corr 0.886 (position strongly linearly present in the q/k residual) and BOS-sink 0.194, and given FUNC
showed `U_unt` is a low-σ *input* subspace 24 fine-tunes route around: my prior is **H_pos or H_compound
(pos+sink)** more likely than H_indu — addressing (position/BOS-routing) is the kind of task-invariant
machinery every fine-tune needs and none rewrites, whereas induction-copy is more content-coupled. But the
energy confound is severe (`U_unt` removes ~28-39% activation energy), so I assign real mass to **H_generic**
(nothing beats the energy-matched null) — that would be the honest null and is a publishable boundary too.
Least expected: H_indu alone. The synthetic posq is waived (floor), so H_pos rests on the energy-matched
pos-corr excess; H_indu (if it appears) is corroborated by the working copy task. *Whatever lands is reported.*

**Launched:** full Tier-1 MDE (`results/conserved_core`, 24 ft, k=8,32,128, 120 windows, ~2-4 GPU-h,
self-gating on base-ppl 22.43 + the +49.1 replication assert + top-σ poscontrol); Tier-2 per-subject CPU
re-analysis (`results/policy_subject_structure`, r7i, ~10 min). Banks already reproduce PCR exactly.

## 2026-06-19 — Tier-2 = UNIFORM; Deliverable D written; Tier-1 full run executing

- **Tier 2 DONE → UNIFORM erasure.** Subject re-derivation aligned to the banks **14042/14042** (fail-loud
  gate). π0 ρ(per-subject cloze−floor gap, spatial proxy)=**+0.230** CI[−0.006,+0.367] (CI grazes 0 — a
  non-significant hint that spatial/embodied subjects retain marginally more); π0.5 **+0.005** [−0.166,+0.196]
  (flat). The deployed-policy content deletion is **not structured** by the physical-vs-abstract axis —
  the honestly-null companion to PCR's uniform floor. F3 rendered; result-doc Tier-2 filled. *Exploratory.*
- **Deliverable D written** (cite-verified): GATE3 (out-of-span side-adapter NO-WIN, in-span recovers best)
  ↔ W15 (`f_perp(install)=0.81` out-of-span) reconcile as **different objects** — W15 = install-GRADIENT
  diagnostic, GATE3 = frozen-adapter recovery design; the out-of-span diagnostic does NOT yield a practical
  out-of-span adapter edge; both agree cheap in-span manipulation is insufficient (reinforce
  cheap-backbone-reuse-DEAD). Firewall held (PG2/Gemma-2, no number crosses to PG1).
- **Tier-1 full run** launched after a transient AWS G/P capacity crunch (4 failed launch attempts, $0 — no
  instance ran; a backoff-retry loop landed it on g6e.8xlarge `i-00c6009a751e850a4`). Executing now; the
  24-ft U_unt rebuild dominates the first ~1.5h (silent), then the self-gating preflight (base-ppl 22.43 →
  +49.1 replication assert) → the energy-controlled contrast → verdict. Persistent Monitor + pg-watch armed.
  **Awaiting unblind** — the §11 grid fills whatever lands; predictions are logged above.

## 2026-06-19 — UNBLIND. Frozen verdict H_generic (a FALSE NEGATIVE); evidence = strong H_pos

Full run done (exit-0, self-term). Wiring perfect: base ppl **22.4258** = FUNC exactly; `U_unt` k=128
**Δppl +49.14** = FUNC exactly (replication gate); random +2.09 ≈ FUNC +2.1; top-σ +3651 (poscontrol valid).

**Frozen verdict (§6 rule, reported faithfully): `H_generic`.** Raw metrics at L9 k=128 (base / U_unt / em):
- **position-corr 0.933 → 0.096 → 0.804** — excess +0.708 [.677,.739], θ=0.043, CI excl 0, BH-sig, construct
  ok, synthetic waived (posq floor). **The only failed conjunct: strict monotone** (ks=[0.638,0.752,0.708]).
- induction-F1 0.841 → **0.754** → 0.291 — excess −0.462 (NEGATIVE): the energy-matched null destroys
  induction, `U_unt` does NOT → induction is **not** the conserved function. (copy *task* +0.125 mild; the
  residual F1 probe is decisive and OPPOSITE-signed.)
- BOS-sink 0.190 → **0.641** → 0.022 — `U_unt`-ablation **collapses attention onto BOS**; em moves it away.
  excess −0.619, CI excl 0, BH-sig; failed conjunct: strict monotone only.

**Why H_generic is a FALSE NEGATIVE (no-rule-swap: report the rule + both readings).** The verdict's basis
("energy/variance effect, not a function") is contradicted by its own data: the energy-matched null removes
the SAME energy (0.46) and costs MORE ppl (+260 vs +49) yet **leaves position intact (0.804)** while `U_unt`
craters it (0.096). The degradation is decisively position-SPECIFIC, not energy. The frozen rule returned
H_generic ONLY because the **strict point-estimate monotone conjunct** failed on a tiny k32→k128 dip
(0.752→0.708, both ≫ θ) — almost certainly because at k=128 the energy-matched null becomes so destructive
(+260 ppl) it slightly narrows the gap, not because the position effect weakens.

**Honest reading: `U_unt` computes POSITIONAL ADDRESSING** — ablating it (a) destroys linear position-
decodability (0.93→0.10 vs em 0.80) and (b) collapses attention onto the BOS sink (0.19→0.64 vs em 0.02);
pos+sink are almost certainly ONE function (positional addressing), two readouts. Induction explicitly
excluded. Sided: both q & k carry position (k-dominant for ppl: +30.6 vs +4.3). **Verdict STANDS as frozen
(H_generic); the interpretation is reported alongside it, monotone conjunct flagged as cause.** → critic next.

## 2026-06-19 — RESULT-CRITIC folded (1 fatal + 6 major). H_pos SURVIVES; 4 corrections (a process win)

5-dimension adversarial critic. The **energy-controlled position localization SURVIVES decisively** — em
(0.46 energy, +260 ppl) AND random (low energy) both spare position while `U_unt` craters it (excess +0.71,
**16× θ**, BH-sig); the energy/variance explanation is dead. But the critic caught real errors — folding all:

1. **FATAL (struck): my "em becomes too destructive at k128 → narrows the gap" explanation is FALSE per
   the JSON.** Decomposition: the dip Δexcess=−0.044 = Δem_raw(+0.030) − Δunt_raw(+0.074) — driven by
   `U_unt`'s OWN raw position RISING (0.022→0.096, partial recovery), NOT by em (em_raw RISES at k128 =
   LESS destructive). PPL-energy and the position readout decouple. **Replaced with the artifact-true read:
   the k128 dip is within sampling noise (k32 CI [.725,.783] and k128 CI [.677,.739] OVERLAP) and reflects
   SATURATION — position is already floored by k32 (unt_raw 0.022), so dims 33–128 can't degrade further;
   L4/L13 are monotone-increasing.** The reading is *stronger* without the false mechanism. (A
   narrative-ahead-of-data error of exactly the kind CLAUDE.md flags — caught + corrected, reported in full.)
2. **MAJOR (downgraded): "pos+sink = ONE coupled function" was premature unification (the house failure
   mode).** The sided arms DISSOCIATE: sink is ~2× key-loaded (k −0.43 vs q −0.21) while position is
   symmetric (k 0.75 vs q 0.64). → "pos and sink are both key-side-loaded and co-move, but whether one
   mechanism or two co-located ones is NOT resolved." Causal ordering (pos-loss→sink vs reverse) is a
   hypothesis-to-kill; the cheap cached-weights test = clamp BOS mass post-ablation, re-read position.
3. **MAJOR (disclosed): the induction evidence is internally CONTRADICTORY.** Wikitext induction-F1 says
   `U_unt` does NOT carry induction (excess −0.462, em destroys it more); but the synthetic COPY task says
   `U_unt` DOES destroy copy past em (+0.125, CI excludes 0) — copy is the canonical induction readout. My
   "positional addressing, full stop" cherry-picked the wikitext null. → reframe "`U_unt` carries a
   positional/addressing component em does not"; disclose the copy hit; an induction/copy-routing
   contribution is NOT excluded. (posq synthetic was waived → the pre-registered pos-vs-copy
   opposite-prediction discriminator is GONE; H_pos rests on the wikitext probe alone, RoPE-implicit confound noted.)
4. **MAJOR (scope): DIAGNOSTIC-ONLY.** No transfer/intervention arm → fails the *practical* leg of
   predictive∧novel∧practical (`project_success_criteria`). → labeled a **hypothesis-to-kill with a
   diagnostic basis**, not a claimed program-bar win. Practical leg needs an intervention (transplant/freeze
   `U_unt` during FT → faster re-acquisition of a position task; or steer along `U_unt`).
5. **MINORS:** em is not positionally *inert* (~14% of position vs `U_unt`'s ~90% — say "largely preserved",
   not "intact"); sink is a DIRECTION result (`U_unt` uniquely routes mass ONTO BOS; every other arm incl.
   em routes it OFF), not a calibrated magnitude (em near 0 floor inflates |excess|); the frozen
   `verdict.basis` string ("energy effect") is the §6 template and MISDESCRIBES the true trigger
   (strict-monotone only) — corrected in the result doc, frozen label H_generic untouched; monotone-conjunct
   brittleness (flips on a within-CI dip over 3 doses) flagged as a next-prereg process improvement.

**Robust headline (post-critic): `U_unt` preferentially carries POSITION/ADDRESSING — an energy-controlled
double-dissociation (ablating it destroys position-decodability + uniquely routes attention onto the BOS
sink, while an equal-energy/higher-ppl null spares both).** The precise label (position vs co-located
copy-routing) is under-determined; the result is diagnostic-only. Frozen verdict H_generic stands (monotone
technicality). → regenerate result doc + index with the corrected framing; figures unchanged (verdict not flipped).
