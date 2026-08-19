# COPERNICUS W-0 + W-F review (director, 2026-08-18; result-review skill, program depth)

As-of: worktree `science/copernicus` @ ad188c15 (session-3 handoff); 45-arm roster:
21 BANKED · 6 PARKED · 16 PLANNED · 1 RUNNING (X2) · 1 UNLOCKED. Review layers: director
verification (journal + artifacts) + a different-model critic pass that fanned into
three lanes (primaries; F-tier/X1a; report/process), re-deriving every headline from S3
artifacts and job source. The program remains OPEN; this review adjudicates the banked
half. Full critic detail is summarized here; every number carries its artifact.

## 1. The gravest finding — CO-A2's verdict token has broken provenance; its science
## survives every attack

The sequence, from S3 and git (all same thresholds hash e651582…):
`copernicus_a2_score2` 20:47Z → **COVERAGE-IMPOSSIBLE**; commit c6bfe7c2 20:49Z changes
the admissibility band construction (quantile-over-3-draws → range-widened-by-width,
3.16× wider; the frozen quantile band was genuinely defective — it excluded its own
calibration seeds); `copernicus_a2_score3` 20:50Z → **MECHANISM-CLEAN**; score4 banked.
Under the frozen band, `lr:8e-5` fails admissibility by 0.26% → no ladder brackets →
the spec's own precedence returns COVERAGE-IMPOSSIBLE. The commit message names the
unrotated-arm rescue and never mentions lr:8e-5 — the arm that flipped the branch; the
journal, result doc, and report record no flip. **This is a post-unblind scoring-rule
change on the confirmatory primary.** Under the no-rule-swap contract the token cannot
stand alone: the verdict of record becomes BOTH readings — COVERAGE-IMPOSSIBLE under
the frozen band; MECHANISM-CLEAN under the repaired band, repair disclosed post-hoc.

**And the substance is strong — the critic's most important clearance.** All 27
non-hadamard runs sit at S_net ∈ [−3.89, −3.32]; hadamard at −0.15…+0.12. The "above
the prediction interval" call holds under leave-one-arm-out on all six arms, under all
8 arms pooled, and under the noise-ladder extrapolation; the only failing construction
fails for lack of leverage. Strongest of all: the A2n rows the frozen gates discarded —
`noise:1.7e-1`'s three seeds STRADDLE hadamard's ppl (20.68/20.87/20.90 vs 20.64) with
ZERO release (S_net −3.66 to −3.70) on an independent dose mechanism. The cleanest
refutation of the degradation confound in the corpus sits in rows labeled "context that
cannot be scored." Also struck: the "slope −0.0433, opposite sign" journal sentence —
p=0.66, and the path-delivery slope has the opposite sign (p=0.47); selective quotation
of noise. Also corrected: the "INDEPENDENT REPLICATION" a2ext arms are a bitwise
determinism check, not a replication. Verified clean in A2: the release signature S
(median-of-seven construction exact), the real prediction interval (leverage term
present), the exact permutation, the v̂ positive control failing hard on hadamard, and
the blind (expectations 19:27Z vs artifact 19:31Z; the §11 row records a PARTIAL hit —
one ladder delivered, two were predicted).

**Asymmetry recorded plainly:** the band was repaired post-hoc where repair rescued the
primary, and held rigid at a 0.0013 miss where relaxing would have completed the noise
ladder. Neither action was wrong in isolation; together they are the pattern the
no-rule-swap rule exists to prevent. Fix is queue item 96 (free — no new compute).

## 2. CO-A1r — AMBIGUOUS was near-forced by three instrument defects (mine)

(a) §A1.1's precision bound is ABSOLUTE (0.10 nats) across cells spanning 0.87–22.6
nats — it invalidates cells BECAUSE their effects are large (topenergy at k=128:
half-width 4.9% relative), driving decisive k from 128 to 4; (b) at k=4 the
core-topenergy overlap is 0.479 (monotone in k: 0.230 at 128 → 0.549 at 2), tripping
c*; (c) the fallback's SINK-SPECIFIC leg was unpassable before the run (needs an exit
> m_sup=0.097 from a cell whose entire magnitude is 0.036) and TRAFFIC hits the unnamed
below-band state — so the empty branch set was near-deterministic. Additionally the
stage-2 cells were pinned at k=128 (one of them MEASUREMENT-INVALID by its own sanity
flag) inside a k=4 adjudication — honestly banked (`stage2_matches_decisive_k: false`)
but presented in the journal table as "at k=4". The run-1 VOID handling (seed-collision
diagnosis, empirical exchangeability check, no retro-scoring) is exemplary and stands.
**The arm's real science is the tension the token hides:** core⊖topenergy at k=8 fires
above its matched band (+0.309 one-sided lower, twice-replicated across disjoint
windows) while the same object at k=128 sits BELOW its band (−0.045). The non-topenergy
part of the core is load-bearing at width 8 and less-than-random at width 128. That
k-profile is the item-27 successor object. Fix: item 98 (v0.9 instrument).

## 3. The boundary tier — UNADJUDICATED, on the SHACKLETON-V4 confound class

- **B2/B4 (the shadow MATCH):** the "spectrum-preserving rotation twin" computes the
  spectrum and never uses it — V·R with R Haar IS Haar; the unit test asserts the
  degeneracy; §6.3's second null is unimplementable as written (spec defect, mine).
  Both operands are minimum-magnitude selections in one frame, and simulated
  per-coordinate scale heterogeneity ALONE reproduces up to 56× chance where B2 shows
  14.5×; γ-folding (a pure diagonal rescale) moves the statistic by 54 band-widths.
  Verdicts B2/B4 → UNADJUDICATED pending the energy-matched null (item 97).
- **B4 is B2's unfolded cell under another name:** PaliGemma ties lm_head to
  embed_tokens — sigma_min/max/condition/shape bit-identical. One subspace, two names
  (the f_perp class). §3's stated B4 object was not delivered (projector absent,
  disclosed).
- **B6 (newborn tissue): double-voided.** The step-0 frame of a 0-token checkpoint is
  Haar by rotational invariance — "CHANGED" was structurally certain, the registered
  prediction unreachable; and the job applies the Gemma 1+w γ offset to OLMo-2's
  standard gain, contaminating the map and the self-band. Verdict → VOID-INSTRUMENT;
  also the one real ledger-token mismatch (artifact says CHANGED; ledger says
  REFUTER-FIRED — the report's checker skipped exactly this row).
- **B1: the contamination question is UNANSWERED, not answered-negative.** The planted
  positive control was calibrated on trace share (plant moved cos² by 0.5%; a carrier
  actually at the observed effect size WOULD have been caught — the 26.9× shortfall
  measures the plant, not the detector). Instrument (i) is untested; the (iii)
  half-split (44.2× Haar, correctly calibrated Haar band) inherits the magnitude-null
  class. The self-catch (`job_verdict_line_would_have_said`) is the discipline working.

## 4. F-tier and X1a

- **F5 → UNDERPOWERED, not REFUTER-FIRED:** the bootstrap CI [−0.134, +0.134] IS the
  shuffle band [−0.126, +0.130]; n_models=2; and the frozen x-axis (unnormalized
  ‖ΔW‖_F pooled across types) is 88.6% a matrix-size indicator — the "counter-signal"
  collapses under within-(model,type) stratification; pooled ρ +0.002 vs
  within-standardized −0.162 (Simpson). The estimand needs re-freezing (item 100).
- **F6:** verdict flips with an unfrozen ridge alpha (α∈{1,30} spans WORSE-THAN-MEAN →
  positive); WORSE-THAN-MEAN is an unfrozen token patching a one-sided frozen rule
  (which, read literally, would have banked BEATS on a model that actively hurts —
  disclosed in the journal, invisible in the machine layer). Methodology otherwise
  clean (unit-level LOO and bootstrap); the honest reading: 11 features on 24 units
  overfit — narrower than the token suggests.
- **F10:** the enrichment divides an overlap coefficient by a JACCARD chance —
  published 46–225× corrects to ~17–69×; the ordering is a spike-count artifact in
  BOTH directions (raw fraction rises with count, enrichment falls); Qwen's 225× rests
  on 22 spikes with 21/36 pairs undefined; UNLOCK-VERIFIED is an unconditional literal
  (cannot-fail) verifying determinism, not the estimand. BUT the critic's free
  cross-base control STRENGTHENS the qualitative claim: unrelated same-width models
  share ZERO spike coordinates (0.0×/0.5× chance) — base-specific verticality is real;
  only the magnitude and ordering were wrong.
- **X1a:** filters genuinely enforced (adapter flags real, 500/500 key matching
  strict), but 331 survivors = 126 owners (observabot 41; checkpoint-siblings uncapped)
  and merged-LoRA rank traps are unscreenable at metadata tier; X1b must not run on
  this roster as-is (item 101). The same executor fixed exactly this in X2 the same day.

## 5. Process layer (ten confirmed defects, one root cause)

`copernicus_report.py`'s six-filename allowlist (W-0 era) → summary block banked=6 vs
21 in its own rows; ledger_disagreements=[] as a false negative (it skipped the one row
that disagrees, B6); rederive.py's hardcoded 9-arm dict → "8/8 verdict-bearing agree"
is 100%-by-construction (denominator = whatever was registered) and B2/B4/B6 are
verified by NOTHING; rederive_a2 reads the scorer's stored booleans — structurally
blind to the §1 band flip; superseded registry 4 entries vs ≥11 actual; BH-FDR defined,
never called; F5/F6 verdicts in free text with "-" columns; F9/X2 rows break the
prefix convention; figures missing for A1r/A2n (A2n's v̂-degradation ladder is its
whole finding); board self-contradictions; `copernicus_stamp.py` reproduces the
"tudies/" leading-character strip (item 85(a) recurred in a NEW program — the fix was
applied to MERCATOR's generator, not to the pattern). THE BLIND ITSELF HOLDS everywhere
checked: per-arm expectations on S3 hours ahead of contrasts (B1: 6h49m), freeze-commit
grid rows 7–8h ahead for F5/F6.

## 6. Scorecard

Died or demoted this review: A2's clean token (→ both-readings + robustness annex; the
FINDING survives), the boundary tier's MATCH (→ unadjudicated pending matched nulls),
B6 (→ VOID twice over), F5's null (→ underpowered), F10's magnitudes, X1b's roster.
Survived attack: A2's substance (finding-level), M4, F1, A1r's small-k residual (the
one twice-replicated positive), B1's half-split number, the blind protocol, run-1's
twin-gate catch. **My own errors:** (1) I celebrated "the shadow account SURVIVES" to
the director channel from the journal without asking the magnitude-null question my own
SHACKLETON review had minted THE SAME DAY (item 91's standing rule applied to B2/B4
verbatim and I did not run it); (2) v0.8's A1r precision bound, the unnamed below-band
TRAFFIC state, the unimplementable rotation twin, and the missing session charter are
all spec defects of mine that cost this program its two primary tokens; (3) I relayed
"MECHANISM-CLEAN" as a landed verdict in two summaries before its provenance was
audited. The three-layer process caught all of it before anything traveled outside the
program — which is the system working, and late.

## 7. Dispositions

Queue items 96–102 (appended 2026-08-18, both worktrees): 96 A2 dual-reading re-score +
A2n row promotion (free); 97 the profile-matched-null CPU job over B2/B4/B1(iii)/F10
(machinery in-tree: `conserved_core_probes.energy_matched_subspace`, verified
two-directional); 98 A1r v0.9 instrument (relative precision, k-matched stage-2, the
below-band branch, the k-profile object); 99 B1 plant re-calibration + B6 re-run
(correct γ, reachable prediction, mid-training frames) + B4 re-charter; 100 F-tier
relabels (F5 UNDERPOWERED + stratified estimand; F6 alpha-disclosure; F10 corrected
band + banked cross-base control); 101 X1a owner-dedup before X1b; 102 the process
pack (report discovery by convention; rederive from raw; auto-superseded; frozen-token
enforcement; stamp.py fix; expectations+gates+register mandatory per verdict-bearing
job; scoring-construction changes auto-bank both readings). Memory updated. The
executor session receives this review + items via the user relay; nothing here edits
its worktree.
