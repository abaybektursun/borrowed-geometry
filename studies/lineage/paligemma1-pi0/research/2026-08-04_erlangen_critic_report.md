# ERLANGEN — adversarial critic report (different model, mandatory §9-10 pass)

> **Provenance.** Dispatched by the director session on 2026-08-04 after the executor disclosed the
> critic substitution; run by a different model with S3 artifact access (initially denied on the
> default profile — works under `AWS_PROFILE=fuelos`, account 769063704696), so this is a **full
> artifact audit**, not construction-only. Every number below was recomputed from banked JSON/NPZ.
> Committed verbatim BEFORE any fold edit so fold work cites stable finding numbers.
> Fold instructions: findings 1–20 below; re-scope list (b); the decisive cheap control (c).

Findings ordered most-severe first.

### 1. Arm X: the `embedding` "worse than deletion" headline is produced by the N3-VOID row the doc says it excluded — CONFIRMED-DEFECT

Result §5 declares ft_max's row/column VOID (N3 fired, Δ_perception −0.49) yet the group-level
`compat_by_group` includes them. Recomputed excluding ft_max as host and donor:
embedding **−2.644 → −0.137** (19× collapse; leaves the "worse than deletion" class);
lm_mid_mlp −4.007 → −5.616; lm_late_vo −3.354 → −2.813; vision −1.285 → −1.066;
lm_late_qk 0.569 → 0.743; lm_early_mlp 0.385 → 0.168. ft_max's deletion normaliser is near-zero
or negative for 7/12 groups, so its cells carry enormous magnitudes. The unit-level
`compat_matrix` correctly drops ft_max (verified cell-by-cell); the group statistic does not.
**Fix:** recompute over N3-valid cells only; retract embedding −2.64 from Result 5, the four-leg
table, and the RESEARCH_INDEX row.

### 2. Arm D: "No q/k, no vision, no projector, no embedding appears in any witness" is false against the banked witness family — CONFIRMED-DEFECT

`erlangen_d2` level1.runs: run 1 (size 7) contains **embedding** and **projector**; run 2 (size 7)
contains **embedding** and **lm_mid_qk**; only run 3 (size 5) is MLP+v/o-pure. level1.union
contains embedding, lm_mid_qk, projector. The level-2 refinement ran only on the size-5 witness,
and `level2_elements` (30 items) contains only MLP/v/o groups — so "16 blocks, all MLP+v/o, no
q/k" at level 2 is a **tautology of the search space** (q/k was not a candidate). The 16 blocks
themselves verify exactly (mlp@{2,3,4,6,8,9,10,13,15,16,17}, v/o@{6,9,13,16,17}; 231 oracle
calls; 0 monotonicity violations). This sentence seeds the q/k-is-shared-plumbing unification;
elsewhere the doc contains no unification beyond measurement.
**Fix:** "the *smallest* witness contains only MLP and v/o; the family includes embedding (2/3),
projector and lm_mid_qk (1/3 each); the layer-level refinement inherited that witness's group set
and could not have returned q/k."

### 3. Arm B headline ratios match no banked artifact — CONFIRMED-DEFECT

Doc: gradient **8.69** [8.23, 9.48]; displacement **0.313** [0.285, 0.339]. Both banked
aggregates: **9.013 [8.500, 9.447]** / **0.3109 [0.2938, 0.3245]**, n_runs 50 — independently
reproduced from the 50 deduped cells. `8.69` entered at the first result-doc commit `1cdf9a4`
(2026-08-04 00:06:18, partial fleet: okvqa 00:08 and vqav2c 00:51 not yet landed) and survived
four commits including "figures regenerated"; propagated to RESEARCH_INDEX.md:115. The
post-critic-artifact-desync pattern exactly. **Fix:** 9.01 [8.50, 9.45] / 0.311 [0.294, 0.324]
everywhere.

### 4. Half the "untouched core" is a numerical kernel; the basis-provenance gate cannot fail there — CONFIRMED-DEFECT (scope)

`erlangen_basis2` stats split by projection: q_proj bottom-k mean eig 6.22e-05 vs rand 2.44e-03
(18/18 below) — real. k_proj bottom-k mean eig **−8.55e-18** — in PaliGemma-3B (MQA) k_proj is
[256, 2048]; each ΔWᵀΔW has rank ≤ 256, the 5-FT sum rank ≤ 1280 < 2048 ⇒ ≥768 exactly-zero
eigenvalues. The "bottom-32" for all 18 k_proj matrices is an arbitrary LAPACK-order selection
from that exact kernel: `below_null` **has no failure mode there** (fourth unfailable-null
instance in this lineage). The displacement leg is *exactly* circular for those 18. And
`grad_probe`/displacement accumulate ec/er as sums over all 36 matrices with **no per-matrix
breakdown banked** — the 9.01× cannot be attributed q_proj vs k_proj from the artifacts; the
mechanism is unidentifiable. Also: the core basis is extremely coordinate-localised (median
max/mean row leverage 57.1 q_proj / 18.9 k_proj vs 2.06 Haar; top-k is Haar-like 2.33) — the
structured control rules out a leverage artifact for the gradient number, but the "core" is a
stranger object than "directions adaptations avoid."
**Fix:** bank ec/er per matrix; report the gradient ratio separately for q_proj and k_proj; state
the k_proj kernel degeneracy.

### 5. `H_wall_gradient_ratio`'s BH p-value is a hardcoded constant — CONFIRMED-DEFECT

`erlangen_aggregate.py:331–332`: p = 0.001 if `gradient_above_floor` else 0.999 — a literal, not
a statistic, occupying a slot in the m=4 BH family. (Re-running BH with m=3 leaves symmetry and
triangle rejected — other conclusions unaffected.) **Fix:** compute a real p or declare it a gate
and re-report m=3.

### 6. The A3a secondary gauge is structurally unfailable — CONFIRMED-DEFECT

`log1p` gauge: σ transformed by delta method but the effect-size floor as
`delta_min=np.log1p(112.33)=4.7303`, while the largest log-gauge asymmetry is 1.7197 ⇒
`symmetry_p_loggauge ≡ 1.0` for any data. Triangle in log space: concave subadditivity satisfies
the inequality by identity (max triple excess −4.89). So `gauge_stable=False` whenever the
primary gauge finds anything; the doc uses this constant to soften the triangle verdict.
(Symmetry violations are invariant under monotone maps — the "disagreement" is a bug, not a
finding.) **Fix:** delta-method the floor (≈0.050 ⇒ statistic 6.33); re-run; drop the caveat if
it does not survive.

### 7. "Asymmetry survives the anchor scoping (p = 1e-4)" selects the favourable statistic — CONFIRMED-DEFECT

Anchor-scoped: 1 of 3 pairs confirmed, descriptive binomial **0.073**, verdict VOID-underpowered.
Full matrix: 8/10, binomial 6.6e-12, mean index 0.598 — genuinely strong, let it stand. The
anchor-scoped survival claim is not earned; the doc also conflates the aggregate bootstrap p with
the per-pair count. **Fix:** report the scoped sub-matrix as VOID-underpowered.

### 8. The final aggregate and figure set were produced by uncommitted code, and both read superseded arms — CONFIRMED-DEFECT

`git status`: modified `erlangen_aggregate.py`, `erlangen_figures.py` (uncommitted): the switches
erlangen_x→x2 and mde→mde_fixed exist only in the working copy — HEAD reproduces the defective
arms. Further desyncs the working copy does NOT fix: aggregate still reads `erlangen_d` (first
run; agg2.D has no level2 block — the doc's 16-block refinement was read from d2 directly);
figures read agg1 — so `erlangen_figs3` is built on the pre-correction aggregate, and result §9's
`H_mirror_v2 p = 0.430` is agg1's defective-Arm-X value while §6 correctly quotes agg2's 0.729 —
the document contradicts itself. **Fix:** commit both files; repoint aggregate→d2,
figures→agg2; re-run; §9 → 0.729.

### 9. Arm M censoring and evaluability under-reported vs A3c — CONFIRMED-DEFECT

Artifact: **8** censored pairs; the cost table marks 3. Five cells presented as measured are
lower bounds — including `d(vqav2→textvqa)=3587.9`, the direct leg of the headline shortcut
(direction conservative; the shortcut stays retracted on the anchor argument).
`n_non_evaluable_triples: 23` (of 60) appears nowhere in doc or journal. `M_anchor_gate` shows
TWO failures: refcoco (−1.658) and **okvqa (−0.054)** — only refcoco is named. **Fix:** mark all
8; report the 23; name okvqa.

### 10. N3 has no absolute-likelihood ceiling; π0's "permissive host" is a floor artifact — CONFIRMED-DEFECT

N3 validity = finite ∧ (NLL_gray − NLL_real > 0), no absolute bound: π0 passes with wiki_nll
31.81 vs PG1's 3.58 — not producing language in this shell. compat = 1 − max(0,dmg)/dref, and
π0's deletion baselines are enormous because it is already broken (lm_early_vo +57.68, vision
+28.97 vs PG1's 28.86/0.56) — large denominator ⇒ compat→1 for almost any donor; dref is
*negative* for embedding/lm_mid_qk/lm_late_qk (deleting improves π0's readout — an instrument
statement). S-normalisation at floor inflates compat toward 1 and can flip sign. **Fix:**
absolute-NLL ceiling on N3 (PG1-anchored, named VOID branch); π0 host row exploratory;
permissive-host stated as a normaliser-scale effect until re-measured.

### 11. "Equally gradient-rich and equally stiff yet moves 34× more" — the equalities are ~16–30%; comparison unmatched — PLAUSIBLE-DEFECT (wording; conclusion strengthened)

Paired 4-cell comparison (same rand_np comparator, verified identical): top-k is ~16% more
gradient-rich (ratios 0.99–1.28) and ~18–59% stiffer — pointing the SAME way as more
displacement, so a 1.16×/1.3× edge cannot explain ~31×: **the stiffness refutation survives,
strengthened**. But the doc compares pooled-50-run bottom-k (printed 8.7, actually 9.01) against
a 4-cell single-destination top-k range; matched bottom-k range is 6.9–8.5. Also: bottom-k
curvature "≈9–10×" is a median 9.21 with p5–p95 5.76–19.96; the disclosed "one degenerate
control cell" is a **sign flip** (vHv_rand = −0.62), and 10/150 main-arm probes have non-positive
random denominators, disclosed nowhere. **Fix:** quote matched figures; "within ~16%/~30%";
disclose the 10 undefined ratios.

### 12. The matched-random null is a single fixed draw shared by all 50 runs — CONFIRMED (as-designed; CI mislabelled)

Per-matrix draws, but ONE draw per matrix reused across all 50 runs and both jobs. The CI is a
run-level bootstrap conditional on one null realisation (pairing benefit real). Runs are
genuinely independent (50 fresh adapter attach + 500-step trainings) but the two "seeds" differ
only in LoRA init (identical data order) — an init-only variance term, which does not remove the
A3b bias concern. Doc says "67.2 over 21 replicate pairs"; artifact says 63.18 over 25. **Fix:**
resample Q (≥20 draws, few cells) or relabel the CI; correct the seed numbers.

### 13. Arm D has no matched-random null at the accepted search level — CONFIRMED-GAP

All six random_control subsets are size 7; the headline witness is size 5 and the refinement is
16-of-30 blocks — neither has a null (favourable direction, unmeasured). **Fix:** 6 random size-5
+ 6 random 16-block sets, ~12 oracle calls.

### 14. `H_mirror-v2`'s null has almost no power — UNVERIFIABLE as a negative

Mantel over 5 units: permutation group 5! = 120, min attainable p ≈ 0.0083; n_cells 20, r=0.106.
Register is correct ("not supported"); no MDE/power statement exists. **Fix:** state the
detectable-|r| floor beside the verdict.

### 15. Amendment ordering — CLEARED

Spec+amendments committed once, together, `7a365c6` 2026-08-03 20:06:33 −0500; untouched since
(empty diff to HEAD). First data 20:08:49; every arm later; all nine amendments precede all data
by 2m16s. Hashes verified incl. director-copy byte-identity. Prediction grid committed 20:45
(after Gate-0, before every arm) — grid-header wording slightly over-strong, immaterial.

### 16. Tokenization fix and the frozen T-screen rule — CLEARED, one residual

The MDE-fail→screen-skip rule was frozen pre-data. Regeneration real (mde_fixed, x2, corrected-M);
construct-validity ρ 0.4126 [−0.357, 0.881] matches; retracted 0.571 survives only in the journal
marked SUPERSEDED (the one leak into current text is §9's 0.430 — finding 8). The fix itself is
mechanistically correct (SentencePiece `▁` on suffix-first-token) and anchored (three anchors
inverted back post-fix) — but validation is outcome-dependent; refcoco still fails (−1.658,
segmentation-checkpoint explanation is an argument not a measurement) and okvqa ties (−0.054).
**Residual:** a banked mmlu_cloze item is unanswerable (options missing from prompt) — spot-check
the MMLU loader before any future typing attempt.

### 17. Arm A — CLEARED

All §2 numbers match (median_positive 0.1016, null p97.5 0.0381, reharvest 0.0214, flow-sign
0.9008); the saturation guard could fire and didn't; sampled dependency edges confirm the
structural claims. No defect.

### 18. Arm X unit-matrix + mirror-v2 freeze — CLEARED

compat_matrix verified cell-by-cell (ft_max correctly dropped at unit level); p3 max_abs_delta
0.0 (n=60). Annotation committed 20:18:34, before first transplant 22:42, sha matches, carries
keys for all eight candidate units so Gate-0's resolution could not have shaped it.

### 19. CORE-PROVENANCE — fourth miss, silent this time; and Arm B's "core" is not the lineage's core — CONFIRMED

The addendum is present, adopted `eae4f5f`, "NOT YET FROZEN", never executed (no S3 prefix; zero
mentions in result/journal/registry). A4's decoupling is legitimate (all Arm-B rows in PG1
coordinates). But ERLANGEN's Arm B recomputed a **fresh 5-FT consensus core**, not the 24/26-child
invariant core every prior program means — "the untouched core is REPELLED" carries the lineage's
loaded term for a different object, half of whose matrices are a numerical kernel (finding 4).
**Fix:** a pending/OPEN row for CORE-PROVENANCE in RESEARCH_INDEX with the miss count; result §3
notes the object distinction.

### 20. Disclosure sweep — three gaps

Registry rows say nothing about the critic substitution (result §Deviations discloses it well);
Deviations list numbering skips 3; `boundary_verdict.n_steps: 50` is the run count mislabelled.

## (a) Survives as written
Arm A P2 PASS (fully clean) · the A5 construct-validity failure + P1 FAIL incl. both retractions ·
Arm G · Arm M full-matrix asymmetry (8/10, 6.6e-12) · the triangle retraction + refusal to bank
A3d (the best-executed judgement in the program) · H_architecture-wall KILLED → H_repelled in
direction, with the stiffness-mechanism retraction (numbers corrected per findings 3/4/11, not
reversed) · H_mirror-v2 at its register · Arm X corrected lists: resisters lm_mid_mlp (−5.62
excl. VOID), lm_late_vo (−2.81), vision (−1.07); free lm_early_vo (+0.94), lm_early_qk (+0.85),
lm_mid_qk (+0.83); PG1↔ft_min mutual; π0.5-as-donor catastrophic.

## (b) Re-scope before registries
(1) embedding −2.64 → −0.14 or retract · (2) the witness sentence → smallest-witness scope +
search-space disclosure · (3) 8.69/0.313 → 9.01/0.311 everywhere · (4) k_proj kernel scope + per-
matrix banking · (5) hardcoded p out of BH (m=3) · (6) fix or drop the gauge caveat · (7) anchor-
scoped asymmetry → VOID-underpowered · (8) commit code, repoint aggregate/figures, §9 p → 0.729 ·
(9) censoring 8-not-3 + 23 triples + okvqa · (10) π0 permissive-host exploratory + N3 ceiling ·
(11) registry disclosure of the critic substitution + CORE-PROVENANCE pending row.

## (c) The single cheapest decisive control
**Bank ec/er per matrix and re-run the Arm-B rider on four cells (~2 GPU-h).** H_repelled's whole
content is "9× in, 0.31× out", but the artifacts cannot attribute it between the 18 q_proj
matrices (real low-eigenvalue band) and the 18 k_proj kernels (rank-deficiency artifact). The
split decides whether H_repelled is a well-scoped novel finding or a retraction. Near-free
riders on the same job: the Arm-D size-5/16-block random sets (~12 oracle calls) and Q-resampling
(≥20 draws, one cell).
