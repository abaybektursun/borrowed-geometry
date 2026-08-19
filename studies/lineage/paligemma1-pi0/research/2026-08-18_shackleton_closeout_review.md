# SHACKLETON closeout review (director, 2026-08-18; result-review skill, program depth)

As-of: worktree `science/shackleton` @ 1cd52db2 (E23 closeout commit); PR #116 merged;
fleet empty; spend ledger `shackleton_spend.json` (20 rentals, Σ $2.921 — reconciled to
the cent, invoices matched line-for-line). Review layers: director artifact verification
+ a different-model (Opus-class) critic pass that re-derived every headline from
artifacts, including re-pulling V4's banked checkpoints from S3 and running
matched-shape null simulations. Every number below carries its artifact.

## 1. Verdict-by-verdict adjudication (frozen rules respected throughout; zero
## post-unblind swaps found — the damage below is all instrument/inference-level)

**V2a — REPLICATES: STANDS at its horizon, with two prints.** Band re-derived
(max arm SD, ddof=1 → 0.0739 ✓); rule = mean magnitude + per-seed signs; 3/3 signs,
mean −0.1711 (2.31× band). Prints: (a) per-seed magnitudes are 2/3 outside the band
(seed 2027 at −0.064 is inside); (b) the E14 anchor quote "−0.094" does not resolve —
the mq2 atlas gives −0.09741; (c) the anchor's best rotated arm was haar_s0 (2.579),
not hadamard — unreported.

**V2b — SCAR: verdict SURVIVES as frozen, now HORIZON-SCOPED, with two instrument
defects.** (i) Both named outlier trackers are BIT-IDENTICAL constants across all 30
hadamard rows (top-coord share 0.004875617975390963, max|x| 4.4691...) — the max is
pinned to the rotated frozen embedding at layer 0, so the branch-(ii) discriminator was
unresponsive exactly where it had to work; no per-layer values banked. (ii) `delivery`
mixes a cumulative numerator with a 120-step-window denominator (10:1 mismatch at the
end); horizon-matched recomputation makes released delivery genuinely flat (2.08→2.01
etc.) — the verdict SURVIVES and is strengthened, but the reported 1.6–2.9 swings were
denominator noise, and V2b's "delivery" ≠ V3's "delivery" (V3's is correctly matched) —
the closeout's "V2b + V3 triangulate" compares two objects under one name.
(iii) THE GLOSSED DRIFT: `fresh_bottom32_motion_share` — the pre-logged
re-formation-at-new-coordinates tracker — declines monotonically in every seed at every
checkpoint (0.119 → 0.025 seed-mean; established sink sits flat at 0.0133), closing
~72% of the log-gap in 1200 steps; log-log extrapolation crosses the established-sink
level at ≈2,900 steps. "No re-formation by any tracker" is true at 1200 steps and only
there: the one tracker with dynamics is en route.

**V2a×V2b — THE PLASTICITY LEVER IS TRANSIENT (the review's largest science finding,
from banked rows the closeout did not read against each other).** At step 1200 the
rotated arms' task-loss advantage is GONE (matched deltas [−0.09, −0.00, +0.14], mean
+0.016 — unrotated marginally better; 2 of 3 hadamard seeds are worse at 1200 than at
120) and rotated wikitext ppl is +37% (22.29→30.51) vs +2.8% unrotated. V2a's own
frozen rule applied at the 1200-step horizon yields NOT-REPLICATES. The de-sinking
transform's practicality leg re-scopes from "trains better without the veto" to "an
early-training/transient advantage that has fully dissipated by 10× horizon, at real
general-text cost." Capability evals were already the gate; they are now load-bearing.
Also: V2b's step-120 rows do not reproduce V2a's run (task loss systematically lower
by 0.04–0.09) — E15's "deterministic re-entry" claim fails.

**V3 — H0: CLEAN.** Cause gate two-sided and passed (σ²/μ² 49.916/17.883/5.671,
ratio 8.80× > 2); core delivery 0.1342/0.1255/0.1112 vs haar ~1.03; H0's band rule met
at 3.5× margin. UNMINED SIGNAL: delivery FALLS as noise falls, only in structured banks
(core −17.1%, topsigma −9.7%, anti −5.6%; haar ±1%) — the opposite SIGN to the
noise-powered account, not merely its absence; n=1 per rung, cheap to seed. Also
unmined: layer 0 carries 370,688 dead elementwise entries at every batch size (L1–L17:
zero) — the dead-coordinate mechanism that drives finding V4 below, tracked by the
program's own instrument.

**V4 — "fires at 4×256": the fired criterion is a CONSTRUCTION ARTIFACT.** The critic
reproduced the banked number exactly (0.36889 vs haar-p99 0.25599), then ran
matched-shape nulls: isotropic and row-norm-matched nulls never fire (0/8), but
COLUMN-NORM-MATCHED and SIGN-RANDOMIZED-REAL-DELTA nulls fire 8/8 at ~0.40 — the real
substrate sits INSIDE its own magnitude-matched null band at step 900 and FAR BELOW it
at step 3000 (0.416 vs [0.660, 0.709]). Mechanism confirmed: the bottom-32 eigenvectors
localize on the smallest-norm delta columns (14–19 of 32 top-leverage coords are among
the 32 smallest column norms). A Haar null cannot license a coordinate-localization
claim on a matrix with non-uniform column magnitudes. Additionally: item 88(l)'s
planted-control mandate ("plant one before any W2 successor scores", d_model=256)
bound this arm and was not honored — at a program where the whole V4 rental cost
$0.011; the "onset at 900 steps" is a code guard artifact (a ≥3-snapshot gate; with 2
snapshots it fires at 600); `stop_on_fire` broke the ladder after rung 1, so the
pre-registered rungs 2–4 never ran. The banked checkpoints remain the deliverable; the
formation claim does not stand.

**V1 — ladder (b)/(c): STANDS exactly** (γ-floor medians reproduce to every printed
digit at all four rungs; the 72B depth-death scored mechanically by the pre-named
refuter on both metrics; the E10 retraction predates the 72B data). TWO DEFECTS in the
other cells: (i) **the pos0 claim dropped its maximum** — "0–0.2× uniform at 72B" is
the range of per-site MEDIANS; the artifact's maximum is 108.0× at gate_proj_in L1
(90.5× at o_proj_in L1) — the largest first-token concentration anywhere in the
program, RELOCATED from the last layer (7B/14B/32B argmax) to layer 1 at 72B. A banked,
unreported discovery, and an item-48 violation. (ii) **V1(a)'s "band LIVE at 6×" does
not survive energy normalization**: core32's leverage mass sits ON the top-energy
coordinates (29–63× the Haar expectation at mid/late layers; at L24 and L47 the core's
argmax coordinate IS the #1 activation-energy coordinate), damage per unit ablated
energy is core 1.66 vs haar 3.99 (core = 0.42× random), and damage is super-linear in
energy (topenergy32: 278/unit). The D18 both-readings disclosure is honest and the
surviving reading is correctly labeled — but it is a scoring-time rule, so the LIVE
band is DISCOVERY-register at best, needs the energy-matched arm before it travels.
(iii) **The census scored below its own answerability gate**: per-cell realized
n_full_ft is 10 or 11 — never the pre-registered ≥12 (the roster had 12; realized
term-count 10–11; spec §2 names <12 COVERAGE-IMPOSSIBLE). The 63× existence number
reproduces exactly (0.8509 vs 0.0135) but 16/48 layers sit at leverage 0.998+ — the
same coordinate-localization signature the V4 nulls reproduce — and the census carries
a Haar null only. Same confound class, untested at 14B. complement32 was pre-logged in
the battery and never run (V3 disclosed the same omission; V1(a) did not).

## 2. Ledger hygiene (register-level; no verdict changes beyond the above)

Anchor "−0.094" → −0.09741; "attempt1 ~$0.35" → $0.261; "$0.807 wedge" → $0.814;
"72B attempts 1–3, one ~$0 stall" → five 72B rentals, $1.410 total; E7's "$0.16" →
$0.176; "12 FTs" → 10–11 realized; V2c rider recorded "unmined" in E20 yet E23 says
"all four arms adjudicated" (V2c is not an arm, but the rider is undelivered);
gates.json absent for r_v3/r_v4; 19/20 spend rows still `"status": "open"` against
§9.4's own reconciliation field.

## 3. What survived every fire (the celebration register)

The ops layer is real: $2.92 of $50 with every failure priced in; the spend ledger
reconciles to the cent; the 72B rung cost 55 seconds of GPU; the frozen rules fired as
written on every arm the critic audited; D18 is a model both-readings row; the E10
mirror-artifact catch killed the depth regularity BEFORE the data arrived. And the
program's two clean scientific deliverables stand: γ-floor concentration scale-stable
across 10× (with a γ-free control site), and the depth-fraction regularity dead by its
pre-named refuter — a hypothesis that entered with its kill condition and died by it.

## 4. Dispositions (every finding → one durable home)

Queue addendum items 90–95 (appended 2026-08-18, both worktrees): 90 energy-matched
ablation arm + per-window nll at 14B (THE cheapest decisive check, ~$0.15, kills or
rescues the LIVE band + supplies the missing CI; riders: V4-null re-score banked as
errata artifact; per-layer act trackers before any V2b continuation); 91 V4 errata +
planted/magnitude-matched controls enforced (88(l)); 92 V2b horizon extension with the
~2,900-step crossing PRE-REGISTERED (+ the V2a-rule-at-1200 both-readings row; de-sink
product re-scoped to transient/warm-start pending capability evals); 93 census-n gate
errata + magnitude-matched null for the 63×; 94 the 72B pos0 relocation discovery
(named, with distribution); 95 ledger hygiene errata. Memory updated (de-sink caveat;
SHACKLETON review pointer). COPERNICUS session-3 note: CO-A1's energy-matched machinery
and item 90 are the same instrument family — build once.

## 5. Scorecard, including the reviewer's own errors

Died this review: V4's formation claim (bought: a magnitude-null instrument the whole
census family now needs); V1(a)'s specificity reading (bought: the energy-matched arm
that decides it for $0.15); the de-sink lever's "trains better" headline (bought: an
honest transient-vs-durable question the capability evals were already gating).
Survived: V1 (b)/(c), V2a-at-its-horizon, V2b-as-frozen, V3, every frozen rule.
MY OWN ERRORS, named: (1) I relayed "the gold survived its strongest attack" and
"SCAR — nothing re-forms" to the director channel yesterday without artifact
re-derivation of the durability and tracker legs — both now carry material caveats;
(2) my earlier review pass marked V2b's ranges "journal-verified" and stopped — the
critic's re-derivation found the constant trackers and the horizon mismatch exactly
there; (3) the item-90 energy-confound class was visible in COPERNICUS's own A1
design (I built the energy-matched cells there) and I did not check SHACKLETON's
V1(a) for the same hole while ACKing its report. Three review layers again each
caught what the previous missed.

Cheapest decisive next check: item 90 — one $0.15 ablation cell with an
energy-matched-random arm and per-window nll.
