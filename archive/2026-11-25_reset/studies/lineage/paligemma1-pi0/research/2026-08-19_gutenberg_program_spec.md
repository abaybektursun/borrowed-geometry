# GUTENBERG — the paper-completion program (v0.1 DRAFT, pre-freeze)

## 0. Status + provenance

- Status: PRE-REGISTRATION DRAFT v0.1, 2026-08-19. Freeze = executor tags `gutenberg-freeze-v1.0`
  after ledger re-verification + dry runs, per research-spec skill.
- Parents: `2026-08-19_paper1_highenergy_lowgain_v0.md` (the draft under repair),
  `2026-08-19_open_items_collection.md` (source of scope; B-items are this program),
  `papers/highenergy-lowgain/` (the build), MENDEL closeout (G1/G2 verdicts consumed here).
- Provenance rule: every number is recomputed from its machine-readable artifact at use time;
  no number is carried from any result doc's prose, this spec included.
- **Founding observation (verified at artifact 2026-08-19, this is why GUTENBERG exists):**
  the draft's claim chain sits on ≥2 substrates and ≥2 core constructions —
  §2 existence + §3 Haar reading = PG1/gemma-2b 24-FT **invariant core** (base ppl 22.4);
  §3 inversion (AM-1/1b) = SHACKLETON **14B census substrate, Qwen-14B class** (base ppl 6.19,
  `amundsen_reference.json .am1_banked_v1a.source = results/shackleton_r_v1a_14b`);
  §4 dose ladder + §5 reader gain = **gemma-2b census core** (`amundsen_am3_config.json: census_g2b`;
  `amundsen_reader_gain.json: banks shackleton_census_g2b, weights google/gemma-2b`).
  The draft narrates one object. Publishing that is the f_perp-class conflation. Fixing it
  honestly — by unification, alignment cells, or an explicit multi-substrate structure — is
  the program's reason to exist.

## 0.5 Pre-freeze amendments (executor, 2026-08-19 — each verified at the named artifact)

Recorded before freeze per research-spec #4 (full autonomy: decide, record, execute). Numbers
cited here were read from artifacts today and are re-read at use time.

- **AM-0.5.1 — §1 arm-reference fix.** The falsification table's "GB-2's inversion failing on the
  invariant core" (H_one-object) and "GB-2 reproducing the inversion" (H_14B-only) both name the
  wrong arm: the invariant-core inversion is **GB-1**; GB-2 is the 14B reader gain and contains no
  inversion. Read GB-1 in both rows (renumbering relic).
- **AM-0.5.2 — GB-1 de-gated.** GB-1 runs under EVERY GB-A outcome, not only DISTINCT: killing or
  confirming H_14B-only requires the inversion test on the invariant core regardless of the
  overlap verdict, and the arm is ~2 GPU-h (creed #4: cheap curiosity is spent, not parked).
  GB-A's verdict now decides only how GB-1 enters the paper (primary-object cell vs alignment
  cell), and GB-1 dispatches day one, not on GB-A's return.
- **AM-0.5.3 — GB-2 re-waved to day one.** It is CPU, ungated, and GB-4 depends on it.
- **AM-0.5.4 — GB-2 ledger row corrected: the generator is NEW code.** The
  `amundsen_reader_gain.json` generator was never committed — commit `1589038a` banked only the
  artifact + journal entry (verified in git). GB-2 therefore reimplements the instrument
  (mean squared reader gain ‖W U‖²_F / k per layer from range-read safetensors) with a mandatory
  positive-control gate BEFORE any 14B number: reproduce the banked g2b per-layer deterministic
  gains (core32 / anti32 / allmean, q_proj) and the overlap rows to rel ≤ 1e-3, and land 3 fresh
  Haar draws within ±10% of the banked haar median. 14B banks:
  `results/shackleton_census14b_banks/out/banks/` (verified on S3).
- **AM-0.5.5 — GB-3 "both sites" frozen + payload extended.** Sites = the two hook sites that read
  the shared post-LN residual: (i) q_proj-in — AM-1/AM-1b's exact instrument
  (`infra/vast/cells/v1_ablation.py:134`, q_proj forward-pre-hook only); (ii) q_proj+k_proj-in —
  FUNC's instrument (`infra/aws_pg/jobs/invariant_core_func.py:227-233`, hooks BOTH). Fresh
  independent draws (seed slots s∈{3,4,5}; banked run used s∈{0,1,2} at seed bases 60/70k),
  reproduction gate vs banked `v1a_full` rows unchanged. Confirmatory rule (upgrades A6) lives on
  site (i): **AM1B-CONFIRMED iff the fresh-draw S/C ratio's 95% paired-bootstrap CI excludes 1**;
  site (ii) is the exploratory instrument-bridge row (no confirmatory weight). The run additionally
  banks: per-arm realized energy shares for ALL ablation arms, the activation-Gram eigenvalues,
  and the constructed ematch/spec bank vectors — verified missing today and required by GB-4
  (energies for anti32/bottomsigma32/topsigma32/topenergy128 exist nowhere) and GB-2.
- **AM-0.5.6 — instrument-identity confound recorded (feeds GB-A/GB-1/GB-6).** The draft's §2
  (+49, FUNC) ablated q+k inputs; §3–4 (AM-1/1b/3) ablated q-in only (artifacts above). GB-A's
  claim table gains an "ablation site" column; GB-1 gains a free rider — {core32,
  energymatched32×3, haar32×3} re-run at the q+k site on PG1 — so §2 and §3 can be bridged on one
  substrate; GB-6 states the site beside every cost number.
- **AM-0.5.7 — GB-A inputs + overlap definition frozen.** U_unt(24-FT, k=32) =
  `results/copernicus_a1_banks/out/a1_banks.npz` bank=core (n_ft=24, base_sha 35e4f464, per-bank
  sha256 in its manifest, manifest_sha256 ca2aa04b…); census core =
  `results/shackleton_census_g2b/out/banks/q_proj__L{L}__core32.npy`. Both are q_proj-defined, so
  the per-type axis collapses to q_proj (recorded, not a gap). Overlap := subspace Jaccard
  J = t/(2k−t), t = ‖U₁ᵀU₂‖²_F, k=32. Verdict per spec §3: SAME-OBJECT iff median_L J ≥ 0.5 AND
  median_L J > rotation-null p95 (1000 Haar 32-frames in R²⁰⁴⁸ per layer, seeded); DISTINCT iff
  median_L J < 0.3; else AMBIGUOUS (the threat-table band, now a named branch).
- **AM-0.5.8 — GB-1 gates on PG1 (no banked PG1 topenergy cost exists — verified: FUNC's arms
  were U_unt/matched-random/bottom-σ only).** Frozen gates: (i) eager attention asserted;
  (ii) ppl(none) ∈ [18, 28] (sdpa failure mode reads ≈36.8; base anchor ≈22.4); (iii) topenergy32
  — built in-run from the ACT-pass per-coordinate energies — must cost ≥10× the max haar draw
  (order-of-magnitude positive control, AM-1's convention); (iv) energy-matched realized shares
  within 10% of target per matched layer, below-floor layers disclosed (v1_ablation's existing
  two-directional verification, kept). Corpus = `infra/vast/prepare_corpus.py` recipe (wikitext-103
  test @ pinned revision, 98×512, BOS-prepended) on PG1's tokenizer; forward = FUNC's blank-image
  path, eager. Core banks = a1_banks core k=32 (the paper's actual 24-FT object), NOT a rebuild.
- **AM-0.5.9 — GB-4 mechanized.** Availability verified today: 14B costs banked for 9 non-none
  arms (`v1a_full/v1abl_rows.json`); gains offline-computable for core32/anti32/haar(seeded)/
  bottomσ/topσ/topenergy32/128; energies banked only for core32/haar/topenergy32(+ematch/spec/mag)
  — the rest arrive via AM-0.5.5. Model: log(ΔNLL) = a + b·log(E×G) vs baseline
  log(ΔNLL) = a + b·log(E), same parameter count. Held-out set frozen now: {anti32, topenergy128}
  (never used in any prior fit; span the high-energy end two ways). LAW iff Δ = med|err_E| −
  med|err_2F| over the held-out banks has a 1000-rep window-bootstrap 95% CI > 0; else CURVE.
  Pre-check unchanged: <6 fit banks with (cost, E, G) ⇒ auto-CURVE, disclosed.
- **AM-0.5.10 — scheduling restated.** GB-3 rental request still goes out first; GB-A, GB-1, GB-2
  are all day-one pg dispatches (GB-1 no longer waits on GB-A). Wave-2/3 structure unchanged.
- **AM-0.5.11 — GB-9 blind discipline.** Its mechanized held-out split will be frozen from MN-13's
  design metadata (manifest/gates) ONLY — outcome files stay unopened until the rule is written
  down in the journal. GB-9 remains Wave 3, non-blocking.
- **AM-0.5.12 — GB-7(a) convention.** The blind score runs under the paper-evaluation skill in a
  fresh agent on a DIFFERENT model than the executor, given only the paper text (no program
  context, no this-spec access).

## 0.6 Post-freeze amendment AM-0.6.1 — GB-A2, the same-object CEILING (2026-08-19)

Registered AFTER GB-A returned DISTINCT (median subspace Jaccard 0.0586) and BEFORE the ceiling
datum exists. Cause: GB-D found that GB-A carries a floor (the matched-rotation null, 0.0080) but
**no ceiling** — nothing tells us what two independent estimates of the SAME object score. MENDEL
MN-12 makes this non-hypothetical: the core is only partially reproducible under bootstrap
re-draws of the fine-tune family (median re-draw agreement 0.4545 against a 0.5 bar, q_proj
0.333 — a COORDINATE-set statistic at k=8, NOT comparable in value to GB-A's subspace Jaccard at
k=32, and cited here only for the qualitative fact that the estimator is noisy). Without a
ceiling, "0.0586 ⇒ DISTINCT" is a claim against chance alone.

**GB-A2.** Split the frozen 24-delta manifest into two disjoint halves of 12 by a rule fixed here
(repos sorted lexicographically; even index → half A, odd → half B), build each half's q_proj
consensus Gram in ONE pass over the deltas, take each half's bottom-32 eigenspace, and measure
the same statistic GB-A used: subspace Jaccard J = t/(2k−t), k=32, per layer. This is the
same-object ceiling at family size 12 — a LOWER bound on the ceiling at 24.

Fail-fast preflight (research-spec #12), first and blocking: G_full = G_A + G_B, and its bottom-32
eigenspace must reproduce the BANKED `copernicus_a1_banks` core/32/L at J ≥ 0.99 on all 18 layers.
Eigenvector sign and ordering conventions make byte-hashes brittle across BLAS builds, so the
invariant (the subspace) is the gate; the banked hash is recorded beside it either way.

**Frozen rule, blind to the ceiling datum:**
- **CEILING-CLEAR** iff median_L J(A,B) ≥ 0.30 AND GB-A's banked median (0.0586) < 0.5 ×
  median_L J(A,B) ⇒ GB-A's DISTINCT is an object difference; the paper states it as such.
- **CEILING-COLLAPSE** iff median_L J(A,B) < 0.15 ⇒ the estimator cannot resolve same-object at
  this family size; GB-A's verdict is re-registered as **AMBIGUOUS-BY-CEILING**, §2 reports the
  two cores as "not resolvable as same-or-distinct with this instrument", and the multi-substrate
  structure is kept for the honest reason rather than the measured one.
- else **INTERMEDIATE** ⇒ DISTINCT stands and carries the ceiling as its stated limitation.

Riders on the same pass (no extra download): the GB-B λ-knob spectrum (bottom-64 + top-8
eigenvalues per layer, λ32/λ31 and λ33/λ32), which has no column-side artifact anywhere in the
corpus, and J(half, full) for both halves.

## 1. Question, hypotheses, falsification

**Decision:** what may Paper 1 truthfully claim, on which object(s), and does the claim chain
(exists → Haar-load-bearing → inversion → read → low gain) hold on ONE object?

| Hypothesis | Killed by |
|---|---|
| H_one-object: the g2b census core ≈ the 24-FT invariant core (same object, two finders), and the chain holds on it | GB-A overlap below the frozen bar, or GB-2's inversion failing on the invariant core |
| H_class: the chain holds per-substrate but the objects are distinct — the paper is about a CLASS (consensus/census-avoided high-energy bands), stated as such | any substrate where a chain link REVERSES (not merely weakens) |
| H_14B-only: the inversion is a 14B-census peculiarity; on the invariant core the energy-matched twin reproduces core's cost | GB-2 reproducing the inversion with disjoint CIs |
| H_law: deletion cost ≈ f(removed energy × reader gain), held-out-predictive | GB-4 held-out error not beating energy-alone |

No-favorite discipline: H_14B-only is the paper-killing branch and gets equal standing; if it
lands, the paper re-scopes to the 14B substrate + the class question, and says so.

## 2. Estimand (per arm; ICH-E9 attributes in each arm block)

Shared instrument identity: ablation = project-out on q/k inputs via the banked bank vectors;
cost = Δppl/ΔNLL vs `none`, per-window paired (alignment key = window id); gain = squared
weight-restricted gain ratio vs Haar (as `amundsen_reader_gain.json` computes it); energy
matching via `infra/pg/conserved_core_probes.py::energy_matched_subspace` (surface verified
:237, tol 0.03, max_resample 80).

## 3. Design — waves and arms

### Wave 0 — gates, $0, all dispatchable day one

- **GB-A [THE MDE] Object-identity audit.** Build the claim→(model, core construction, family,
  artifact, base-ppl) table for EVERY number in the draft. Includes the one computation:
  overlap(U_unt 24-FT invariant core, g2b census core32) per layer/type vs the matched-rotation
  null (CPU, banked banks). Frozen rule: SAME-OBJECT iff median Jaccard ≥ 0.5 at the paper's
  sites AND above the rotation null's p95; else DISTINCT. Output verdict per paper section:
  ALIGNED / MULTI-SUBSTRATE / MISALIGNED. This is the MDE because its outcomes force different
  papers: SAME-OBJECT → bridging sentences suffice; DISTINCT → GB-2 becomes mandatory and §4–5
  re-anchor.
- **GB-B † re-derivations.** Existence z (banked prose says ≈ −412 at 75/75 — recompute), the
  114× mid-σ geometry, FUNC (+49/+2.1/+1.1, 17/18, BH p=0) from its result artifact, the
  λ32/λ31 knob numbers, and the ERLANGEN delivery pair — recompute on the 24-FT core or scope
  the §-C sentence to "same-class consensus cores." Every cleared row deletes its † in both
  paper sources.
- **GB-C Prior-art + bibliography resolution.** Every `[?]`/note-flagged bib entry resolved at
  the source; the naming note vs arXiv:2603.17771; delta paragraphs vs arXiv:2608.05136 and
  arXiv:2410.17174; Balles & Hennig ID; the "HOPE (Mobahi & Bartlett)" claim verified or dropped;
  sink structural-origin/survey items; DARWIN outlier-mobility numbers verified at artifact
  (they defend against the outlier-reduction attack, which also threatens THIS paper's §7).
- **GB-D MENDEL-consistency audit.** Sweep every draft sentence against MENDEL verdicts: no
  contradiction may survive unstated. Fold in: the MN-6 LoRA generality sentence
  (`results/mendel_mn6_v1`); the estimator declaration (per-window 4.97× vs corpus 5.95× — §3
  states which it quotes); AM-1's VOID token + qualifier traveling per g1_metrics; the MN-2
  "below even the energy-matched band" avoidance-is-active sentence as an optional strengthener,
  substrate-tagged.

### Wave 1 — alignment + upgrade cells (the only compute; ≤6 GPU-h total)

- **GB-1 [gated GB-A=DISTINCT, else skipped] The alignment cells.** On PG1/gemma-2b and the
  24-FT invariant core: `energymatched32`, `specmatched32`, `haar32×3`, `bottomsigma32`,
  `topenergy32` (positive control), 98-window-paired protocol mirroring AM-1's design verbatim.
  Population: the paper's primary object. Frozen rule: INVERSION-HOLDS iff energy-matched cost
  exceeds core's with disjoint 95% CIs; REVERSED iff core ≥ energy-matched; else AMBIGUOUS.
  H_14B-only lives or dies here. (~2 GPU-h on a 2B model.)
- **GB-2 Reader gain at 14B.** CPU range-read of the 14B q/k weights + banked census banks →
  the gain table on the substrate that already has banked deletion costs. Makes GB-4 possible
  on one substrate.
- **GB-3 AM-1b hardening.** Spectrum-matched control re-run with ≥3 draws + CIs at both sites,
  on its own (14B) substrate. Upgrades the paper's A6 row from exploratory-single-run.
- **GB-4 The two-factor surface.** Fit cost ≈ f(removed energy × reader gain) on one substrate
  (14B: banked costs + GB-2 gains), predict a HELD-OUT bank never used in fitting. Frozen rule:
  LAW iff held-out |error| < energy-alone baseline's with a bootstrap CI clear of parity; else
  CURVE (paper §5 stays qualitative; stated plainly). Claim-type discipline: LAW requires the
  held-out test — a fit alone is a curve.
- **GB-5 [rider, free] RMSNorm-account test.** Does per-coordinate reader gain track the
  ‖γ‖/rms(x) bound (Chen et al. Thm 2)? Banked activations + weights, CPU. Consistent-with
  support for §5's mechanism sentence; no frozen claim rides on it.

### Wave 2 — editorial (blocked on Wave 0; GB-1/3/4 folded as they land)

- **GB-6 Rewrite to post-audit truth.** One primary object throughout OR the explicit
  substrate table in §2 with every number substrate-tagged — whichever GB-A's verdict dictates.
  Integrate Wave-1 results; delete every cleared †; the claim-type key applied per section
  (existence / comparison / mechanism / law each carrying its own evidence discipline).
- **GB-7 The gauntlet.** (a) Blind different-model score under the paper-evaluation skill
  (target: SOLID floor, named swing observations); (b) adversarial critic pass on the paper
  itself (every number → artifact, every citation → claim-level check); (c) figure regeneration
  + `make verify-draft` + venue lints. Findings loop into GB-6 once; a second full loop
  requires a named cause.
- **GB-8 Release engineering.** Artifact manifest with content hashes; a reproduction script
  (fetch manifest → `make figures` → `make draft`); data/license statement (the 24-FT family's
  HF provenance); arXiv metadata (cs.LG primary, license choice); upload set = `out/arxiv.tex`
  + figures + bib. `make arxiv` passing lint-provenance is the program's exit criterion.

### Wave 3 — gated upgrades (non-blocking for submission)

- **GB-9 [pre-registered before any data look] k=8 co-location confirmation.** MN-13's
  registered ladder flip tested on held-out cells/hops at k=8 ONLY, rule frozen first
  (CO-LOCATED iff the k=8 contrast clears zero on the held-out set). Lands → one kernel
  paragraph enters the paper; dies → registered observation stays an observation.
- **GB-10 Fora energy-matched decomposition.** The §6 prediction made real — post-submission
  target, tracked but never blocking.

## 4. Data + controls

Data: banked S3 artifacts only (SHACKLETON r_v1a_14b rows, census banks g2b/14b, U_unt banks,
AMUNDSEN verdict JSONs, MENDEL mn6/g1 outputs); GB-1's corpus = AM-1's frozen 98-window corpus
recipe on PG1. Controls per claim: positive control (topenergy32 reproducing its banked cost)
inside every ablation arm; the rotation null inside GB-A; haar + bottomsigma anchors in every
cost/gain table; held-out split frozen before GB-4's fit; GB-9's rule frozen before any k=8
look. Numeric firewall: 14B and g2b numbers never pooled — ratios compared, values never.

## 5. Threats to validity

| Threat | Effect | Mitigation |
|---|---|---|
| the two cores are similar but not identical (0.3–0.5 overlap) | neither SAME-OBJECT nor cleanly DISTINCT | GB-A's AMBIGUOUS band pre-named → paper takes the multi-substrate structure (the honest default) |
| GB-1 reverses the inversion on the invariant core | §3 headline dies on the primary object | pre-named: paper re-scopes to the 14B substrate + class question; H_14B-only is a co-equal outcome |
| held-out bank too few points for GB-4 | LAW unfalsifiable | pre-check: ≥6 banks with cost+gain else GB-4 auto-CURVE, disclosed |
| prior-art sweep finds a scoop of the inversion | novelty leg falls | report it; the paper's protocol + cross-substrate evidence remains; related work rewritten |
| editorial loop oscillates | never ships | one loop by default; second loop needs a named cause; third = escalate to owner |

## 6. Budget + sessions + exit

### Compute placement (explicit; one arm on vast.ai, with its reason)

| Arm | Where | Why |
|---|---|---|
| GB-A/B/C/D, GB-4, GB-5 | pg CPU (r7i/m7i-2xlarge class) | banked-artifact reads + fits; S3-adjacent; laptop is control plane only |
| GB-2 (14B reader gain) | pg CPU | a range-read of 14B q/k weight shards + banked banks; no GPU needed |
| GB-1 (invariant-core inversion, PG1 2B) | **pg GPU, g6e.2xlarge** | PG1's instruments live in `infra/pg`; a 2B model fits the house default path; nothing about this arm depends on the vast harness |
| GB-3 (AM-1b replication, 14B) | **vast.ai, SHACKLETON harness** | REPLICATION REQUIRES ENVIRONMENT IDENTITY: the banked AM-1/AM-1b rows it must be CI-comparable to were produced by this harness's `v1_ablation` cell family on its baked image, and bf16 forwards are container-nondeterministic (house lesson: compare only within one environment). Re-porting a 14B path to pg would make the replication confound environment with draw. Same cell, same image, same substrate, ~$0.20; watch-block + reaper bounds per infra v2. |
| GB-9 (k=8 held-out) | pg CPU | banked MENDEL cells |

Rule: if GB-3's harness or image is unavailable at freeze, the arm does NOT silently move to
pg — it re-scopes to BLOCKED-WITH-UNLOCK, because an environment-mismatched "replication" is
not a replication. No other GUTENBERG work may run on vast.ai.

**Scheduling: GB-3 dispatches IN PARALLEL at session-1 start.** It depends on no Wave-0 gate
(it replicates banked rows on its own substrate; GB-A's verdict cannot change its design), and
vast.ai and pg are independent providers with no quota contention. Dispatch order at S1 open:
(1) GB-3 rental request goes out first (vast queue/rental latency is the long pole), (2) Wave-0
CPU gates run on pg while it provisions, (3) GB-1 dispatches on pg the moment GB-A returns
DISTINCT. Wall-clock target: all compute lands inside session 1.

≤6 GPU-h (GB-1 ~2, GB-3 ~1, slack 3), rest CPU on banked artifacts; ≤$10 total. Two chartered
sessions: S1 = Wave 0 + Wave 1 dispatch; S2 = Wave 2 (+ GB-9 if S1 finished early). Exit
criterion: `make arxiv` builds green (all † and [?] gone) + the gauntlet's blind score banked +
the submission set staged. Out of scope, tracked elsewhere: MERCATOR critic (Paper II), the
COPERNICUS relay unlocks, MN-19 (which gates the MECHANISM paper, not this one — Paper 1's §-
provenance cites only critic-passed arms and defers the mechanism).

## 7. Prediction grid — registered pre-freeze, FILLED at unblinding 2026-08-19

Filled 1:1, whatever landed. `p` is the director's pre-freeze confidence.

| Arm | Prediction | p | Outcome | Verdict |
|---|---|---|---|---|
| GB-A | DISTINCT objects, MULTI-SUBSTRATE verdict | 0.6 | **DISTINCT** (median subspace Jaccard 0.0586 vs rotation-null p95 0.0080; 18/18 layers above the floor) | **LANDED** |
| GB-1 | INVERSION-HOLDS on the invariant core | 0.65 | **INVERSION-HOLDS** (E/C 2.902 [2.738, 3.084], disjoint CIs, cheaper 98/98; and 2.025 at the q+k site) | **LANDED** |
| GB-3 | AM-1b survives with CIs | 0.8 | **AM1B-CONFIRMED** — fresh-draw S/C 5.172 [4.382, 6.068], CI excludes 1; reproduction gate passed on 10 banked arms at rel ≤ 1e-3 on a fresh host | **LANDED** |
| GB-4 | CURVE, not LAW (held-out miss) | 0.55 | **CURVE** — but via the auto-CURVE branch (33.5% replicate discards on one near-degenerate arm), not via a clean held-out miss | **LANDED on the token, for an instrument reason as much as a scientific one** |
| GB-5 | gain tracks the γ/rms bound in rank, not magnitude | 0.6 | **it does not track at all**: median ρ(gain, (1+γ)²) = −0.459 with the sign unstable across layers (+0.78 to −0.85) | **MISSED** |
| GB-9 | k=8 co-location does NOT confirm held-out | 0.55 | **untestable on banked data** — per-cell k=8 rows were never written (k=32 only; the rung exists as a pooled aggregate). BLOCKED-WITH-UNLOCK, split frozen with no outcome read | **VOID (not the predicted axis)** |
| GB-7 blind score | SOLID (not ENDURING) at first pass | 0.7 | **SOLID, 19/24** — "one pre-registered test away from ENDURING", that test being GB-4 | **LANDED** |
| GB-A2 (post-freeze, AM-0.6.1) | no pre-freeze prediction; rule frozen before the datum | — | **CEILING-CLEAR** — halves 0.307, GB-A 0.059, chance 0.008; preflight reproduced the banked core at J = 1.00000 | recorded |
| GB-2c (post-critic) | no pre-freeze prediction; three-branch rule frozen before the run | — | **MECHANISM-DIRECTIONAL** (twin reads 2.232× the band vs a 2.902× cost ratio; ~75% of the log gap; outside the CI) | recorded |

Director calibration, stated plainly: **5 landed, 1 missed, 1 void, 2 unpredicted-but-recorded.**
The miss (GB-5) was the arm predicting our OWN proposed mechanism would hold in rank; it did not,
and the refutation is in the paper. GB-9's void is an artifact-provenance failure in an upstream
program, not a wrong prediction about nature. GB-4's CURVE landed as predicted, but honesty
requires the qualifier: the rule fired through its degenerate-arm guard rather than through the
held-out comparison it was written for, so the prediction was right about the outcome and the run
was not a clean test of it.

Two outcomes nobody predicted, and both changed the paper more than the predicted ones:
- The reader-gain attenuation on the PRIMARY object is mild (0.72×, not 0.13×) — the famous
  number belongs to a neighbouring object. Found only because the blind reviewer forced the
  measurement.
- The apparent opposite-sign prior art (Ruscio et al. 2026) dissolves under its own
  energy-normalized statistic, turning a novelty threat into external evidence for §6's method.

## 8. Reuse ledger (re-verified at the artifact at freeze, 2026-08-19)

| Surface | Status |
|---|---|
| `infra/pg/conserved_core_probes.py::energy_matched_subspace` (:237, tol/resample) | REUSED — surface re-verified at freeze; the silent closest-attempt fallback is mitigated by the caller-side realized-energy assert (kept in every GUTENBERG use) |
| SHACKLETON v1 ablation cell (`infra/vast/cells/v1_ablation.py`) | REUSED — it ALREADY carries energymatched32/specmatched32 (AM-1 additions; the draft row was stale); GB-1 port = `jobs/gutenberg_gb1.py`; GB-3 additions (seed_offset/qk_rider/extended_shares/bank_vectors) committed with defaults byte-preserving banked behavior |
| `amundsen_reader_gain.json` generator | **NEW** — never committed (commit 1589038a banked artifact only); reimplemented as `jobs/gutenberg_gb2.py` behind the g2b reproduction gate (AM-0.5.4) |
| U_unt 24-FT banks | FOUND — `results/copernicus_a1_banks/out/a1_banks.npz` (manifest_sha256 ca2aa04b…, per-bank sha256 asserted at every use) |
| g2b/14b census banks | VERIFIED on S3 — g2b 36 files (18L × core/anti); 14b `shackleton_census14b_banks/out/banks/` |
| paper build (`papers/highenergy-lowgain/` + `infra/paper/paper.mk`) | REUSED — rebuilt green at freeze (`make draft`) |
| GB-A overlap computation | NEW — `gutenberg_core.py` + `jobs/gutenberg_gba.py`; dry-run green (all verdict branches reachable) |
| GB-4 fit + held-out harness | NEW — `gutenberg_core.two_factor_analysis` + `jobs/gutenberg_gb4.py`; dry-run green (LAW, CURVE, auto-CURVE, exclusion and fail-loud branches all reachable on synthetic cost/gain) |
