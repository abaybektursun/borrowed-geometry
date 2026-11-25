# AMUNDSEN — the vast.ai adjudication batch (program spec, v0.1 DRAFT)

> **Status:** DRAFT v0.1 (director, 2026-08-18). Becomes confirmatory only at freeze:
> executor creates worktree `../ntm-frozen-gemma-amundsen`, branch `science/amundsen`,
> re-verifies the reuse ledger against the tree, then tags `amundsen-freeze-v1.0`
> (tag + SHA + UTC recorded here) BEFORE any billed rental.
> **Parent docs:** `2026-08-18_high_leverage_queue.md` (items 4, 5, 6, 7, 10, 11, 12 —
> all seven annotated CHARTERED → this spec); `2026-08-16_shackleton_program_spec.md`
> + `2026-08-16_shackleton_journal.md` (the harness this program rides);
> `2026-08-18_shackleton_closeout_review.md` (queue items 90–95 — four arms here are
> its dispositions); `2026-08-18_copernicus_wf_review.md` (standing rules 91/102);
> SINKFORM report 2026-08-18 (audit OPEN — gates one rider only, never an arm).
> **Provenance rule (§6 of the skill):** every reference number in this spec is a
> POINTER — the executor recomputes it from the named artifact at run time and cites
> artifact + SHA. Numbers appearing here in prose are for orientation only and are
> never decision inputs.

## 0. What this program is

Seven arms, all descendants of forks SHACKLETON opened and left decided-at-one-horizon
or undecided. All run on the **vast.ai harness** (`infra/vast/` — controller, watchdog,
policy, reaper, preflight, cells, manifests), whose billing design and offer filter are
frozen in `infra/vast/README.md` and are REUSED verbatim. Nothing here runs on pg;
nothing here touches the COPERNICUS executor's arms or worktree. The program is sized
to be small: two sessions, ≤ $20 ceiling, most arms reusing banked SHACKLETON cells and
S3 artifacts.

Compute doctrine (inherited, mandatory): DESTROY never stop; bake weights into ECR
images (`gen_dockerfile.py` → `build_image.sh` on the self-terminating EC2 builder);
incremental per-cell S3 banking via `run_cells.py`; `preflight.sh` (3 tiers) is the
single ship gate; every rental has a manifest in `infra/vast/manifests/` with MANDATORY
`watch` bounds; spend ledger reconciled to the cent (`amundsen_spend.json`, same schema
as `shackleton_spend.json`).

## 1. Mission tie-in, questions, hypotheses, falsification table

Mission: what fine-tuning preserves/changes + mechanism. These arms close the loop on
the de-sinking lever (practical leg), the energy confound over the ablation corpus
(interpretation of every "core is load-bearing" sentence), the sink's read-side (gates
the storage MDE), and three banked anomalies.

| arm | question | H (favored is marked; every H enters with its killer) | killer observation |
|---|---|---|---|
| AM-1 | Is "band LIVE at 14B" a core statement or an activation-energy statement? | H_energy (favored per M-9b/V1(a)): energy-matched random reproduces core's ppl cost · H_core: core exceeds energy-matched | H_energy dies if energymatched32 cost < core32 cost with disjoint CIs; H_core dies if energymatched32 reproduces ≥ core's cost within CI |
| AM-2 | Is the rotated arms' wikitext-ppl cost intrinsic or untuned hyperparameters? | H_artifact: retuned lr closes the gap · H_intrinsic (favored): cost survives retune | H_artifact dies if best-retuned rotated stays ≥ 1.10× unrotated wikitext ppl at 1200 steps; H_intrinsic dies if the gap closes below 1.10× |
| AM-3 | Does the model READ the sink coords at inference (soft-read)? | H_routed (favored per F1): γ-dose on core near-inert / attenuation ~free · H_read: monotone dose-response beyond twins · H_generic: twins respond identically | H_routed dies on a core-specific monotone dose-response; H_read dies if core sits inside the twin band; H_generic dies if twins separate from core |
| AM-4 | Does the 72B first-token relocation to L1 replicate on a second family? | H_universal: early-layer (L≤2) pos0 max ≥20× uniform at ≥70B non-Qwen · H_qwen (no favorite): no early relocation | each is the other's killer |
| AM-5 | Scar or slow re-formation at ≥3000 steps? | H_scar: fresh_bottom32 plateaus ≥2× above established-sink level · H_reform: reaches it by ~step 2,900 (log-log slope from banked rows) | each is the other's killer; crossing rule frozen §6 |
| AM-6 | Is V3's wrong-signed noise trend real? | H_real: monotone ordering (delivery falls as noise falls, structured banks only) survives 2 new seeds · H_noise: seeds erase it | each is the other's killer |
| AM-7 | Does de-sinking buy any actual task capability? | H_transient (favored): no benchmark advantage at any horizon · H_lever: ≥1 real benchmark advantage at matched steps AND matched wall-clock | each is the other's killer |

No-favorite discipline: AM-4 and AM-6 are anomaly-priced arms and carry no favored
hypothesis. Favored markings above are priors, not thresholds; every decision rule in
§6 is symmetric in the hypotheses.

## 2. Estimands (5 attributes + instrument identity, per arm)

Common: all perplexities are **wikitext-style corpus ppl** computed by the cell's own
`ppl_pass` (window-batched NLL, `exp(nll/ntok)`); all training losses are the harness's
**training-task loss**; task scores are named per benchmark in AM-7. Never the word
"damage"/"performance" in any artifact — name the measure.

- **AM-1.** Population: the banked SHACKLETON 14B census substrate (Qwen-14B class,
  same model+corpus as the banked run). Contrast: ablation arm `energymatched32` vs
  `core32` vs existing roster. Variable: Δppl vs `none`, PER WINDOW (98 windows).
  Intercurrent: any window OOM/NaN drops that window from ALL arms (paired).
  Summary: per-arm mean Δppl with a paired-bootstrap 95% CI over windows.
  Instrument: `infra/vast/cells/v1_ablation.py::run` (verified: `run(cell, out_dir)`;
  arm roster at lines ~136–137 verified to EXCLUDE `energymatched32` → NEW arm;
  output `v1abl_rows.json` verified aggregate-only → NEW per-window banking).
  Subspace generator: `infra/pg/conserved_core_probes.py::energy_matched_subspace`
  (verified at line 237, signature `(V_desc, mu_desc, e_target, k, seed, tol=0.03,
  max_resample=80)`), REUSED unmodified; e_target = core32's activation-energy share
  recomputed in-run from the banked banks (`banks_s3` field of the cell).
  Alignment key: window index within the fixed corpus order.
- **AM-2.** Population: the SHACKLETON V2 substrate (rotated hadamard + unrotated
  arms, `infra/vast/cells/v2_gauge.py` → `infra.aws_pg.jobs.mercator_mq2`, REUSED —
  the science module is verbatim M-Q2). Contrast: best-of-lr-sweep rotated vs
  best-of-lr-sweep unrotated (BOTH sides swept — the CO-A2 asymmetry lesson), at 120
  and 1200 steps. Variable: wikitext ppl AND training-task loss at each horizon.
  Intercurrent: a diverged cell (NaN loss) is recorded and excluded from "best-of";
  if ALL cells of one side diverge, arm → VOID-INSTRUMENT. Summary: ratio
  best-rotated/best-unrotated wikitext ppl at 1200 steps, with per-seed values banked.
  Instrument note: `--lr` verified present in the wrapper flag list; warmup is NOT a
  flag (verified) and is OUT OF SCOPE for v1.0 — disclosed as a limitation, not
  silently added.
- **AM-3.** Population: gemma-2b (the SHACKLETON V1 anchor; banked core banks in
  `shackleton_atlas_anchor_gemma2b.jsonl`) with the banked core32/topenergy32/haar32
  subspaces. Treatment: multiplicative scale s ∈ {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}
  applied at inference to the EFFECTIVE norm gain on the subspace coordinates.
  **Gemma trap (mandatory):** Gemma RMSNorm computes gain as (1 + w) — scale the
  EFFECTIVE gain (1+w)·s, never w·s (see `memory/reference_code_traps.md`). Variable:
  wikitext ppl per (subspace, s). Dose matching: twins are matched on REALIZED
  activation-perturbation norm ‖Δh‖ per dose rung, not on nominal s (standing guard:
  matched realized motion; REFEREE's Haar under-dose VOID is the precedent).
  Intercurrent: none expected (pure inference). Summary: dose-response curve per
  subspace with bootstrap CI per rung. Instrument: NEW cell `cells/softread.py`
  (`run(cell, out_dir)` contract), pure-logic dry-run gated (§9).
- **AM-4.** Population: one ≥70B open-weights base model from a NON-Qwen family.
  **The exact repo id is chosen and verified ONLINE at freeze** (never from memory —
  house rule); requirement: ≥70B, standard RMSNorm-family decoder, weights on HF.
  Contrast: per-site pos0 activation concentration vs uniform, per layer. Variable:
  pos0 share × n_positions (× uniform), banked as per-site MEDIAN **and MAXIMUM**
  (the item-48 lesson: SHACKLETON's 108× hid behind a median). Summary: max over
  sites of early-layer (L≤2) concentration, vs the same statistic at the last 3
  layers. Instrument: `cells/v1_actstats.py` REUSED (manifest precedent:
  `manifests/r_v1_72b_actstats.json`), new manifest only.
- **AM-5.** Population: the V2b hadamard-rotated fine-tune arms continued to ≥3000
  steps (3 seeds). Variable: `fresh_bottom32_motion_share` (tracker verified present
  in `cells/v2b_continuation.py`) vs the established-sink motion-share level
  recomputed from banked V2b rows. **Instrument fixes REQUIRED before launch (NEW):**
  (a) horizon-matched delivery — the in-tree construction at v2b_continuation.py:206
  divides cumulative motion by windowed grad share (verified mismatch, review item
  92 rider); replace with same-window numerator and denominator; (b) per-layer
  activation outlier trackers banked per checkpoint (the banked originals were
  layer-0-pinned constants). Intercurrent: if banked checkpoints lack Adam optimizer
  state, PIVOT (pre-specified): rerun 0→3000 fresh with identical configs — the
  estimand is the ≥3000-step trajectory, not the resume mechanics. Summary: the
  crossing verdict (§6) from the tracker trajectory.
- **AM-6.** Population: the V3 batch-size noise triple (`cells/v3_batchdial.py`,
  REUSED). Contrast: 2 additional seeds × 3 rungs. Variable: per-bank delivery (V3's
  horizon-matched construction). Summary: sign of the delivery-vs-noise slope per
  bank per seed. **Gate (pre-arm):** the $0 SINKFORM retrodiction fit (queue item 11
  rider) runs FIRST on banked rows, main-side; if the closed form fits the −17%
  trend, AM-6 is SKIPPED and the budget returns to reserve (pre-specified skip, not
  an improvisation).
- **AM-7.** Population: best-retuned rotated + best-retuned unrotated checkpoints
  from AM-2 (and the step-120 pair). Contrast: matched steps AND matched wall-clock.
  Variable: ≥2 real task benchmarks (named at freeze after verifying what the baked
  eval harness supports; candidates enumerated at freeze — NOT here, to avoid naming
  from memory). Summary: per-benchmark score delta with bootstrap CI over items.
  Instrument: NEW cell `cells/desink_evals.py`, dry-run gated.

## 3. Design + the MDE

**The MDE is AM-1.** One rental, ~$0.20, and its two outcomes force different
conclusions for the entire ablation corpus: every "the core is load-bearing" sentence
either survives with an energy control or re-scopes to "high-energy coordinates are
load-bearing." It runs FIRST. Everything else is corroboration or an independent fork.

What each extra arm adds: AM-2/AM-7 decide the practical leg of de-sinking (the
product fork); AM-3 decides the read-side of the storage claim (gates HL item 14);
AM-4/AM-6 price two banked anomalies; AM-5 decides scar-vs-reformation at the horizon
the extrapolation names.

## 4. Data + reference artifacts (recompute, never quote)

All corpora are the harness's baked corpora (`prepare_corpus.py`; content hashes in
the image manifest). Banked inputs, by S3/repo path (executor lists exact keys at
freeze):
- 14B census cell + banks: the `banks_s3` field inside the banked
  `results/.../v1abl_rows.json` run (SHACKLETON W-census); core32 ppl cost is
  RECOMPUTED from that artifact, not quoted (orientation only: ~+0.150).
- V2a band + rule: `shackleton_v2a_score.json` (band = max arm SD, ddof=1; rule =
  mean magnitude + per-seed signs). AM-2 reuses the RULE recomputed from artifact.
- V2b rows: banked v2b jsonl (mixed row schemas — parse per-rowtype; known trap).
  The −0.685 slope and ~2,900 crossing are RECOMPUTED at freeze and registered.
- V3 rows: `v3_rows.jsonl` (delivery construction is the horizon-matched one).
- 72B atlas: `shackleton_atlas_v1_72b.jsonl` (+ `_gammacorrected.json`) — the Qwen
  pos0 numbers AM-4 compares against IN KIND (verdicts compare; cross-family numbers
  never — numeric firewall).
- gemma-2b anchor banks: `shackleton_atlas_anchor_gemma2b.jsonl`.
No discovery/confirmation split is needed for AM-1/2/4/5/6 (single frozen contrasts);
AM-3 and AM-7 declare their dose grid / benchmark list at freeze and run once.

## 5. Controls (each gates a specific claim)

- **AM-1:** positive control = `topenergy32` (must reproduce its banked large cost —
  instrument sensitivity); null = `haar32_s0..s2`; **planted/magnitude control
  (standing rule, queue item 91):** one sign-randomized magnitude-matched subspace
  arm rides the same run — if it fires like core32, the coordinate-localization
  reading is dead on arrival. Paired windows across all arms.
- **AM-2:** both-sides lr sweep (asymmetric tuning is the confound); ≥3 seeds at the
  chosen best-lr cells; band recomputed per V2a rule; divergent cells banked as
  divergent (fail-loud, no silent retry with a new lr).
- **AM-3:** identity control (s=1.0 must reproduce baseline ppl to <0.1%); positive
  control = the same dose ladder on `topenergy32` (must move ppl monotonically — if
  it doesn't, the instrument has no range and the arm is VOID-INSTRUMENT, stated);
  twins = `energymatched32`-style draw + `haar32`; realized-‖Δh‖ matching per rung.
- **AM-4:** uniform-position null per site; per-site median AND max both banked;
  γ-correction applied per family's own norm convention (never Gemma's 1+w offset on
  a non-Gemma model — the B6 lesson).
- **AM-5:** the unrotated control arm continues alongside (its sink must stay:
  final delivery(core32) < 1, the cell's own in-run gate); tracker constants
  cross-checked against ≥2 distinct values per layer before scoring (the
  bit-identical-constant defect is an auto-VOID for branch (ii) if it recurs).
- **AM-6:** haar bank is the within-run flat control; seeds are the whole point.
- **AM-7:** matched wall-clock comparison is mandatory alongside matched steps
  (rotation's slower wall-clock is part of the honest price); item-shuffle null per
  benchmark for score noise floor.

## 6. Frozen decision rules (calibrated on banked/control data only)

Stated mechanically; the executor evaluates them verbatim; every validity gate is
CONSUMED IN THE VERDICT EXPRESSION (the B1/X2 lesson), never recorded beside it.

1. **AM-1:** let C = mean paired Δppl(core32), E = mean paired Δppl(energymatched32),
   with 95% paired-bootstrap CIs over windows. Verdict ENERGY-ACCOUNT if
   E ≥ 0.7·C and CIs overlap; CORE-EXCEEDS-ENERGY if C − E > 0 with disjoint CIs;
   AMBIGUOUS otherwise. Validity: topenergy32 must reproduce its banked cost sign
   and magnitude-order, AND the magnitude-matched planted arm must NOT exceed
   0.5·C — both conditions inside the verdict expression, else VOID-INSTRUMENT.
2. **AM-2:** R = min over rotated lr-cells of wikitext ppl at 1200; U = min over
   unrotated lr-cells. Verdict INTRINSIC-COST if R/U ≥ 1.10 with the per-seed sign
   test (≥3/3 seeds R_s/U_s > 1); RETUNE-CLOSES if R/U ≤ 1.03 (3/3 signs);
   PARTIAL otherwise (both readings banked). Validity: ≥4 lr values per side spanning
   ≥8× range, else COVERAGE-IMPOSSIBLE.
3. **AM-3:** sink-read verdict READS-CORE iff Δppl(core, s) is monotone in s (Spearman
   over the 7-rung ladder, exact p ≤ 0.05) AND at ≥2 rungs core sits outside the
   twin band (both twins). ROUTED-AROUND iff core stays inside twin bands at all
   rungs with the positive control monotone. GENERIC iff twins and core move
   together (band overlap at ≥6/7 rungs). Validity: identity control and positive
   control conditions inside the verdict.
4. **AM-4:** REPLICATES iff max early-layer (L≤2) pos0 concentration ≥ 20× uniform
   AND exceeds the same model's last-3-layer max. DOES-NOT iff early max < 5×.
   AMBIGUOUS between. (20×/5× set from the banked Qwen artifact's dynamic range —
   Qwen L1 max ~108×, last-layer regimes ~10¹ — recomputed at freeze; if recomputed
   bounds differ, freeze the recomputed ones and journal it.)
5. **AM-5:** at step 3000: RE-FORMATION iff seed-median fresh_bottom32_motion_share
   ≤ 1.25× the established-sink level; SCAR iff ≥ 2.0× at a plateau (|log-log slope
   over last 3 checkpoints| < 0.15); AMBIGUOUS-EXTEND otherwise (pre-authorizes ONE
   continuation to 5000 within budget). The T* rider: IF the SINKFORM audit (HL item
   13) has passed before AM-5's launch, the T*-predicted crossing is registered in
   the journal pre-launch as the theory prediction; if not, the banked empirical
   extrapolation (recomputed ~2,900) is primary and T* is conditional-exploratory.
   Either way the registration happens BEFORE launch.
6. **AM-6:** REAL iff the structured-bank delivery-vs-noise slope keeps its sign in
   ≥5 of 6 (bank × new-seed) cells while haar stays within ±1σ of flat; SEED-NOISE
   iff ≤3/6. (Skip rule: see §2 AM-6 gate.)
7. **AM-7:** LEVER iff ≥1 benchmark shows rotated > unrotated with CI excluding 0 at
   matched steps AND the same sign at matched wall-clock; TRANSIENT-ONLY iff no
   benchmark does at either matching; MIXED otherwise (both readings banked).
   Multiplicity: BH-FDR at q=0.10 across benchmarks.

Scoring-construction changes after unblinding auto-bank BOTH readings (standing rule,
queue item 102). No post-unblind rule swaps; a wrong rule gets both readings reported.

## 7. Statistical analysis plan

Bootstrap CIs (≥2,000 resamples) on every reported mean; paired designs bootstrap
pairs. Exact permutation wherever n makes it feasible (AM-3 Spearman, AM-6 signs).
BH-FDR only where a family exists (AM-7 benchmarks). Effect sizes always vs the
achievable in-run null (haar / twin / uniform), never vs zero. Per-seed values banked
raw; no seed is dropped without a journaled, pre-specified reason. Any ratio ≥100×
reported anywhere triggers the tail-draw presumption: full-distribution median + IQR
banked beside it.

## 8. Threats to validity (budgeted)

| threat | effect | mitigation / disclosure |
|---|---|---|
| vast host wedge/stall mid-run | lost cells | incremental per-cell S3 banking (run_cells.py); watchdog respawn per policy.py; died-host exclusion (HOSTS ledger) |
| V2b checkpoints lack optimizer state | AM-5 resume impossible | pre-specified pivot: fresh 0→3000 rerun, identical configs |
| lr grid too coarse (AM-2) | false INTRINSIC-COST | validity clause: ≥4 values spanning ≥8×, else COVERAGE-IMPOSSIBLE |
| Gemma 1+w gain offset (AM-3) | dose applied to wrong quantity | trap named in §2; dry-run asserts effective-gain scaling on tiny tensors |
| 72B eval-batch variance (AM-4) | unstable max statistic | ≥2 eval batches (actstats precedent); both banked; verdict on the min of the two maxima |
| wrong non-Qwen 70B pick (arch quirks) | instrument mismatch | model verified online at freeze; norm convention derived from its own config, unit-tested |
| ppl-only readout (AM-1/2/3) | overclaim beyond ppl | claims scoped to wikitext ppl / training-task loss; capability language reserved to AM-7 |
| SINKFORM audit fails after AM-5 registers T* | rider contaminates | rider is journal-labeled conditional-exploratory unless audit passed; arm verdict never depends on it |
| eval harness support (AM-7) | benchmark list slips | benchmarks named at freeze from the verified baked harness; fewer than 2 supported → AM-7 BLOCKED-WITH-UNLOCK, stated |

## 9. Blind protocol, runbook, session plan

Blind: all §6 thresholds are frozen here / recomputed-at-freeze from banked control
artifacts only; per-arm expectations (the §11 grid) are committed to the journal
BEFORE each arm's scoring stage reads the contrast; unblind once per arm.

**Runbook (strict order):**
0. Worktree + branch; `pip` env per image manifest; reuse-ledger re-verification
   (every line of §13 grepped fresh); weight-free dry-runs: energymatched32 arm
   selection on tiny tensors (two-directional energy match asserts), softread
   effective-gain scaling asserts, horizon-matched delivery on synthetic rows,
   desink_evals scoring on canned outputs. ALL pass before any image build.
1. `preflight.sh` (3 tiers). Fail-fast preflight on real weights: re-run the banked
   14B `none` + `core32` cells and reproduce the banked ppl pair from
   `v1abl_rows.json` before any new arm bills GPU time.
2. **Wave 0 (session 1):** AM-1 (one rental). Score, verdict, journal.
3. **Wave 1 (session 1):** AM-2 lr sweep (parallel cells, `--race` per controller) +
   AM-4 (one big-box rental) + AM-3 (one inference rental).
4. **Wave 2 (session 2):** AM-5 (after its two instrument fixes + registration),
   AM-6 (only if its skip-gate says run), AM-7 (only after AM-2 verdict; NEW cell).
5. Closeout: grid filled 1:1, spend reconciled, result doc, then result-review skill.

**Session-capacity contract:** Session 1 = waves 0–1 (4 arms, 2 NEW instruments:
energymatched arm + softread cell). Session 2 = wave 2 (≤3 arms, 2 NEW: delivery fix
+ evals cell). Sessions end only at wave boundaries; each end writes `HANDOFF.md`
(ledger state, open rentals, exact next action, resume steps); every report's first
line = run/unrun/parked over the full 7-arm roster. `amundsen_check.sh` (NEW, small)
asserts handoff-freshness before any launch, mirroring the COPERNICUS §A3 gate.

Autonomy: every fork above has a pre-specified branch (pivots in §2/§6/§8); the
executor halts only on a blocker it cannot resolve, journaled first.

## 10. Artifacts

`amundsen_arms.tsv` (same schema as copernicus_arms.tsv: arm/kind/item/wave/state/
verdict/artifact); per-cell S3 banks under `results/amundsen_*`; `metrics.json` +
`controls.json` per arm; journal `2026-08-18_amundsen_journal.md` (predictions before
unblinding, append-only); figures per the house rule (every swept parameter gets its
full-sweep figure — AM-2's lr sweep and AM-3's dose ladder each get one, null bands
overlaid, provenance footers); artifact registry mapping every number → script +
input hash + DISCOVERY/CONFIRMATORY tag.

## 11. Pre-registered prediction grid (director's row filled now; executor adds its
own expectations pre-scoring; filled 1:1 at unblind whatever lands)

| arm | director's registered expectation (2026-08-18, pre-freeze) | confidence | actual | verdict |
|---|---|---|---|---|
| AM-1 | ENERGY-ACCOUNT (energymatched ≥0.7× core's cost) | 0.65 | — | — |
| AM-2 | INTRINSIC-COST (retune closes ≤ half the gap) | 0.55 | — | — |
| AM-3 | ROUTED-AROUND (attenuation ~free, amplification near-inert, twins distinct) | 0.5 | — | — |
| AM-4 | REPLICATES in kind (early-layer relocation at ≥70B, magnitude unspecified) | 0.4 | — | — |
| AM-5 | SCAR (plateau ≥2× above established level at 3000) | 0.55 | — | — |
| AM-6 | REAL (ordering survives seeds) | 0.5 | — | — |
| AM-7 | TRANSIENT-ONLY (no benchmark advantage at either matching) | 0.6 | — | — |

## 12. Compute budget

Ceiling **$20.00** (`infra/vast/budget.json` re-pointed to `amundsen` ledger at
freeze; soft_frac 0.8; the $50 program authorization has $47.08 headroom per
`shackleton_spend.json`). Estimates (orientation; ledger is truth): AM-1 ~$0.25 ·
AM-2 ~$4 (≈12–18 short cells) · AM-3 ~$0.75 · AM-4 ~$2 · AM-5 ~$4 · AM-6 ~$1.25 ·
AM-7 ~$3. Reserve ~$4.75. Any single rental projected >$5 requires a journal entry
BEFORE launch (not permission — a costed record).

## 13. Reuse ledger (verified against the tree 2026-08-18 by the director; the
executor RE-VERIFIES every line at freeze — stale code claims rot like baselines)

| surface | status | verification (2026-08-18) |
|---|---|---|
| `infra/vast/` controller/watchdog/policy/reaper/preflight/run_cells/manifests | REUSED verbatim | tree @ `../ntm-frozen-gemma-shackleton`, PR #118 merged (vast-hardening: died-host exclusion, drill ledger) |
| `cells/v1_ablation.py::run` | REUSED + MODIFIED | verified `run(cell,out_dir)`; arm roster excludes `energymatched32` (NEW arm); output aggregate-only (NEW per-window nll banking); pre-registered INERT stop rule present |
| `conserved_core_probes.energy_matched_subspace` | REUSED | `infra/pg/conserved_core_probes.py:237`, signature verified |
| `cells/v2_gauge.py` → `infra.aws_pg.jobs.mercator_mq2` | REUSED | wrapper flags verified: `--lr` present; `warmup` ABSENT (out of scope, disclosed) |
| `cells/v2b_continuation.py` | REUSED + MODIFIED | per-layer q_proj_in trackers present (~:104); delivery at :206 = cumulative/windowed MISMATCH → NEW horizon-matched fix; unrotated-keeps-sink gate present |
| `cells/v3_batchdial.py` | REUSED verbatim | file present; V3 delivery construction horizon-matched per closeout review |
| `cells/v1_actstats.py` + `manifests/r_v1_72b_actstats.json` | REUSED, new manifest | both present |
| `cells/softread.py` | NEW | verified absent from `cells/` |
| `cells/desink_evals.py` | NEW | verified absent from `cells/` |
| `scripts/amundsen_check.sh`, `amundsen_arms.tsv`, `amundsen_spend.json` | NEW | trivially absent; schemas copied from COPERNICUS/SHACKLETON counterparts |

## 14. References

SHACKLETON spec/journal/closeout review; COPERNICUS W-0/W-F review (standing rules);
MERCATOR M-Q2 (the gauge instrument); SINKFORM report (audit OPEN); the queue
addendum items 90–95 (dispositions this program executes). Citations into external
literature: none required at v0.1; any added at freeze pass the claim-level
cite-verify gate.
