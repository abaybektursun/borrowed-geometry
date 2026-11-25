# COPERNICUS — post-freeze amendment v0.8 (2026-08-17)

**Status.** Dated amendment to the FROZEN spec (`2026-08-17_copernicus_program_spec.md`
v0.7, tag `copernicus-freeze-v0.7`). Per fork-prevention discipline the frozen text is
untouched; this file is the contract for everything below. Authored by the director from
the executor's two named instrument findings (result doc §6), the CO-A2 scope hole
(noise ladder COVERAGE-IMPOSSIBLE), and the session-capacity root-cause analysis.

**What this amendment may not do, stated first:** no banked verdict moves. CO-A1's
VOID-INSTRUMENT, CO-A2's MECHANISM-CLEAN (scoped), CO-B3/CO-M4/CO-F1's REFUTER-FIRED
stand exactly as recorded. No v0.7 margin, branch rule, or threshold is reinterpreted.
Item 27 remains UNDECIDED until CO-A1r (below) scores.

---

## §A1 — CO-A1r: the payload arm re-specified (fixes the two v0.7 instrument defects)

### A1.1 Fix 1 — measurement validity replaces the ppl-scale saturation cap

The v0.7 defect (executor's finding 1, accepted): `cap_sat = 10× clean` voided the arm
because `anti` and `topenergy` exceed it BY CONSTRUCTION, and with topsigma already
removed from the adjudicated set (round 1), `decisive_k` could not exist. On the ΔNLL
scale those cells are finite, tightly-measured numbers — a devastated model is
information, not an invalid readout.

Frozen replacement:
- A cell is **MEASUREMENT-VALID** iff (i) its paired-bootstrap ΔNLL CI half-width ≤
  0.10 nats (readout precision, frozen here), and (ii) ΔNLL < ln(1000) ≈ 6.908 nats
  (readout-sanity bound — beyond ~1000× clean the windowed ppl estimator itself is not
  trusted; frozen here).
- **decisive k ≡ 128 unconditionally**, provided core, anti, topenergy are all
  MEASUREMENT-VALID there; an invalid cell (not a large one) drops k per v0.7's
  fallback, both readings journaled. The old `SAT` flag becomes a context annotation
  with no effect on any rule.
- Every v0.7 verdict branch, margin (m_sup/m_eq), band, and precedence row is inherited
  VERBATIM. Only the validity machinery changes.

### A1.2 Fix 2 — a twin battery replaces the single permutation twin

The v0.7 defect (executor's finding 2, accepted): one twin draw against a 5-draw band
has a real false-failure rate on a heavy-tailed statistic (a random 128-coordinate set
that catches a massive-activation coordinate jumps). The mirror of "a gate that cannot
fail is a defect" is a gate that fails on a draw.

Frozen replacement: **5 permutation-twin draws per structured bank** (core, topenergy),
each from the same construction as its reference draws (verified exchangeable in v0.7's
reading); the gate compares DISTRIBUTION to DISTRIBUTION — two-sided rank-sum between
the 5 twin draws and the ≥5 reference draws at α = 0.05, per bank. The twin gate fires
only if the twin population separates from its reference population; a single hot draw
cannot void the instrument, and a genuinely displaced twin population still can.

### A1.3 Blind status, disclosed in full — and the fresh confirmation slice

The v0.7 run computed and PUBLISHED its C-half aggregates (the per-(bank,k) ΔNLL table,
the equal-energy contrast, both set-difference cells, the small-k gate, the SCOPE and
layer-group context rows — result doc §5). Those numbers are seen; no verdict scored on
them can claim a blind.

Therefore CO-A1r's verdict is scored on **C2: a fresh confirmation slice of wikitext
windows disjoint from the v0.7 run's D ∪ C** (the corpus construction has unused
windows; if fewer than 120 remain, extend the corpus slice per §2.1's feasibility rule,
journaled). Frozen structure:
1. Thresholds: the v0.7 `thresholds.json` (D-half margins, bands, stage-2 hashes) is
   inherited unchanged, by hash — nothing is recalibrated.
2. New measurements: the twin batteries (A1.2) and every battery cell re-scored on C2.
   Banked per-window D/C rows from v0.7 ship as context, never as the verdict input.
3. Expectations: the executor logs the full gate-expectation rows (including twin-gate
   pass/fail predictions) in `copernicus_expectations.jsonl` BEFORE any C2 window is
   scored.
4. Register: **CONFIRMATORY-WITH-DISCLOSURE.** The disclosure travels with the verdict:
   the analyst had seen the old C aggregates when this amendment was written; C2 is
   unseen; the seal (item 19b) adjudicates the weight.
5. Cost: ≤2 jobs, ≤4 L40S-h (inference only; ~10–20 twin passes + the C2 battery).

Prediction row (director, logged now, before C2 exists): the repaired instrument
PASSES its gates, and the verdict lands **TRAFFIC** on the v0.7 branch rules — the seen
C-half measurement points that way and C2 is drawn from the same corpus; the genuinely
open cells are the twin batteries and the small-k gate's replication on C2.

## §A2 — CO-A2n: the noise axis, closed instead of merely named

CO-A2's verdict is scoped to lr-degradation because the init-noise ladder never
bracketed (19.475–19.565 vs 20.639) and v0.7 forbade extending it. The scope hole —
"lr degradation does not explain the release" is not "no degradation does" — is exactly
where the regularization prior (user, journal-logged pre-unblind) still lives.

New arm, data does not yet exist, full confirmatory standing:
- **Calibration sweep first** (1 seed, ≤4 magnitudes, chosen by log-extrapolation from
  the v0.7 noise points): find magnitudes bracketing the hadamard replicas' ppl. If the
  sweep cannot bracket within 4 points (e.g., noise-to-ppl saturates below the target),
  CO-A2n is COVERAGE-IMPOSSIBLE with the dose curve shipped — pre-named, no extension.
- Then ≥3 bracketing points × 3 seeds through the UNCHANGED v0.7 A2 machinery:
  admissibility gates (composite v̂ gate must still fail on hadamard), per-ladder
  regression on S (net and path), PI precision floor, exact 3-vs-3 permutation.
- Verdict semantics: MECHANISM-CLEAN here upgrades CO-A2's scope to "neither lr nor
  isotropic-noise degradation explains the release"; DEGRADATION-DRIVEN here REOPENS
  item 86 (one axis passing and one failing = the confound is axis-specific and named).
- Prediction row (director, logged now): MECHANISM-CLEAN — hadamard above the noise
  ladder's PI, consistent with the lr ladder's −0.04 slope. Death branch: hadamard
  inside the noise ladder's PI.
- Cost: ≤5 invocations (≤1 calibration + ≤4 scored), ≤10 L40S-h.

## §A3 — session charter + mechanical enforcement (the root-cause fix, layers 2–3)

The v0.7 pack was sized for one executor session with no continuation mechanism; scope
collapsed to W-0 and surfaced only on inquiry. Chartered now:

- **Session plan (stops ONLY at these boundaries):**
  - Session 2: CO-A1r + CO-A2n + W-F's CPU tier (B1, B2, B4, B5, B6, F2–F10, X1a, X2,
    V6b, DOC75) — the free tier needs no new GPU and B1's re-stream is its long pole.
  - Session 3: W-1 (M1, M2, M3, M5, X1b-if-unlocked, X3, X5, X6a/b).
  - Session 4: W-2 (V1–V7) + program closeout (critic packet, result doc, propagation).
  A session that cannot finish its slice stops at the nearest arm boundary — never
  mid-arm.
- **HANDOFF contract (mechanical):** ending a session REQUIRES writing `HANDOFF.md`
  (ledger snapshot, open jobs + prefixes, exact next action, resume steps, open
  defects); `scripts/copernicus_check.sh` — which already runs on every launch —
  REFUSES the first launch of a new session unless `HANDOFF.md` exists and is newer
  than the previous session's completion report. One session-end command regenerates
  ledger + board + report + handoff together.
- **Report headline (mechanical):** the report generator's FIRST emitted line is the
  `BANKED / RUNNING / PLANNED / PARKED / VOID` count over the FULL roster. A partial
  execution can never again read as completion.
- **Director layer:** per-session deadlines are set when each session launches
  (journaled); a watcher on the board file alerts the director if the executor goes
  quiet with PLANNED > 0 and no fresh HANDOFF.

## §A4 — bookkeeping

- Ledger rows added: `A1r` (PRIM, item 27+87, wave W-0r), `A2n` (PRIM-scope-extension,
  item 86, wave W-0r). Budget: W-0r cap 14 L40S-h; program ceiling rises 120 → 134
  L40S-h, still ordering-governed. Grid rows: the two prediction rows above enter
  `copernicus_expectations.jsonl` verbatim before either arm launches.
- The topenergy bank contract for SHACKLETON V1(a)
  (`results/copernicus_a1/out/topenergy_banks.npz`, do-not-regenerate) is unaffected
  by A1r — the banks were D-half-derived and remain the published object.
- The two v0.7 instrument findings, the session-capacity lesson, and the report-headline
  rule propagate to the research-spec skill (done 2026-08-17) and to the next program's
  pack rules at closeout.
- This file lives beside the frozen spec in the execution worktree and is mirrored to
  the main worktree; the executor commits it (with the frozen tree's discipline) before
  session 2's first launch — the check script's clean-tree gate makes an uncommitted
  amendment unlaunchable, which is intended.

## §A5 — session-2 resume prompt (paste-ready for the executor)

> Resume COPERNICUS as executor, session 2. Worktree `../ntm-frozen-gemma-copernicus`,
> spec frozen at `copernicus-freeze-v0.7`; FIRST read
> `2026-08-17_copernicus_amendment_v08.md` (the v0.8 contract: A1r, A2n, session
> charter), then the journal tail, ledger, and completion report. Commit the amendment,
> implement the §A3 handoff/check-script/report-headline mechanics, then execute
> session 2's slice: CO-A1r (§A1 — inherit v0.7 thresholds by hash, C2 = unseen
> windows, twin batteries, expectations logged before scoring), CO-A2n (§A2 —
> calibration sweep then scored points), and the W-F CPU tier. Every v0.7 discipline
> holds: expectations before contrasts, quantities on every gate row, incremental
> banking, stop only at arm boundaries, write HANDOFF.md before ending.
