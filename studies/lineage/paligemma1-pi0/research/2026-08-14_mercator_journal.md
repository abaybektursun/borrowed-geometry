# MERCATOR execution journal

Spec: `2026-08-14_mercator_program_spec.md` · Queue: `2026-08-14_successor_round_queue.md`
Worktree `../ntm-frozen-gemma-mercator`, branch `science/mercator`, forked from `main` @ 723117e1
(the merge of `science/darwin`, so every DARWIN harness in §11's reuse ledger is present).

Append-only. Milestones are appended when they happen; nothing is backfilled (§0.2.3).

---

## 2026-08-14 — §8 step 1: worktree, spec-fork diff, venv

- Worktree created at `../ntm-frozen-gemma-mercator` on `science/mercator` off `main` @ 723117e1.
  (First `git worktree add` landed it inside the main worktree because the compound `cd` was
  reset by the tool boundary; corrected with `git worktree move`. No commits were made in the
  wrong location.)
- Spec + queue copied in. **Spec-fork diff: identical** to the director's main-worktree copy
  (§0.2.2). Queue file: identical.
- `.pgvenv` symlinked to the main worktree's venv; import of boto3/numpy/pandas verified.
- S3 access verified for the fold: `darwin/` prefix populated, `humboldt/banks/` = 900 objects.

## 2026-08-14 — pre-freeze reading of the spec: four defects found before any code

Recorded here because §0.1 makes defect accounting first-class and because all four were found by
reading the spec against the queue, before implementation:

- **D1 (coverage hole).** §5 asserts all five standing queue items map to an arm. Four do
  (W1-G→M-G, W1-Q→M-Q, W1-A/B→M-AB, W2-A→M-mine). **W0-5, the VLA ecosystem census, has no arm
  in §4** — it appears only as a roster entry in §2 and as a rider on M-G. An unmapped item is
  exactly the silent shrinkage §0.1 calls a defect. → amendment A3.
- **D2 (per-arm caps oversubscribe their waves).** Wave 1's per-arm caps sum to 118 L40S-h
  against its 110 cap; Wave 2's to 143 against 130. Wave-level caps do reconcile to the ~330
  total, so the tension is internal: §10 says each cap binds per arm, which makes the wave cap
  the binding budget and forces unstated drops. → amendment A5 (mechanical, not a science call).
- **D3 (§6 vs §8 dependency wording).** §6 says "only M-C9 has a dependency gate"; §8 lists five
  ordering edges. Graduation gates and execution-order edges are different objects. → A4.
- **D4 (queue item 9 maps to two arms).** §4 splits item 9 into M-9a (CPU cells) and M-9b (GPU
  cells), against §5's "exactly one arm". → A2.

## 2026-08-14 — PRE-FREEZE AMENDMENTS (all before freeze, all before any data)

Every amendment below either widens a prohibition or makes an existing contract mechanical. None
narrows a rule, and none touches a decision formula. Journaled per §0.2.10.

- **A1 — the optimizer-mechanics arm set is widened.** §0.2.7 names M-A2/A3/A5, M-11, M-B2, M-E4.
  Three further arms have the optimizer itself as the object under study and are added:
  **M-Q** (the causal Adam-basis test: the basis of the second moment IS the independent
  variable), **M-3** (the Muon natural experiment, whose mechanism claim is "no per-coordinate
  second moment"), and **M-10** (switch (b) replaces per-coordinate v_i with one v_blk). An
  approximate optimizer on any of these would confound the treatment with its approximation.
  Implemented in `mercator_core.OPTIMIZER_MECHANICS_ARMS`; a unit test asserts the spec-named set
  is a SUBSET, so a future edit cannot narrow it.
- **A2 — §5's mapping is surjective, not bijective.** The coverage table lists ALL arms per queue
  item and asserts >= 1. Item 9's two arms are recorded as two, not collapsed.
- **A3 — queue standing item W0-5 gets an arm: M-V** (Wave 0, CPU). Mechanical roster search over
  the §2 VLA roster (OpenVLA / Octo / smolVLA) for a base with >= 12 key-aligned full-FT
  derivatives; consensus banks + avoidance + spikiness if one qualifies, else COVERAGE-IMPOSSIBLE
  with the count. Same instrument and same pivot ladder as M-3, so it costs a job main, not a new
  instrument. Coverage goes from 52/53 items to 53/53.
- **A4 — execution-order edges are separated from graduation gates.** `mercator_program.DEPS`
  holds the §8 edges (M-Q→M-11, M-G→M-C9, M-E3→M-7, M-Q→M-6) and `WAVE_FIRST` holds "M-12 first
  in W1". §6's statement stands unchanged for GRADUATION gates: M-C9's is the only one.
  "M-AB before M-E1" and "M-4's confound arm before its curve" are INTRA-arm stage orders and are
  enforced inside those jobs, where the stages are.
- **A5 — the wave cap binds on REALIZED hours.** `mercator_program.WaveBudget` is a durable ledger:
  `check(arm, est)` refuses a launch that cannot fit the wave's remaining budget or the arm's own
  §4 cap, and `wave_cap_audit()` records the W1/W2 oversubscription as a number in the freeze
  artifact rather than resolving it in prose. Which science to drop if a cap binds stays with the
  director; §10's default degradation order (drop seeds, then the largest-model cell) is the
  recorded fallback. The curiosity reserve is a separate pot, capped at 25 h, and `spend()`
  refuses to charge it for a Register-B arm ("never to rescue a GRAD arm").

## 2026-08-14 — §8 step 2 (in flight): Wave K, the DARWIN stage-1 critic

Dispatched to a different model (validity-only: gates, controls, coverage, provenance, register
discipline, stale summary fields, and the anchor recompute table). S3 access verified before
dispatch. The fold is a gate on the freeze; findings and the fold are appended below when it
returns.

## 2026-08-14 — the harness

New modules, all fail-loud, all unit-tested weight-free:

| module | serves | what is new |
|---|---|---|
| `infra/pg/mercator_core.py` | §3 recording | DARWIN schema + `queue_item`; the DUAL-BASIS rule; the readout-validity gate as a function; MERCATOR's own provenance stamp |
| `infra/pg/mercator_program.py` | §5 + §8 + §10 | 48 arms, 53 queue items, 0 uncovered; DEPS/WAVE_FIRST; the realized-hours WaveBudget |
| `infra/pg/mercator_rowgram.py` | M-B1 | output-side consensus Gram + row-side battery + planted-null smoke |
| `infra/pg/mercator_predict.py` | M-8 | gradient magnitude x sign-consistency predictor + activation/random baselines |
| `infra/pg/mercator_induction.py` | M-12 | prefix-matching identification, head-restricted read energy, two-clock overlay |
| `infra/pg/mercator_erosion.py` | M-4 (+A1) | stamps, decay fits, traffic power-law fit, matched-motion partner |
| `infra/pg/mercator_arch.py` | M-10 / M-11 | switchable 160M decoder, the gauge, the equivariance gate, BlockAdam, SGDM, the grid inventory audit |
| `infra/pg/mercator_format.py` | M-6 | encode/decode/round-trip gates + honest byte accounting |
| `infra/pg/mercator_compress.py` | M-5 | three matched-bandwidth arms with error feedback |
| `infra/pg/mercator_assemble.py` | M-C1 / M-C2 | linter components + LOO against the no-model baseline; collision profile + its incumbent |
| `scripts/mercator_{stamp.py,check.sh,launch.sh}` | §0.2.7 | stamp-in-the-same-invocation launcher (DARWIN D41 closed by construction) |
| `infra/aws_pg/jobs/mercator_dryrun.py` | §8 step 3 | the weight-free dry-run of every NEW instrument |

Local test status: **74 tests pass** across `test_mercator_core.py` (18),
`test_mercator_program.py` (18), `test_mercator_instruments.py` (38). The CEQ dry-run suite
re-runs **8/8**.

Two decisions worth recording because a reader would otherwise wonder:

- **The CEQ suite runs in the control-plane gate, not in the dry-run job.** `pg run` tars only
  `infra/`; the suite lives under `studies/`. Had it stayed in the job it would have been a gate
  that could never run. It is now in `scripts/mercator_check.sh`, which runs before EVERY launch —
  strictly stronger than the spec's "once pre-freeze".
- **The equivariance gate is run on BOTH twins.** The equivariant configuration (scalar gain +
  SGD-momentum) must sit at fp noise; the grid-aware one (Adam) must fail. A gate exercised only
  where it is expected to pass has not been tested. `SGDM`'s momentum buffer was changed to never
  round BELOW the parameter dtype, because an fp32 buffer under fp64 parameters would round every
  update in the coordinate basis and break equivariance for a reason unrelated to the optimizer.
