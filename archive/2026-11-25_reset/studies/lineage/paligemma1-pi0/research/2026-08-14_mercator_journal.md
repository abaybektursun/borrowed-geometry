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

## 2026-08-14 — §8 step 2 COMPLETE: the Wave-K critic report and the fold

The DARWIN stage-1 critic (different model, S3 access verified first) returned 4 BLOCKING, 5
MAJOR and 5 MINOR findings against DARWIN's artifacts. Three of the BLOCKING findings are
STRUCTURAL — MERCATOR would have inherited them by reusing DARWIN's call pattern — so the fold
changed the harness rather than the prose.

### Folded into the harness (each now impossible, with a test that proves the gate can fail)

- **F1 (BLOCKING) — the VOID branch was unreachable.** DARWIN's only production call to
  `effect_criterion` passed `mde=0.0` and `cost_ratio=1.0` as literals. `ci_halfwidth` is asserted
  non-negative, so `hw < 0.0` is never true, so `underpowered` was always False and the
  VOID-underpowered branch could not fire for any of the 28 graduation rows; `cost_ratio <= 0.1`
  was never true either, so §5's tie-at-a-tenth pass-path was dead. `power_floor()` was defined,
  unit-tested, and never called from production code. → MERCATOR's `effect_criterion` has NO
  `mde` and NO `cost_ratio` parameter: the MDE is derived from the arm's own control sample and
  the ratio from two measured costs, and `graduate()` refuses an effect dict that did not come
  from it.
- **F14 — one global interaction term gated every arm.** W2-F's single COMPOSITION term was
  applied to every GRAD arm, including arms whose relation to W2-F's actual A/B factors was never
  established. → interaction terms now carry `applies_to`; a term that does not name the arm is
  refused.
- **F7 — the control battery was checked on the per-ARM union.** W1-K's real post-fine-tune
  refuter statistic carried 4 of 8 banks (no topsigma32, bottomsigma32, haar32_s1, haar32_s2) and
  passed, because other statistics in the same arm carried the full battery. → added
  `check_controls_per_statistic`; the Atlas tracks bank_ids per statistic.
- **F10 — readouts without their corpus.** → added `check_readout_corpus`; the Atlas tracks
  corpus_id per statistic.

### The anchors, RECOMPUTED (§2) — and three of the critic's specifics that do NOT reproduce

§2 requires every anchor recomputed from its artifact, never transcribed. A critic report is a
confident agent report, so `jobs/mercator_anchors.py` re-derives them independently. Artifact of
record: `s3://pg-lineage-769063704696/results/mercator_preflight3/out/anchors/`.

Confirmed by recomputation:

| anchor | recomputed value | artifact |
|---|---|---|
| FUNC ablation | base_ppl 22.42582860877315 (61320 tok); at k=128 Δppl **49.1382**, matched-random mean 2.0629, ratio 23.82, positive control valid | `results/invcore_func/out/invariant_core_func.json` |
| TENANT | adam_grad_range [16.131, 16.504] vs adam_disp_range [0.1907, 0.2013]; sgd_disp_range [16.279, 22.321] | `results/tenant_aggregate2/out/metrics.json` |
| ERLANGEN | q_proj grad_ratio_median **16.2508**, disp_ratio_median **0.2007**; k_proj 0.9056 / 0.5094 | `results/erlangen_b_qksplit2/out/erlangen_m_into_textvqa.json` |
| W0-9 | crystallization step 1,543,679.5 = **0.80933** of training | DARWIN atlas |
| W1-L | edit-survival error core32 **0.009618** vs haar mean ≈0.01636, topsigma32 0.024467 | DARWIN atlas |
| W1-S | motion_fraction core32 **0.061489** vs haar mean ≈0.015620, anti32 0.101715 | DARWIN atlas |
| W2-F | interaction_AxB **2.50332**, CI [2.15397, 2.88356], half-width 0.36479 | DARWIN atlas |
| census (bank_id=core32) | spike counts gemma-2b 39.06 / Qwen2.5-3B 45.59 / Llama-3.2-3B 107.88 / gemma-7b 213.66 / Mistral-7B-v0.3 399.91 | DARWIN atlas |

**Four defects independently confirmed from the artifacts**: D1/F3 (W2-F `composition_passes` is
`true` while `2.50332 <= 0.36479` is False), A7/F4 (the dose lookup), F10, F2.

**Three of the critic's stated specifics do not reproduce.** The defects are real; the reasons
given for them are not, and the corrected statements are:

1. **A7/F4.** The critic stated that REFEREE's `metrics.json` contains ZERO genuine numeric
   dose-hinted keys. It contains several — `dose_response.task_d_by_lambda[*]` and
   `dose_response.ppl_by_lambda[*]` are numeric and hint-matching. The real defect is that
   `isinstance(True, int)` is True in Python, so DARWIN's matcher accepted the booleans
   `dose_response.monotone_ppl`, `dose_response.monotone_task` and
   `adjudication.incore_less_damaged_than_matched_dose_controls`, resolved to 0.0, and stamped it
   "REFEREE banked aggregate". **The corrected M-A7 anchor** is REFEREE's own λ ladder:
   λ=1 task d = [0.0150, 0.0050, 0.0475]; λ=4 = [0.0250, 0.0075, 0.0300]; λ=16 =
   [−0.1000, −0.0625, −0.0575] (3 seeds each), with battery deltas negative throughout and
   sharply so at λ=16. The helpful dose is λ ∈ {1, 4}; λ=16 damages.
2. **F10.** The critic stated `corpus_id` is null on all 76,564 rows and that there are four
   `base_ppl` anchors. Neither holds: `corpus_id` is populated on **40,905** rows, and there are
   **19** distinct `base_ppl` values (several arms record a per-cell value, not one anchor). The
   sharper true finding is that **all 617 rows carrying a `base_ppl` lack a `corpus_id`** — so for
   exactly the rows where the eval window matters, it is unrecoverable.
3. **F2.** The critic stated 13 arms share one stale sha. The merged atlas carries **24 distinct
   per-run shas**, which is correct behaviour for an assembled atlas — each arm ran at the sha it
   ran at. The defect is citing the assembly as if produced at a single commit.

**A load-bearing anchor that does not exist.** The queue cites "r=8 already carries 75.3% task
recovery" (item 6) and §2 lists "W1-D r=8 recovery" as an anchor. Searched across every W1-D row:
**no value equal to 0.753 exists**. What W1-D actually records at r=8 is
`captured_energy_fraction` — own_svd 0.5169, universal_highway 0.2119. M-C3 and M-6 must cite the
measured capture fractions and must not cite 75.3%.

**The damage power law has no scale-free exponent.** Fitting the same nine REFEREE in-core
textvqa rows:

| scale | exponent | R²(log) |
|---|---|---|
| `ppl / ppl_base` | **1.41752** | 0.8733 |
| `ppl / ppl_base − 1` | **1.99216** | 0.9342 |
| `ppl − ppl_base` | **1.99205** | 0.9341 |

The house phrase "damage ~ motion^1.42" is the **ratio** scale, and it is the worst-fitting of the
three. Every arm citing the law (M-C1's damage forecast, M-A2's power-law pickup, M-4) must name
its scale in-row. `mercator_assemble.damage_forecast` already refuses a default coefficient and
exponent, so this cannot be picked up implicitly.

### Not folded (recorded, no MERCATOR action)

F5/F6 (W1-T ran with LoRA-r32 only, no GaLore, no data ladder; the journal's "unrun" list is
self-contradictory) — the queue's disposition for W1-T is E5 PARKED, which the corrected status
does not change. F8/F9/F11/F12/F13 are DARWIN-local hygiene. M-D1's charter now has its precise
target (W2-F) and M-A7's has its corrected anchor.

## 2026-08-14 — §8 step 3 COMPLETE: reuse ledger + weight-free dry-runs

Run of record: `results/mercator_preflight3` (r7i.2xlarge, `--no-weights`, pipeline of
`mercator_dryrun` + `mercator_anchors`, both exit 0, instance self-terminated).

- **All dry-run gates pass** on the instance (torch 2.12.0+cu130), including the pure instruments
  re-run on the instance's own numpy.
- **RoPE commutes with a residual-stream rotation**: max|Δ| = 5.33e-14 (tol 1e-10). Inventory
  item (6) is now verified numerically, once, as §11 requires.
- **The M-11 equivariance gate works in both directions.** Equivariant twin (scalar gain +
  SGD-momentum): max relative residual **3.33e-10**. Grid-aware arm (same model, Adam):
  **0.114** — an 11% break. The gate can fail, and the positive control shows it failing for the
  reason the theory names.
- M-10's three switches each bite independently: pinned gains do not move while unpinned gains do;
  `writer_init_scale=0` zeroes exactly the reserved rows; BlockAdam's block second moment is a
  scalar per parameter.
- CEQ dry-run suite **8/8** (control plane, in `scripts/mercator_check.sh` before every launch).

### Defect ledger

- **M-D1 (this program).** `mercator_arch.random_rotation` ran its QR in fp64 and downcast to
  fp32 unconditionally, so ‖RᵀR − I‖ ≈ 1e-7 and the RoPE commutation gate failed at 1.35e-06
  against its 1e-10 tolerance on the first instance run. Upcasting an fp32 rotation back to fp64
  does not restore orthogonality, so the same error would have contaminated the M-11 equivariance
  gate on the twin that is supposed to pass. Blast radius: none — caught by the dry-run before any
  science ran. Fixed at 7cb0b0e-era commit; the function now returns fp64 by default and asserts
  orthonormality at the returned dtype.
- **M-D2 (this program).** The first `mercator_anchors` run raised `KeyError: 'contrast'` from a
  guessed JSON path. Blast radius: none — it failed loud instead of inventing a value. Rewritten
  against structures verified from the artifacts.

## 2026-08-14 — §8 step 4: FREEZE

Test status at freeze: **80 unit tests pass** (core 24, program 18, instruments 38) plus the CEQ
suite 8/8 and the full instance dry-run. Coverage 48 arms / 53 queue items / **0 uncovered**.

Wave-K and Wave-0 expected-pattern rows pre-logged (14 rows) into
`2026-08-14_mercator_expectations.jsonl` BEFORE any Wave-0 arm runs, each carrying the arm's
REFUTER verbatim from the spec and a direction quoted from the spec or the queue with its source.
Coverage table rendered to `2026-08-14_mercator_coverage.md`; freeze records written per wave.

Budget audit recorded at freeze rather than resolved in prose: W1's per-arm caps sum to 118 L40S-h
against its 110 cap and W2's to 143 against 130. `WaveBudget` binds on REALIZED hours and refuses
an over-cap launch, so the gap is a scheduling constraint the ledger enforces, not an overrun that
happens quietly.

Tag: `mercator-freeze`.

## 2026-08-14 — Wave 0, first eight arms

Runs of record: `results/mercator_w0a` (M-1, M-9a, M-mine), `results/mercator_w0b` (M-A7, M-D1),
`results/mercator_w0e` (M-V, M-D4, M-D3). All r7i.2xlarge `--no-weights`, all self-terminated.

### M-1 (queue 1) — the MQA prediction

Every census base classified from its OWN recorded geometry, not from a name table. Exactly one
true-MHA family exists in the roster: **gemma-7b** (16 heads, 16 KV heads).

| base | class | q_proj | k_proj | v_proj | o_proj |
|---|---|---|---|---|---|
| google/gemma-2b | MQA (8/1) | 0.1096 | 0.0001 | 0.0001 | 0.1063 |
| Qwen/Qwen2.5-3B | GQA (16/2) | 0.0927 | 0.0005 | 0.0004 | 0.1504 |
| meta-llama/Llama-3.2-3B | GQA (24/8) | 0.0681 | 0.0158 | 0.0178 | 0.0735 |
| mistralai/Mistral-7B-v0.3 | GQA (32/8) | 0.0509 | 0.0039 | 0.0045 | 0.0840 |
| google/gemma-7b | **MHA (16/16)** | 0.0900 | **0.1072** | 0.0703 | 0.0469 |

(avoidance ratio = bottom-eigenvalue fraction / the row's own uniform reference; below 1 is
avoidance.)

**The REFUTER does not fire.** In the true-MHA family, k_proj's avoidance ratio is 0.1072 with
bootstrap CI [0.0745, 0.1280], which does not cover 1.0 — k_proj is avoided about as strongly as
q_proj there (k/q = 1.19).

The ERLANGEN k_proj lesson is carried explicitly rather than assumed away: every cell records
out_dim, in_dim, n_full_ft and the resulting maximum Gram rank, because under MQA/GQA the k/v
projections are short and a bottom-eigenvalue fraction near zero could be an exact kernel rather
than avoidance. **Checked: no cell is structurally rank-deficient** (max Gram rank >= ambient
everywhere), so every zero in the table above is a measurement.

### M-A7 (queue A7) — the corrected REFEREE dose anchor

Defect reproduced from the artifact: the hint matcher matches three BOOLEAN keys
(`dose_response.monotone_ppl`, `dose_response.monotone_task`,
`adjudication.incore_less_damaged_than_matched_dose_controls`) because `isinstance(True, int)` is
True, and reports dose 0.0 labelled "REFEREE banked aggregate". Twelve genuinely numeric
dose-scale keys were available and unused.

**Corrected anchor** — REFEREE's own ladder, seed-mean task delta by λ: **+0.0225 (λ=1),
+0.0208 (λ=4), −0.0733 (λ=16)**; battery deltas negative throughout and sharply so at λ=16. The
helpful dose is λ <= 4. The inherited ladder is 3 points (log-spaced, ratio 4) against MERCATOR's
own >= 4-dose minimum; that shortfall is recorded and travels with any citation.

### M-D1 (queue D1) — the summary staleness audit

190 summary/gates JSONs audited; **117 verdict-like boolean fields** found; **2 are recomputable**
from the numbers in their own dict, and **both disagree** — both are the W2-F
`composition_passes: true` instance (in `gates.json` and in `w2_f_summary.json`), where
`2.50332 <= 0.36479` is False. No other recomputable disagreement exists.

The arm gates on RE-FINDING the instance the queue names: an audit that misses a known defect is
not evidence about the ones nobody named. The 115 fields that carry no point+CI beside them are
counted as not-recomputable, not judged — that is the audit's honest coverage, 2/117.

### M-9a (queue 9) — universality CPU cells, and two cells that do not exist

Per-type scoping and leverage profiles recorded for all five families. Two of the eight candidate
universals are **NOT derivable from existing artifacts**, recorded as COVERAGE-IMPOSSIBLE with
evidence and an unlock rather than left missing: DARWIN's census banked per-cell EIGENVALUE
vectors only (`W0-3__lam__*.npy`), never the eigenvectors — so **cross-layer verticality** and the
**published-outlier-index comparison** (which needs spike INDICES, not the recorded spike COUNT)
both require a re-census with eigenvector banking.

### M-V (standing W0-5) — the arm the spec did not have

**The pre-logged expectation was wrong, and that is the result.** The direction logged before the
run was "no VLA base has >= 12 key-aligned full-FT derivatives, so COVERAGE-IMPOSSIBLE". Two bases
pass the shortlist: `lerobot/smolvla_base` (192) and `openvla/openvla-7b` (29).

Stated in the artifact and repeated here because the number invites over-reading: this is a
SHORTLIST of repos that declare the base and are not tagged adapter/merge. The threshold the other
five families were measured at is KEY-ALIGNED full-FT derivatives, which needs per-repo shape
validation. smolvla_base has 192 on the shortlist but only 11 declare a recipe at all. Passing the
shortlist means worth validating, not censusable.

### M-D4 (queue D4) — a criterion that could not fail, and its repair

The first implementation counted "not tagged adapter-or-merge" as "declared full fine-tune" and
summed every class below 50%. It returned 79-160 "minority" models on every base and would have
unparked W0-10 on a technicality. Absence of a tag is absence of evidence.

Repaired: recipe statements are made over DECLARED models only, and the criterion is >= 2 models
in the RAREST declared class — W0-10 was underpowered because the RARE class had too few members.

| base | derivatives | declare a recipe | adapter / full / merge | rarest class |
|---|---|---|---|---|
| google/paligemma-3b-pt-224 | 237 | 158 | 158 / 1 / 0 | **full = 1** |
| google/gemma-2b | 356 | 181 | 147 / 109 / 8 | merge = 8 |
| google/gemma-7b | 337 | 181 | 124 / 110 / 10 | merge = 10 |
| Qwen/Qwen2.5-3B | 374 | 186 | 140 / 32 / 20 | merge = 20 |
| meta-llama/Llama-3.2-3B | 330 | 141 | 49 / 68 / 37 | merge = 37 |
| mistralai/Mistral-7B-v0.3 | 360 | 227 | 135 / 104 / 8 | merge = 8 |

The criterion now discriminates: **PG1 — the base W0-10's forensics actually runs on — has 1
model in its rarest declared class and does NOT reach 2.**

### M-D3 (queue D3) — COVERAGE-IMPOSSIBLE, with a denominator

45 OLMo-2 repos probed (3 hand-named plus 42 discovered by Hub search), 1 absent, and **zero**
carrying a file that could hold a per-step loss series. §4's named pivot applies. A nonexistent
guessed repo is recorded as a probe result rather than aborting the arm.

### M-mine (standing W2-A) — Muon rows mined

W2-A's regimes (`adam_lr1x/4x/16x`, `sgd_long`, `muon`, `qat4`) mined per bank against the full
twin battery, with a surprise-log row per regime comparing core32 motion to its own haar band.

### Defect ledger (this program)

- **M-D3 (program defect 3).** `hf_setup()` was called AFTER `huggingface_hub` was imported.
  The package freezes `HF_HUB_OFFLINE` into a module constant at import time and `run_job.sh` sets
  it to 1, so M-V died with `OfflineModeIsEnabled`. Blast radius: one launch, no science. Fixed:
  `hf_setup()` is the first statement of `main()`, and `_api()` asserts both the env var and the
  frozen constant.
- **M-D4 (program defect 4).** The guard added for defect 3 read `huggingface_hub.constants`,
  which the package's lazy-attribute machinery does not expose; the guard itself raised. Blast
  radius: one launch. Fixed by importing `constants` as a submodule.
- **M-D5 (program defect 5).** M-D4's minority-recipe criterion could not fail (above). Blast
  radius: one run whose result was discarded and recomputed; no artifact of record carried it.

## 2026-08-14 — infrastructure repair, cite-verify, and the handoff state

### The reconciler heartbeat was dead, and had been

The aws-pg skill's never-miss guarantee for unattended multi-job runs is a launchd agent that
ticks `pg reconcile` every 10 minutes. It had been failing with **exit 127 on every tick**: its
plist pointed at `ntm-frozen-gemma-gestalt`, whose tick script no longer exists, and the tick
script in the tree pointed `WT` at `ntm-frozen-gemma-w15`. So for an unknown period no completion
or failure was being surfaced to anyone. Both paths repointed at this worktree and the agent
reloaded; the first tick immediately surfaced the fleet.

Consequence found on repair: a backlog of un-acked terminal jobs had accumulated while the
heartbeat was down. MERCATOR's own are acked (handled in-session). **Twelve DARWIN/HUMBOLDT-era
entries remain un-acked and are reported to the director rather than acked here** — they are
another program's records:
failed `darwin/darwin_edit_smoke{,2,3}`, `darwin/darwin_full_g1b`, `results/darwin_g1_smoke`,
`results/darwin_w0_3a`, `results/humboldt_pA`; stalled `darwin/darwin_w1_icl_smoke`,
`results/darwin_w0_3b`, `results/darwin_w0_3c`, `results/darwin_w1_d`, `results/darwin_w1_k`.

### M-D5 (queue D5) — the cite-verify gate, and what it forbids

Ruscio, Khedouri & Thompson, *Where Pretraining writes and Alignment reads: the asymmetry of
Transformer weight space* (arXiv 2605.16600v1, 15 May 2026, Intuition Machines), read at claim
level from the full paper. Six claims tabled with quote and location in
`infra/pg/mercator_d5_claims.json`.

**Zero claims are tagged `predicted-by`.** The load-bearing reason is a scope limit, not a
judgement: the framework's entire mechanism is §4 equation (8),
`grad_W L = Σ_t δ_t a_t^T`, `ΔW = −η Σ_t δ_t a_t^T` — **plain gradient accumulation with no
preconditioner anywhere in the paper**. The gradient sink is defined by the gap between gradient
magnitude in and realized motion out, and that gap exists only because Adam divides by √v. A
framework whose delta IS the summed gradient has no such gap by construction. Searched §4, §4.3,
§5, §6 and §7: the paper says nothing about avoided or suppressed directions at all (§4.3 is
explicit that concentration "does not say where mass lies inside that subspace" and that its
magnitudes "are not derived from first principles here").

Three claims are `consistent-with` and citable as such — most usefully §4.1's account of why
READ-pathway matrices carry structured deltas (spiked residual-stream covariance), which concerns
the same q_proj/k_proj types and the same residual axis our input-side banks live on.

### M-C6 (queue C6) — the baseline, recomputed before anything is asked to beat it

The queue names "the AUC 0.69 baseline to beat". Recomputed from W0-7's own rows, **0.6904 is the
MAXIMUM over 196 summary cells whose mean is 0.5102 — chance** — and the maximising cell uses bank
**anti32, not core32**. W0-7's own recorded refuter threshold was 0.60. The arm therefore reports
the baseline as a distribution with its multiplicity and states the level to clear as the 95th
percentile of that distribution, with the per-cell matched comparison as the primary readout.

Stage 2 (the actual resonance-informed rescoring) is recorded COVERAGE-IMPOSSIBLE from existing
artifacts with its evidence: W0-7 banked per-cell AUCs and no per-item scores, and the AUC of a
recombined score cannot be computed from per-cell AUCs.

### §10 budget ledger

`scripts/mercator_budget.py` records REALIZED instance hours from EC2's own launch/termination
records into a durable ledger. A pipeline instance that ran three arms divides its hours across
them — charging each arm the whole instance would treble the wave's realized spend. Wave 0 so far:
**1.419 CPU wall-clock hours** against its 6 r7i-day allowance; **0 L40S-h** charged of the 4 h
Wave-0 GPU cap.

### Handoff state

`ArmStatus` records realized per-arm status and the S3 prefix holding each artifact, and the
coverage table now renders it beside every queue item. §10 makes the waves the handoff seam and
names the journal plus coverage table as the handoff state; a table listing only what was PLANNED
cannot serve as that.

### Defect ledger (this program), continued

- **M-D6.** M-8/M-A6 matched `.layers.N.self_attn.q_proj.weight` by suffix, which is ambiguous on
  PaliGemma: the SigLIP vision tower's blocks carry the same names. Not merely redundant — the
  banks the prediction is scored against are the LM decoder's, so the vision tower is the wrong
  object. Target keys are now scoped to the resolved language-model prefix. Blast radius: one
  launch, no science.
- **M-D7.** M-A6's covariance was to be accumulated as `Σ G^T G` in fp64 on the GPU. fp64 matmul
  on an L40S runs at 1/64 rate, so that would have taken hours, and the one-pass centering
  (`Σ G^T G − n Ḡ^T Ḡ`) suffers catastrophic cancellation exactly when gradients are consistent —
  the regime the sink lives in. Replaced with two passes and exact centering before squaring, in
  fp32. Caught by reading the arithmetic before launch, not by a failure.
- **M-D8.** M-8 aborted on `a column received zero gradient across every step`. The model runs in
  bf16, so small gradients underflow to exactly zero and consistency is 0/0. Zero columns are now
  set to consistency 0 and counted, with the fraction written per cell; a large fraction still
  fails loud, because that is a broken backward pass rather than a quiet model.
- **M-D9.** The first budget records charged each of three pipeline-sharing arms the whole
  instance, trebling the realized figure. Fixed with an explicit `--share` divisor before any
  number was reported.

## 2026-08-14 — Wave 0: M-8 and M-A6 (run of record `results/mercator_w0gpu4`)

Both arms share one gradient pass over the same 24 frozen wikitext windows, on PG1 at
base_ppl 23.3545 (n_seq=20; FUNC's recomputed anchor is 22.4258 at a different window count, so
the two are not required to agree to tolerance and are not compared as if they were).

### M-8 (queue 8) — THE REFUTER FIRES

Overlap (Jaccard) between each address list and the MEASURED core32 bank, over 72 cells
(4 attention types x 18 layers, k=32):

| scorer | mean | median | max |
|---|---|---|---|
| activation magnitude (the REFUTER's named incumbent) | **0.4160** | 0.4384 | 0.6842 |
| predictor: gradient magnitude x (1 − sign consistency) | 0.3068 | 0.3333 | 0.6000 |
| gradient magnitude alone | 0.2790 | 0.2800 | 0.6842 |
| random | 0.0071 | 0.0000 | 0.0323 |

The predictor beats the named incumbent on **12 of 72 cells** (k_proj 5, o_proj 3, q_proj 2,
v_proj 2). **REFUTER: "predictor <= activation-magnitude baseline on overlap with measured banks"
— it fires.**

Two things are true at once and both are recorded, not reconciled:
- the sink's address IS substantially predictable from a single BASE model with no fine-tune zoo
  (0.31 against a 0.007 chance floor), which is the queue's underlying question;
- the plain activation-magnitude list predicts it BETTER (0.42), which is the arm's stated
  refuter, and it fires.

The sign-consistency factor does add something over gradient magnitude alone (0.3068 vs 0.2790;
ahead on 37 of 72 cells) — the harder control was carried precisely so that a win could not be
attributed to the magnitude factor by default. But both gradient-side scorers lose to activations.

**This result was nearly reported backwards.** The first completed run passed the per-column
GRADIENT magnitude as the "activation-magnitude baseline"; against that mislabelled incumbent the
predictor appeared to win on 37/72 and the gate PASSED. The numbers were real, the label was not.
The activation RMS is now hooked at each target module's OWN input over the SAME windows, and the
superseded run is recorded here rather than quietly replaced (defect M-D10).

### M-A6 (queue A6) — DOME-nuisance vs sink overlap

Top-32 eigenspace of the CENTERED gradient covariance, principal angles against the full battery.
Mean angle to core32 minus mean angle to the haar band: **−0.0846 rad** (median −0.0892, range
−0.3019 to +0.1049); core32 is the closer of the two in **51 of 72** cells. The margin is small
against a ~1.46 rad baseline.

The clearest structure in the table is not the core at all: **anti32 is by far the closest bank to
DOME's top eigenspace** (1.1629 rad vs ~1.464 for the haar twins in the example cell, with core32
at 1.5382). That is the direction the top-eigenspace of a gradient covariance would be expected to
lean toward, and it is recorded as measured.

### Defect ledger, continued

- **M-D10.** M-8's named incumbent was mislabelled (above). Blast radius: one completed run whose
  gate passed for the wrong reason; superseded before any claim left the artifact. The corrected
  run reverses the arm's verdict.

## 2026-08-14 — handoff state (waves are the seam, §10)

### Where the program stands

`2026-08-14_mercator_arm_status.json` is authoritative; `2026-08-14_mercator_coverage.md` renders
it against all 53 queue items. At this entry: **11 arms complete, 1 running, 36 planned**, 0 queue
items uncovered.

Complete: M-K1 (the fold), M-1, M-9a, M-mine, M-A7, M-D1, M-V, M-D4, M-D3, M-8, M-A6.
Running: M-B1 (`results/mercator_b1`).
Wave 0 remaining: M-C6 and M-D5, both implemented and gated only on the Standard vCPU quota,
which M-B1's r7i.4xlarge holds entirely (16 of 16 vCPU).

### Budget realized

**1.42 CPU wall-clock hours** against Wave 0's 6 r7i-day allowance; **0.14 L40S-h** of the 4 h
Wave-0 GPU cap. Waves 1/2/P untouched: 110 / 130 / 60 L40S-h remain, curiosity reserve full at
25 h. `scripts/mercator_budget.py report` regenerates this from EC2's own records.

### The immediate next actions, in order

1. **M-B1 step 2 (`up_proj`) will need its own launch.** Measured rate is ~5 min per checkpoint
   plus the eigendecompositions, and the 16384-wide cells are the expensive ones; the pipeline's
   300-minute budget covers step 1 but probably not both steps. Step 1's artifacts are durable as
   they are written (`run_job.sh` streams `out/` continuously and the arm publishes its banks), so
   the correct response is a separate `--types up_proj` run rather than a restart. Budget it at
   420 minutes.
2. **M-C6 + M-D5** on `r7i.2xlarge` as soon as the Standard quota frees.
3. **Wave 1 opens with M-12**, whose job and expectations are already in place
   (`infra/aws_pg/jobs/mercator_m12.py`, stages `identify` and `probe`). §8's edges: M-12 first,
   M-Q before M-11 and before M-6, M-E3 before M-7, M-G before M-C9. `check_deps` enforces them.
4. **M-Q is the highest-leverage unbuilt arm** — it gates both M-11 and M-6. `infra/pg/gauge_fix.py`
   already carries the gamma-fold primitive (`norm_scale_transfer`, with its own
   function-equivalence dry-run), so the arm's stage 1 is the fold-plus-rotation gate on real PG1
   weights rather than new mathematics.

### Two anchors that must NOT be cited as the queue states them

- **"r=8 carries 75.3% task recovery"** does not exist in any W1-D row. Cite the measured capture
  fractions (own-SVD 0.5169, universal-highway 0.2119 at r=8).
- **"damage ~ motion^1.42"** is scale-dependent: 1.4175 on `ppl/ppl_base` (R² 0.873) and 1.9921 on
  the excess scale (R² 0.934), over the same nine REFEREE rows. Any citation names its scale.

### Standing infrastructure note for the director

Twelve DARWIN/HUMBOLDT-era jobs remain un-acked in the durable active-jobs registry, surfaced when
the reconciler heartbeat was repaired. They are another program's records and were deliberately
left: `pg reconcile` will keep alarming on them until someone acks or re-runs them.

## 2026-08-14 — M-Q stage 1: the gauge gate is GREEN (run of record `results/mercator_mq_hadamard`)

§8 makes M-Q a dependency of both M-11 and M-6, and its stage 1 is the gate that makes the arm
mean anything: if a rotated PG1 is not the SAME FUNCTION as PG1, every later comparison between a
rotated fine-tune and an unrotated one compares two different models.

### Final state

| measurement | value | reading |
|---|---|---|
| identity round trip (rotate by I through the same code path) | **0.0** | the cast/transpose/matmul surgery is bit-exact |
| reassociation floor (constant-scale gauge) | **4.787e-4** | what re-associating the forward pass costs in fp32 |
| fold (gains → 1) | **5.665e-4** | **1.18x** the floor |
| rotation, permutation | **5.503e-4** | **1.15x** the floor |
| rotation, Hadamard | **2.685e-3** | **5.61x** the floor (denser rotation, more arithmetic) |
| hidden stream vs `h → R h` | clean through **layer 17** | all 18 decoder layers exact |

Both gates PASS against the measured floor. The remaining "break" the localizer reports at layer 18
is the FOLD's intended effect, not the rotation's: the final norm's gain has deliberately moved out
of the stream and into `lm_head`, so the last hidden state differs from the unfolded reference by
exactly that diagonal — while the LOGITS agree to 5e-4. Recorded here so it is not later misread
as a defect.

### PRE-DATA AMENDMENT: the gate is read against a measured floor, not an absolute

The spec's gate is an ABSOLUTE 1e-4 on max|Δlogit|. PG1's logits have scale ~53, so that is ~2e-6
RELATIVE — tighter than fp32 delivers through eighteen layers of 2048-wide matmuls before any
gauge is applied. The floor alone is 4.8e-4, seven times the spec's tolerance. Loosening the number
until it passed would be the post-hoc rule swap this house forbids; instead the pipeline's own
reassociation cost is MEASURED and the gauge is required to land within 10x of it, a multiple
frozen before any rotation result was seen. The absolute number is still computed and recorded on
every row, so the spec's original gate stays auditable. The relative gate can still fail — it
failed by 45,000x for six runs, which is how the bug below was found.

### The diagnostic chain (recorded in full; five wrong turns, each one informative)

1. **First run**: `norm_scale_transfer` refused a non-positive diagonal. Real fact about PG1, not a
   bug in the check: the model has **106 negative-gain coordinates across 9 norms**, effective gain
   ranging **−1.821 to 29.314**. The fold-to-1 identity needs no positivity, so it is now done
   directly for any sign; the positive helper is still used where it applies.
2. **Absolute gate unreachable** → measure a floor.
3. **First floor was the wrong control**: the identity rotation came out BIT-EXACT, so it bounds
   nothing about the fold — it does not REASSOCIATE the forward pass, which is what the fold does.
   Replaced with a constant-scale gauge, which is the identity on the function and forces exactly
   that reassociation.
4. **Ordering bug caught by a new assertion**: the identity probe ran before the untie, so it
   rotated the shared `embed_tokens`/`lm_head` storage TWICE. Harmless for the identity, silent for
   anything else.
5. **All-but-one bisect**: removing the projector, the embedding or the head each made the break
   WORSE (583 / 109 / 98 against the full gauge's 24.76), so all seven groups are necessary and
   something else was missing.
6. **Permutation gauge**: also failed (21.60). A permutation commutes with every elementwise
   operation, so the cause was NOT an unfolded per-coordinate diagonal — it had to be a
   residual-facing tensor unrotated or rotated on the wrong axis.
7. **TF32 ruled out**: disabling it changed the numbers not at all — byte-identical — so the break
   was deterministic, not a matmul-precision effect. (TF32 stays disabled: a 1e-4 logit tolerance
   presumes fp32 actually being fp32.)
8. **Layer-by-layer localizer**: first break at **layer 0**, the input embedding, deterministic,
   small relative to the sqrt(d)-scaled stream. That shape is a CONSTANT ADDED to the stream.

**The bug: PaliGemma's `multi_modal_projector` is an `nn.Linear` WITH BIAS, and the gauge rotated
weights only.** A writer contributes `W a + b`, so under `x → Rx` the bias must become `R b`; a
reader's bias lives in its own output space and must not be touched. One unrotated constant vector
in every image position at layer 0 compounded through eighteen layers into 21.6 at the logits.

### Defect ledger, continued

- **M-D11.** The gauge rotated weights but not writer biases. Blast radius: six diagnostic runs, no
  science; caught by the gate it was designed to be caught by. Fixed, and `rotate_model` now
  reports how many biases it rotated and how many reader biases it deliberately skipped.

### Budget accounting note (method limitation, recorded)

`scripts/mercator_budget.py` derives realized hours from `ec2 describe-instances`, which purges
terminated instances after roughly an hour. Of M-Q's twelve diagnostic runs, six were still
resolvable when the ledger was written and six were not, so the recorded W1 figure (**4.506 L40S-h**
against M-Q's own §4 cap of 12 and the wave's 110) is a LOWER BOUND on what those runs actually
cost. Hours must be recorded promptly after each run; a later pass cannot recover them. Wave 0
stands at 0.142 L40S-h of 4 and 1.419 CPU wall-clock hours of its 6 r7i-day allowance.

## 2026-08-14 — Wave 0 closes out: M-C6, M-D5, and M-B1's relaunch

### M-C6 (queue C6) — the OOD baseline, recomputed (`results/mercator_w0f`)

| statistic | value |
|---|---|
| summary cells | **196** (over 21,168 raw) |
| mean AUC | **0.5102** (chance is 0.50) |
| median / p75 / p90 / **p95** / p99 | 0.5058 / 0.5121 / 0.5280 / **0.5407** / 0.5859 |
| max | **0.6904** — bank `anti32`, corpus `vqav2_real` |
| cells at or above the cited 0.69 | **1 of 196** |
| W0-7's own recorded refuter threshold | 0.60 |

The queue's "AUC 0.69 baseline to beat" is a single cell out of 196 whose distribution is centred
on chance, and the cell that produced it is on **anti32, not the core**. The level a
resonance-informed feature must clear is stated as the 95th percentile of that distribution,
**0.5407**, with the per-cell matched comparison as the primary readout. Stage 2 (the rescoring
itself) is COVERAGE-IMPOSSIBLE from existing artifacts: W0-7 banked per-cell AUCs and no per-item
scores, and an AUC of a recombined score cannot be built from per-cell AUCs.

### M-D5 (queue D5) — the cite-verify gate closed

**0 predicted-by · 3 consistent-with · 2 scope-limit · 1 absent.** No MERCATOR finding is predicted
by Ruscio et al.; the binding reason is that its mechanism is plain gradient accumulation with no
preconditioner, while the gradient sink is defined by the gradient-in / motion-out gap that only a
preconditioner creates. Every future citation must go through a row of that table.

### M-B1 relaunched (`results/mercator_b1b`), and why the first attempt was killed

The first run was terminated at **21 of 108 cells** after 2.8 hours. Cause: it took a FULL
symmetric eigendecomposition of every row Gram, and gate_proj/up_proj's are 16384 x 16384 — minutes
per cell, eighteen layers per type. **My budget estimate was wrong**, and the honest fix is not a
bigger budget but not computing what is never used: the banks use the bottom-32 and top-32
eigenvectors and nothing in between, so the subset driver returns the same vectors for a fraction
of the cost, and the trace comes exactly from the diagonal. Where a full spectrum was affordable it
is still banked; where it was not, the extremes and the exact trace are banked and the row says so.

down_proj's 18 cells from the terminated run are already banked on S3 and were not lost — the arm
writes each cell's banks as it goes, which is why terminating it cost only wall-clock.

**First numbers from the terminated run, recorded because they are real measurements** (they will
be superseded by the complete run): down_proj L17 avoidance ratio 0.0475 with core/haar
leverage_max 28.95; gate_proj L0 ratio 0.0611 with core/haar leverage_max 47.10. The output side
shows both strong avoidance and strong leverage concentration.

### Defect ledger, continued

- **M-D12.** M-B1 computed full eigendecompositions of 16384-wide row Grams and overran its budget.
  Blast radius: one terminated run, 2.8 CPU-hours, no science lost (per-cell banks are durable).
  Fixed by computing only the extreme eigenpairs, with a unit test asserting the subset path agrees
  with the full one on eigenvalues, eigenvectors up to sign, the avoidance ratio and the battery.

## 2026-08-14 — session close: state, and what the next session picks up

### Verified state

**90 unit tests pass** (core 24, program 18, instruments 48) plus the CEQ suite 8/8 and the full
instance dry-run. Coverage **48 arms / 53 queue items / 0 uncovered**. Nine job modules import and
build their parsers under the pre-launch gate.

| wave | complete | running | planned |
|---|---|---|---|
| K | 1 | – | – |
| W0 | 12 | 1 (M-B1) | – |
| W1 | – | 1 (M-Q, stage 1 green) | 16 |
| W2 | – | – | 8 |
| WP | – | – | 9 |

Realized spend: **0.142 L40S-h of Wave 0's 4**, **4.506 L40S-h of Wave 1's 110** (a lower bound;
see the accounting note), **1.42 CPU wall-clock hours** of Wave 0's 6 r7i-day allowance. Waves 2
and P untouched; curiosity reserve untouched at 25 h.

### What is genuinely settled

- §8 steps 1-4 are complete: worktree and spec-fork diff, the Wave-K critic fold, the weight-free
  dry-runs on an instance, and the freeze (`mercator-freeze`).
- Wave 0 has artifacts of record for twelve arms; M-B1 is the thirteenth and is streaming.
- M-Q's stage-1 gauge gate is GREEN, which is what §8 requires before M-11 and M-6 can run.

### What the next session picks up, in order

1. **Collect M-B1** (`results/mercator_b1b`, r7i.4xlarge, all seven types in one pass on the
   extremes path). Then Wave 0 is closed and the coverage table can be rendered filled.
2. **M-Q stage 2** — the arm's actual science: fine-tune rotated-align vs rotated-Hadamard vs
   unrotated at the same recipe and seeds, and measure realized core motion. The gauge is proven;
   what remains is the training harness (`darwin_train.ExactAdam` is the reuse) and the three-way
   comparison. Note §0.2.7 plus amendment A1: M-Q is an optimizer-mechanics arm, so approximate
   Adam is prohibited and `offload_exact_fp32` must be stated.
3. **M-12** — implemented (`infra/aws_pg/jobs/mercator_m12.py`, stages `identify` and `probe`),
   expectations pre-logged, not yet launched. §8 runs it first in Wave 1.
4. The remaining fifteen Wave-1 arms, then Waves 2 and P.

### Three things that must not be quietly re-broken

- **The gauge rotates writer BIASES.** PaliGemma's multimodal projector has one; leaving it
  unrotated cost six diagnostic runs to find.
- **M-8's incumbent is the ACTIVATION-magnitude address**, not the gradient-magnitude one. The
  arm's verdict reverses between the two.
- **Anchors:** "75.3% at r=8" does not exist in W1-D, and the damage power law is scale-dependent
  (1.4175 on `ppl/ppl_base`, 1.9921 on the excess scale, same nine rows).

## 2026-08-14 — M-B1, third launch (`results/mercator_b1c`): Lanczos

The second attempt (`results/mercator_b1b`) completed its 24-checkpoint stream and all 18
down_proj cells, then measured **~9 minutes per gate_proj cell** — barely better than the full
decomposition the subset driver replaced. My reasoning for that optimisation was wrong: LAPACK's
index-subset routines still perform the whole Householder tridiagonalisation and only shorten the
eigenvector back-transform, so subsetting does not avoid the cubic term at all.

Lanczos does, because it touches the matrix only through matrix-vector products. The small end is
obtained from the LARGE end of (cI − A) with c = trace(A), which bounds the spectrum of a PSD
matrix — Lanczos converges well on the algebraically largest eigenvalues and worst on the small end
of a PSD matrix, and the eigenvalues map back exactly as λ = c − μ. The shift goes through a
LinearOperator rather than materialising cI − A, which would be another 2.1 GB array at n = 16384.

Terminated `b1b` and relaunched with all seven types in one pass. Expected shape: ~2.1 h of stream
plus minutes of eigen-work, against the 300-minute budget.

### Defect ledger, continued

- **M-D13.** The first fix for M-D12 (a dense subset driver) did not actually reduce the cost,
  because the cubic term is in the tridiagonalisation rather than the back-transform. Blast radius:
  one terminated run's worth of wall-clock; down_proj's 18 cells were banked and are durable. The
  lesson is that "compute fewer eigenvectors" and "do less work" are different statements, and only
  the second one was ever the goal.

## 2026-08-14 — Wave 1 opens: M-12 identify (`results/mercator_m12_id2`)

Wave 1 was opened while M-B1 — the last Wave-0 arm — was still streaming on CPU. M-12 consumes no
Wave-0 output, and the two arms that CORRECT anchors (M-A7, M-D1) had both completed, which is the
reason §8 orders the waves. Recorded here rather than left implicit.

### Induction heads found

**10 of 144 heads** (18 layers x 8) clear the frozen threshold of 0.20, at layers
**5, 11 (x4), 13, 14 (x3), 16** — a plausible induction profile, concentrated in the upper-middle
of the stack. Prefix-matching score: mean 0.0560, p95 0.2747, max **0.9163**. The threshold sweep
is reported so the cut is auditable: 0.05 -> 32 heads, 0.10 -> 21, **0.20 -> 10**, 0.30 -> 7,
0.40 -> 5.

### THE REFUTER DOES NOT FIRE — AND THE PRE-LOGGED DIRECTION IS CONTRADICTED

Read energy of the induction heads' own q slices, against the row's own controls:

| quantity | value |
|---|---|
| induction heads, core32 read energy | **0.011318** |
| haar twin band | [0.014897, 0.016610] |
| twin mean | 0.015647 |
| **core / twin** | **0.7233** |
| within the twin band? | **No** — below it |
| surprise | deviation 0.004329 against a 0.000676 threshold (6.4x the control spread) |

The arm's REFUTER is "induction heads' read overlap with sink within twin band". The overlap is
NOT within the band, so the refuter as literally worded does not fire. But it sits BELOW the band:
**PG1's induction heads read the sink LESS than a matched-random subspace of the same dimension
does.** The direction pre-logged before the run was the opposite — "induction heads read the sink
MORE than the twin band; they are principal readers of it."

**This is a one-sided-threshold problem in the refuter's own wording**, and it is recorded rather
than reinterpreted. The refuter was written as if the only alternative to "more" were "the same",
so a result in the third direction passes a gate that was never meant to admit it. The honest
statement of what was measured: induction heads' read of the sink is 0.72x the matched-random
level, outside the twin band, in the direction opposite to the hypothesis. Whether that is a
finding about induction heads, about the sink, or about the read-energy statistic belongs to the
director.

Stage (c), the position-vs-induction discriminator, and stage (b), the two-clock overlay on the
OLMo suite, are the arm's remaining cells.

## 2026-08-14 — M-B7: the language anomaly replicates, survives its covariates, and is NOT specific to the core (`results/mercator_b7`)

Per-language activation energy at the q_proj input, 48 XNLI premises per language, all 18 layers,
full twin battery. Between-language coefficient of variation of the layer-mean energy:

| bank | CV across the 5 languages |
|---|---|
| anti32 | **0.006373** |
| **core32** | **0.004558** |
| complement32 | 0.001940 |
| haar32 twins | **[0.000763, 0.001539]** |

core32's per-language energies: ar 0.19706, en 0.19785, ru 0.19799, sw 0.19605, zh 0.19828.

**Both branches of the REFUTER fail to fire.** The spread is outside the haar twin band (surprise
deviation 0.00351 against a 0.00086 threshold), and the two covariates that could have produced it
without any language-specific structure — script family and tokenization density — explain only
**R² = 0.277**, despite tokens-per-character ranging from 0.245 (en) to 0.682 (zh). Coefficients:
latin −0.000678, tokens/char +0.000906.

**But the full battery says the anomaly is not about the sink.** anti32 — the TOP of the consensus
Gram — varies MORE across languages than core32 does, and complement32 also sits above the haar
band. What replicates is that STRUCTURED subspaces of the residual stream carry more
language-dependent energy variation than matched-random ones; the core is not the extreme case,
it is the second. Reading F9a's "sink energy shifts across languages" as a fact about the SINK
would be reading a fact about structure as a fact about one structure.

Recorded as measured. n = 5 languages and the covariate fit is descriptive at that n, which the
artifact states in its own output.

### Defect ledger, continued

- **M-D14.** The Lanczos M-B1 run (`results/mercator_b1c`) died after five checkpoints with
  `httpx.RemoteProtocolError` — the Hub closed the connection mid-file at 1.2 GB of an expected
  5.0 GB. Not a code defect; a transport failure across a stream that moves hundreds of gigabytes.
  Fixed with a BOUNDED, COUNTED retry at that boundary only: transport errors retried up to four
  times with the partial snapshot deleted first, everything else (missing repo, gated repo, shape
  mismatch) still propagating on the first occurrence, and the per-checkpoint retry count written
  into the result JSON so a flaky run is visible rather than indistinguishable from a clean one.
  Relaunched as `results/mercator_b1d`.

## 2026-08-14 — two instruments built while M-B1 streams

### The wave assembler (§8 step 8)

`infra/aws_pg/jobs/mercator_assemble_wave.py` pulls every arm recorded COMPLETE, concatenates
their atlases into the program's single `atlas.parquet`, renders the §3 complete-sweep figures and
writes the filled coverage table. Three properties are enforced because each is a defect class
§0.1 names: the arm list comes from `ArmStatus` rather than from what happens to be on S3 (so a
missing artifact is an error, not a smaller table); a figure whose statistic carries the full
battery must draw all of it, and one whose statistic never carried the battery is EXEMPTED
EXPLICITLY with the missing banks listed; and every row keeps its own `commit_sha`, with the
summary stating that the assembly carries one sha per RUN — the exact thing the Wave-K critic
found DARWIN's own assembly being cited against.

### The re-census (`infra/aws_pg/jobs/mercator_recensus.py`) — the unlock for four blocked cells

DARWIN's census banked only the eigenVALUE vector per cell. Four things are blocked on that and
this removes it once: **M-9a's cross-layer verticality**, **M-9a's published-outlier-index
comparison** (which needs spike INDICES, and the census banked a spike COUNT), **M-8's four
missing ground truths** (the predictor can only be scored against a MEASURED address, and only the
gemma-2b/PG1 family has one banked today), and **M-9b** and **M-C4**, which both project onto a
foreign base's banks.

The estimand is unchanged — same selection rule, same Gram, same normalisation, same
`darwin_census` code including its header-only preflight. Only the eigenvectors are additionally
written out, plus the two coordinate statistics that need them. The selection is RE-RUN rather than
reused, because a roster is a live query and the census is defined by the cloud it sums over;
pairing today's eigenvectors with yesterday's roster would bank a Gram nobody computed. gemma-2b is
the positive control and is gated: the pipeline must recover the known structure on the family it
was developed on, or a foreign-base number is uninterpretable.

Both are blocked only on the Standard vCPU quota, which M-B1's r7i.4xlarge holds entirely.
