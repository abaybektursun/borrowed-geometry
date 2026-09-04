# DARWIN — execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Spec: `2026-08-12_darwin_program_spec.md` (authoritative copy = this worktree's).
Worktree `../ntm-frozen-gemma-darwin`, branch `science/darwin`.
Format: `date · what changed · why · what's open`. Never backfilled.

Registers: **A = ATLAS** (discovery, no confirmatory weight) · **B = GRAD/STAGE2** (pre-registered).
Executor: `darwin-executor`. Per §0.1 this journal records and gates; it does not conclude.

---

## 2026-08-12 · Phase 0 opened — worktree, reuse ledger, confounds found

**What changed.**
- Worktree `../ntm-frozen-gemma-darwin` created on branch `science/darwin`.
  *Defect D0 (caught + fixed before any work):* the branch was first cut from the checked-out
  head `science/latablate` @ `25e6cf5a`, which is **1282 commits behind `main`** and does not
  contain the HUMBOLDT tree at all. Recreated from `main` @ `06a6bdfe`
  (`Merge pull request #111 from abaybektursun/science/humboldt`). Blast radius: none — caught
  before any file was authored. Recorded because §0.1 makes defect accounting first-class.
- Spec + ideation record (`00`–`08`, 532 lines) copied into the worktree.
- `.pgvenv` symlinked at the **worktree root** (not `infra/aws_pg/`): `infra/aws_pg/pg` resolves
  `DIR="$(dirname $0)/../.."` and execs `$DIR/.pgvenv/bin/python`. Verified live —
  `pg ps` → `no pg-lineage instances running -> $0 GPU spend`.

**Reuse-ledger verification (§13) — grepped, not trusted.**

| Ledger row | Verified | Evidence |
|---|---|---|
| HUMBOLDT jobs (projector, twins, A1–B4) | YES | 34 humboldt paths in `main`; `infra/pg/humboldt_{core,act,weights,smoke}.py`, `infra/aws_pg/jobs/humboldt_{a1..a5,b1..b4,figures,offline_gate,corpus_probe}.py` |
| banks | YES | `s3://…/humboldt/banks/` = **900 objects** = 7 types × 18 layers × 7 bank ids (882) + 18 `q_proj__gramV_bottom128.npy` |
| B1 series + normal bands | YES | `humboldt/humboldt_b1/` — 1782 `vectors/B1__eU__*.npy`, 66 `meta__<model>__<corpus>.{json,npz}`, 5 models × 5–7 corpora |
| consensus-Gram + rotation null | YES | `infra/aws_pg/jobs/invariant_core.py` (389 lines) present in tree |
| battery + bootstrap_S_ci + B3 tasks | YES | `infra/pg/battery_tasks.py` (1006 lines) |
| π0/π0.5 re-shell | PARTIAL | `infra/pg/lacuna_{core,shell,units}.py` present; `humboldt_act.load_model(kind="policy_reshell")` builds π0 via `LS.build_row_policy(m,"pi0",embed="own")`. **π0.5 config is NEW** (ledger already says so) |
| LIBERO harness | YES | `infra/pg/ctrliface_lerobot.py` (171 lines) present |
| compute_baselines.py | YES | `scripts/compute_baselines.py` present |

**Confounds / spec-vs-artifact gaps found at ledger verification.** All are pre-freeze, so they
are **amendments**, not addenda. Each is fixed in the direction that preserves the spec's
scientific intent, never in the direction that makes the arm cheaper.

- **A1 — `topsigma32` is not in the bank library.** §2 and §7 both require a `topsigma32`
  column ("structured control, top-k vs bottom-k, never Haar alone"), and §3 names it in the
  standing control battery. The S3 library ships `core32 / anti32 / bottomsigma32 /
  complement32 / haar32_s{0,1,2}` only — HUMBOLDT's A3 computed `topsigma32` **in-job** and
  banked only the resulting angle vectors (`A3__ang_base__*__topsigma32.npy`), never the basis.
  *Fix:* `humboldt_core.sigma_subspaces(W0, k)` already returns `top_k` as its second value, so
  the basis is exactly re-derivable from the base matrix with code that is already frozen and
  already unit-tested. DARWIN derives `topsigma32` for all 7×18 cells in W0-0 (new preflight
  arm), publishes it into `s3://…/darwin/banks/`, and bit-identity-checks the co-derived
  `bottomsigma32` against the HUMBOLDT library as the gate that the derivation path matches.
  Structured-control coverage is thereby restored to every arm rather than silently dropped.

- **A2 — W0-1's frozen `|h_i|` criterion is not computable from the B1 artifacts.** §4/W0-1
  freezes "coordinates with median |h_i| > 5× the global median, computed per layer per model
  from existing B1 series" and §8 makes W0-1 the FIRST arm, because it scopes the whole program
  (core coords = outlier dims ⇒ several arms re-scope to "known trick, new guarantee").
  But B1 recorded, per token, only `e_U = ‖UUᵀh‖²/‖h‖²` — a per-bank scalar. **No
  per-coordinate activation magnitude was ever written**, so the median-|h_i| list cannot be
  built from `humboldt_b1/` at any cost. Verified by exhaustive listing: every one of the 1782
  vectors matches `B1__eU__<model>__<corpus>__L<k>__<site>.npy`; the `meta__*.npz` carry only
  `token_id / position / window_idx`.
  *Fix:* split the arm. **W0-1a** (CPU, unchanged intent) computes the bank-side object — per
  layer/type top-leverage coordinate lists from the banks, for core32 and every twin. **W0-1b**
  (GPU, new, ~0.3 GPU-h) harvests the missing object: per-coordinate median |h_i| at the three
  Phase-B sites over the *same* B1 windows, replayed from the frozen `meta__*.npz` token ids so
  the token set is identical to B1's rather than merely similar. The 5×-median rule is applied
  unchanged. W0-1b is the first GPU job launched and its result gates the `outlier_overlap`
  scope flag on every affected downstream row, preserving §8's ordering requirement in the only
  way the artifacts permit. The alternative — dropping to a proxy computable from `e_U` — was
  rejected: it would answer a different question and §0.1 forbids silent coverage shrinkage.

**What's open.** `darwin_core` + instruments (Phase 1); the remaining §13 NEW-instrument
dry-runs; π0.5 re-shell build; the spec-fork diff (runs at freeze, §0.2.2).

---

## 2026-08-12 · Phase 1 — core library, Wave-0 instruments, three defects caught

**What changed.** `infra/pg/darwin_core.py` (two-register atlas, §11 expectation protocol, §5
graduation calculus, §10 surprise log, §3/§7 enforcement), `infra/pg/darwin_w0.py` (Wave-0
instruments), `infra/pg/darwin_program.py` (the arm registry — one machine-readable source for
§3's coverage enumeration), `infra/aws_pg/jobs/darwin_w0.py` (W0-0/1a/2),
`infra/aws_pg/jobs/darwin_w0_outliers.py` (W0-1b), `infra/aws_pg/jobs/darwin_w0_reanalysis.py`
(W0-1c/W0-7), plus `scripts/darwin_{stamp.py,check.sh,launch.sh}`. **48 weight-free tests across
four files, all green**, wired into the pre-launch gate so no launch can ship code that fails them.

**Defects caught before they could reach an artifact.**
- **D1 — stale provenance.** `infra/pg/humboldt_provenance.json` is COMMITTED in the tree, so
  `humboldt_core.commit_sha()` resolves it on the instance and would have stamped **HUMBOLDT's**
  sha onto every DARWIN atlas row — precisely the failure §0.18 exists to prevent. Fixed:
  DARWIN carries its own `darwin_provenance.json`, `darwin_core.provenance()` asserts
  `program == "darwin"` so a missing stamp fails loud instead of silently inheriting, and
  `Atlas.__init__` re-stamps `self.sha`. Verified live: the W0-0 smoke manifest carries
  `bc2d0efd0856` / `provenance.program = darwin`.
- **D2 — a G-gate that would have failed on correct inputs.** §9 step 4 words G1 as bank
  re-derivation **bit-identity**. Bit-identity of a *basis* is not well posed: within a
  degenerate singular subspace any rotation is an equally correct answer, and LAPACK's choice
  depends on BLAS thread count. Worse, the obvious numerical reading (max principal angle < 1e-8)
  is **below the arccos noise floor** — cos θ = 1 − O(2⁻⁵²) there, so arccos loses half the
  mantissa and two bit-equivalent subspaces still report ~1.5e-8 rad. Fixed: the gate is on the
  SUBSPACE (`max principal angle < SUBSPACE_ANGLE_TOL = 1e-6`, >10× headroom measured), and
  element-level agreement plus literal bit-identity are RECORDED alongside.
  **The W0-0 smoke vindicated this empirically**: G1a passed at worst angle 5.77e-8 with
  `max_abs_diff_sign_aligned = 4.4e-13`, and `bit_identical` was **false for 4 of 4 correct
  cells**. Both the literal bit-identity gate and a 1e-8 angle gate would have halted the program
  on correct arithmetic.
- **D3 — dead code in W0-1c** (`if False else`, an unused placeholder constant) and an unused
  local in W0-2, both caught by the pyflakes stage of `darwin_check.sh` before launch.

**Executed.** W0-0 smoke (4 cells, r7i.2xlarge, exit 0, 333 s) → full W0-0 in flight, 72/126
topsigma32 banks derived and synced at time of writing.

---

## 2026-08-12 · Spec revised by the research director — L40S-only compute, exact-Adam rule

**What changed.** The director revised §0.2.7, §4 wave headers, §6 caps and §12 while Phase 1 was
in flight, and separately directed: *"p5 should be dropped from --type lists entirely, since it
only adds retry latency before the inevitable g6e fallback."*

Substantive deltas absorbed:
1. **GPU = g6e L40S only.** H100 inaccessible as of 2026-08-12; single-GPU nodes under the
   32-vCPU G quota → 4 concurrent. p5 removed from every launch path.
2. **8-bit / approximate Adam is PROHIBITED** on any arm whose science touches optimizer
   mechanics (W1-Q/S/T/U, W2-A/B, S2-A/B): the second-moment representation is the object under
   study, so approximating it is a confound. 3.3B-class full FT on 48 GB instead uses
   CPU-offloaded optimizer states with exact fp32 Adam math (gradient checkpointing + bf16 params).
3. **Budgets re-denominated in L40S-hours**: W1 ≤ 80, W2 ≤ 120, WP ≤ 30, stage 2 ≤ 450,
   curiosity reserve 30. Stage-2 caps are **re-anchored at G0** by frozen rule
   `cap = 1.25 × (measured per-run cost × planned run count)`, from WP-1's measured cost.
4. S2-A gains an explicit degradation order: drop co-training arm → drop suite 2 → halve
   checkpoint density.

**Actions taken.** Worktree spec copy re-synced and **§0.2.2 fork check run early and clean**
(`diff` vs the director's copy → identical). Both new constraints are encoded as CODE rather than
convention, because each is a constraint a job could violate silently:
`darwin_core.check_instance_types` refuses any `p5*`/`p4*`/`p3*` type and is invoked by
`scripts/darwin_launch.sh` before the stamp; `darwin_core.check_optimizer` refuses an approximate
optimizer on any arm in `OPTIMIZER_MECHANICS_ARMS` and forces the offload configuration to be
stated explicitly rather than defaulted. Both are unit-tested in both directions. Arm-registry
caps re-denominated to L40S-h. House memory `feedback_aws_gpu_preference` updated — it previously
recorded the now-superseded "p5 H100 first" rule.

**What's open.** Freeze (coverage enumeration + Wave-0 expectation rows + tag); Wave-0 execution;
Wave-1 instruments.

---

## 2026-08-12 · FREEZE — tag `darwin-freeze` @ `ef2c0f73`, 2026-08-12T22:47:34Z

**What changed.** `scripts/darwin_freeze.py` rendered the §3 coverage enumeration and the §11
expectation store from `infra/pg/darwin_program.py`, then the tag was applied as one explicit
command (the script deliberately does not tag as a side effect).

- **50 arms** enumerated: W0 16 · W1 24 · W2 6 · WP 1 · S2 3.
  Registers: **ATLAS 30** (no confirmatory weight) · **GRAD 17** · **STAGE2 3**.
  20 arms name an incumbent; 20 carry a dose knob.
  (The count exceeds the spec's "~45" because §4/W0-1 is executed as W0-1a/1b/1c per amendment
  A2, and W0-0 is the new bank-derivation preflight per amendment A1.)
- **50 expectation rows** pre-logged, one per arm, content-addressed as `<arm>::<sha1[:10]>` so an
  edited expectation cannot reuse its predecessor's id. Written to
  `2026-08-12_darwin_expectations.jsonl` BEFORE any Register-B contrast runs.
- **§0.2.2 fork check: PASS** (worktree spec byte-identical to the director's copy).
- Coverage table: `2026-08-12_darwin_coverage.md`. Freeze stamp: `infra/pg/darwin_freeze.json`.

---

## 2026-08-12 · Wave 0 execution — five arms landed, one defect caught by its own gate

**Executed (all `r7i.2xlarge --no-weights` unless noted).**

| arm | rows | result (RECORDED — no interpretation, §0.1) |
|---|---|---|
| W0-0 | 378 | 126/126 cells; **G1a PASS**, worst subspace angle 6.83e-8 (tol 1e-6); 126 topsigma32 banks published to `darwin/banks/` |
| W0-1a | 7056 | mean >5x-median leverage-spike count per bank: core32 **225.8**, topsigma32 66.9, bottomsigma32 53.2, anti32 0.73, complement32 0, haar32_s{0,1,2} 0 |
| W0-2 | 8680 | mean cross-layer shared spiky-coordinate fraction **0.574** over 1071 core32 layer-pairs → **W1-R routes `global`** by the frozen ≥0.5 rule, recorded as a gate before W1-R runs |
| W0-7 | 21364 | best mean band-deviation AUC **0.690** over 196 (model, corpus, bank) summaries; 28 surprise rows. Named REFUTER (AUC ≤ 0.6 everywhere) did not fire |
| W0-1b | in flight | g6e.2xlarge; 1080 vectors banked at time of writing |

**G1a's empirical vindication of amendment D2.** Across all 126 cells the re-derived
bottomsigma32 was **bit-identical in only 36**, while every cell agreed to a max principal angle
of ≤6.83e-8 and element diffs ~1e-13. The spec's literal "bit-identity" gate would have halted
the program on 90 correct cells; a 1e-8 angle gate would have halted on essentially all of them.

**Defect D4 — a smoke that made its own gate meaningless (caught by the gate, on the instance).**
The first G1 run exited 1 with `G1_gram_rederivation_subspace_identity` FAIL at max principal
angle **1.5705 rad ≈ π/2** (mean cos² 0.385). Diagnosis: `--smoke` truncated the fine-tune cloud
to 3 checkpoints, and **the consensus Gram is defined by the cloud it is summed over** — the
bottom-32 eigenspace of a 3-fine-tune Gram is simply not the object HUMBOLDT's core32 was derived
from, so the comparison was between two different matrices. The instrument was right; the smoke
configuration was invalid. Blast radius: one ~10-minute r7i run; **no recorded science row is
affected** (smoke prefixes are excluded from assembly by `SKIP_SUFFIXES`).
*Fix:* `--smoke` now truncates types/layers only (cells are independent); cloud truncation moved
to an explicit `--max-fts`, and when the cloud is incomplete the identity comparison is
`gates.record(...)` rather than `gates.require(...)`, because a gate on incomparable objects
cannot mean anything. `cloud_complete` is carried in the manifest and in the gate evidence.
The real G1 (24 fine-tunes × 6 residual types × 18 layers) is in flight.
`down_proj` is recorded as a **coverage gap with its reason** (its Gram is 38.7 GB over 18 layers,
past r7i.2xlarge; §0.2.7 names r7i.4xlarge as the escape) rather than silently dropped.

**Also built.** `infra/pg/darwin_figures.py` — complete-sweep plotting per the house rule (all
points, all control curves, CI bands, provenance footers) with `assert_controls_drawn` so a
Haar-only figure fails loud on the FIGURE, not merely in the table; and
`infra/aws_pg/jobs/darwin_assemble.py`, which concatenates every arm into one `atlas.parquet`,
renders `coverage.md` joined against what actually landed (a silently-shrunk arm shows as
`n_rows = 0` rather than as an absence), plus `surprise_log.parquet` and a `graduation.parquet`
that is written **empty and labelled** rather than omitted.

**Test count: 57 weight-free tests across five files**, all green and wired into the pre-launch
gate.

**What's open.** G1 + W0-1b in flight. Not yet implemented: W0-3/4/5/6/9/10/11/12/13 (external
rosters — each needs its own mechanical selection log), W0-8's eval half, all of Wave 1, Wave 2,
Wave P, and stage 2.

---

## 2026-08-12 · W0-1b + W0-1c landed; defect D5; POST-FREEZE ADDENDUM W1-N4 (CEQ) received

**W0-1b (GPU, g6e.2xlarge) — complete.** 5400 rows, 2700 vectors. All 5 B1 models
(gemma-2b, pg1-pt224, pg1-ft-vqav2, pg1-ft-refcoco-seg, pi0-reshell) x 5 text corpora, windows
replayed from B1's own frozen `meta__*.npz` token ids (97 wikitext / 97 code / 2215 parallel /
12 repetition / 1 longdoc per model). Amendment A2's missing object now exists.

**Defect D5 — the NaN guard caught an undefined statistic, and behind it a one-sided threshold.**
W0-1c's first run exited 1: `outlier_overlap_enrichment: NaN value`. Cause is scientific, not
mechanical — W0-1a records **zero** >5x-median leverage coordinates for the haar and complement
twins, so for those banks the expected intersection is 0 and enrichment divides by zero. The
atlas correctly refused to write NaN into `value`.
*Fix, in the direction that preserves the comparison:* Jaccard is still well defined when one set
is empty (0), so it is recorded for every bank; enrichment and the hypergeometric tail are
recorded only where defined, and an explicit `outlier_overlap_undefined` row is written where
they are not. Dropping those cells would have silently deleted the very twin band the REFUTER is
decided against.
*Second, deeper issue found while fixing the first:* if every twin's Jaccard were exactly 0 the
twin spread would be 0 and the 2-sigma surprise test **could never fire, however large the core's
overlap** — a one-sided threshold (feedback_one_sided_thresholds). Now `twin_band_degenerate` is
recorded as its own outcome, `outside_twin_band` is `None` rather than a quiet `False` in that
case, and `twin_max` + `core_minus_twin_max` ride along so the cell stays decidable without
re-running the arm. In the event the branch did not fire (0/30 degenerate), but a null that can
only ever read one way is not a null.

**W0-1c — complete.** 9914 rows, 30 surprise rows. **30 cells (model x type); core32's mean
Jaccard against the massive-activation set exceeds its own twin band in 13; 0 degenerate.**
Examples, recorded without interpretation: `gemma-2b/k_proj` core 0.385 vs twin-max 0.022
(gap +0.364); `gemma-2b/q_proj` core 0.252 vs twin-max 0.297 (gap −0.046). The
`outlier_overlap` scope flag of §8 therefore applies per-cell, not globally — the artifact
supports that resolution and the director's mining will decide what it means.
`down_proj` carries a recorded coverage gap: `down_proj_in` is not a Phase-B site (§2.1 cost
exclusion), so its banks have no activation counterpart.

**Assembly ran.** `darwin/darwin_figs/`: one `atlas.parquet` (39638 rows at the time, 5 arms),
`coverage.md` joined against what actually landed, `surprise_log.parquet` (9 surprises),
`graduation.parquet` written empty and labelled, and **67 figures** with all control curves, CI
bands and provenance footers.

**POST-FREEZE ADDENDUM RECEIVED — W1-N4, core-exact quantization (CEQ).**
`2026-08-12_darwin_addendum_ceq.md` + `2026-08-12_darwin_ideation_record/09_ceq_dryruns/`
appeared in the worktree, dated after `darwin-freeze`. Handling per the addendum rule:
- **The frozen spec is NOT edited.** §0.2.2's fork check diffs my copy against the director's,
  and a retrofit would trip it (the mechanism installed after the TESSERA spec-fork incident).
  Re-verified after folding the addendum: **fork check still PASS, byte-identical.**
- **Dry-run gate re-run in this worktree as the addendum instructs: 8/8 PASS.** Reproduced
  T1 routing exactness 5.33e-15 · T2 fold+rotation 1.67e-15 · T3 block≡routing 8.88e-15 ·
  T4 per-layer exact 0.0 vs 1.33 unprotected, end-to-end only 1.48x · T5 union rank 12/24 ·
  T6 leak law deviates from linearity by 1.4e-12 over four decades · T7 routed-bulk error
  ratio 3.9x · T8 Adam basis-dependent 0.979 vs SGD 7.8e-16.
- **The corrected claim register is binding on this arm's rows**: per-matrix core action and
  single-layer lane writes are exact and may be recorded as such; **end-to-end core-lane purity
  is NOT claimable** (first-order in bulk noise) and no row may assert it; vault-reuse error is
  recorded as predicted-vs-realized against the leak law.
- **Arm e is LICENSED.** Its precondition is W0-2's frozen threshold (mean shared-coordinate
  fraction ≥ 0.5); W0-2 measured **0.574**, so the global rotation variant is in scope. That
  precondition was decided by a gate recorded before this addendum existed.
- **Registry + coverage updated**: W1-N4 enters `infra/pg/darwin_program.py` carrying
  `source = ADDENDUM 2026-08-12_darwin_addendum_ceq.md`, so every row it emits is attributable to
  the addendum rather than to the frozen spec, and the coverage table renders a `source` column.
  Totals now **51 arms** (W1 25; GRAD 18). One new expectation row logged (51 total).
- **The freeze moment is preserved.** `darwin_freeze.py` no longer restamps on re-run: it carries
  `frozen_utc = 2026-08-12T22:47:34Z` and the original sha forward and appends an
  `addendum_events` entry instead. Moving the freeze timestamp would erase the ordering §11's
  blind protocol depends on.

**What's open.** G1 in flight. Not yet implemented: W0-3/4/5/6/9/10/11/12/13, W0-8's eval half,
Wave 1 (now 25 arms incl. W1-N4), Wave 2, Wave P, stage 2.

---

## 2026-08-12 · G1 PASSED — the consensus-Gram re-derivation gate (§9 step 4)

**Result.** 432 atlas rows, 108 spectra. **216 cells** (6 residual types x 18 layers x
{core32, anti32}), re-derived from the **complete 24-fine-tune cloud** (`cloud_complete = true`),
each ΔW differenced against the base in fp64 and accumulated into G = Σ ΔWᵀΔW/‖ΔW‖²_F.

    G1_gram_rederivation_subspace_identity : PASS (required)
    worst max principal angle  6.495e-08   (tol 1e-06)
    worst cell                 q_proj L0 core32, mean cos² 0.9999999999999993,
                               max element diff after sign alignment 3.26e-11
    bit-identical cells        0 / 216

core32 and anti32 are therefore the objects the spec says they are: the bottom-32 and top-32
eigenspaces of the 24-fine-tune consensus Gram, reproduced independently by DARWIN's own code
path from the same checkpoints.

**Amendment D2 is now settled by measurement, not argument.** Across the 216 cells of the actual
G1, **not one was bit-identical** — while every one agreed to ≤6.50e-8 rad with element diffs at
the 1e-11 level. The spec's literal "bit-identity" wording, read as written, would have failed
100% of correct cells and halted the program at runbook step 4; the intermediate reading
(max principal angle < 1e-8) would have failed essentially all of them too, being below the
arccos noise floor. Combined with W0-0's 36/126, the two gates give 252 independently derived
correct cells of which 36 (14%) happen to be bit-identical — the fraction is an artifact of
LAPACK's basis choice, which is exactly why the gate is on the subspace.

**Coverage gap recorded, not dropped.** `down_proj` was excluded from G1: its Gram is
16384² x 8 bytes = 2.1 GB per cell, 38.7 GB over 18 layers, past r7i.2xlarge. §0.2.7 names
r7i.4xlarge as the escape and the arm accepts `--types down_proj --layers <subset>` to run it
there. The reason rides in the manifest as `coverage_gap_down_proj`.

**Preflight status (§9).** 1 worktree + fork diff PASS · 2 weight-free dry-runs PASS (5 test
files, 71 tests) · 3 freeze DONE · **4 G1 PASS** · 5 Wave 0 in progress · 6 G2 battery preflight
NOT YET RUN · 7 offline gate for the GPU arms NOT YET RUN.

---

## 2026-08-12 · ADDENDUM arm W1-N4 implemented (`infra/pg/darwin_ceq.py`, 14 tests)

**What changed.** The CEQ instruments, with the addendum's corrected claim register enforced in
code rather than recorded as advice:
- `core_action_error` — exact under 3-bit bulk quantization (measured <1e-12 here, against a
  naive-reconstruction leak of ~1.2). MAY be asserted (T1/T3).
- `leak_law_check` — predicted ‖ΔW·U‖ vs realized vault-reuse error, exact to 1e-9 over four
  decades. The addendum's graduation clause turns on this ratio, so it is computed once and
  recorded, never re-derived in prose.
- `routed_activation_error` — the T7 readout, recorded as a ratio.
- **No function computes end-to-end core-lane purity, and a test asserts no such symbol exists
  in the module.** That claim was refuted by T4b and must never re-enter through a later edit.

**Two things the addendum implies but does not spell out, made explicit.**
1. *Matched bit budget.* A rank-k vault stores `m·k + n·k` fp16 values (the vault A **and** the
   basis U); a k-column list stores only `m·k`. Arm b must therefore be given the WIDER list —
   `matched_k_for_vault` returns 64 for a k=32 vault at 2048x2048 — or CEQ would win on budget
   rather than on mechanism. `storage_bits` enumerates every scheme's cost, including that arm
   e's n x n rotation amortises across the matrices sharing it.
2. *The routing projection is load-bearing.* `W_bulk·U = 0` exactly, but `Q(W_bulk)·U` does not,
   so the bulk branch is fed `x − U(Uᵀx)`, not raw `x`. A test shows that dropping the
   projection destroys both the exactness claim and the T7 property.

**Defect D6 — `union_basis` returned a basis that did not contain its inputs.** T5's union
construction used un-pivoted QR with a `|diag(R)|` mask. Un-pivoted QR is not rank-revealing: on
a stack of overlapping orthonormal blocks the near-zero diagonals land in the MIDDLE of the
sequence (measured: zeros at positions 8-10 of 14), and every later column of Q is then built by
projecting off the arbitrary unit vectors QR inserted there. The returned basis missed one of its
own inputs by residual **0.51** where the true residual is 0. Replaced with SVD plus an explicit
containment assert. Caught by its own test before any GPU spend.

**Defect D7 — the pre-launch gate had silently narrowed.** `darwin_check.sh` listed two test
files by name and had stopped covering `test_darwin_{figures,ceq,w0_job}.py` as they were added.
It now discovers `infra/pg/tests/test_darwin_*.py` and reports the file count, so the gate cannot
quietly shrink again. This is the §0.1 "silent coverage shrinkage" failure mode applied to the
harness rather than to the science.

**What's open.** G2 battery preflight; the offline gate; the W1-N job module (arms a-f on
gemma-2b); W0-3/4/5/6/9/10/11/12/13; Waves 1/2/P; stage 2.

---

## 2026-08-12 · G2 PASSED (exact); censuses launched; W1-N4 executing

**G2 — battery preflight (§9 step 6). PASS, exactly.**

    anchor      ppl 22.42582860877315 over 61320 tokens
                (s3://…/humboldt/humboldt_b1/invariant_core_func.json, PG1 @ 35e4f464)
    reproduced  ppl 22.42582860877315 over 61320 tokens
    relative error 0.0   (tol 0.02)

The anchor is FETCHED from the artifact at runtime and never written into the job file, so the
gate cannot pass against a stale pasted constant. Exact agreement means the DARWIN process
re-entered the same code path (`invariant_core_func._ppl_blankimg`, eager attention, blank image)
on the same revision and the same window budget — which is precisely what this gate is for: sdpa
on a PG1-class forward and a missing BOS on gemma-2b are both SILENT failures that leave a finite
loss and a quietly wrong battery.

*Two defects caught by reading the callee signatures before launch, not after:* `_load_full_pg1`
returns the MODEL only (I had written a tuple unpack), and its result key is `n_tokens`, not
`n_tok`. Both would have crashed on the instance.

**Preflight is now complete except the offline gate.** 1 fork PASS · 2 dry-runs PASS · 3 freeze ·
**4 G1 PASS** · **6 G2 PASS**. Step 7's "full GPU pipelines minus forward" is discharged in
substance by `test_darwin_w0_job.py`, which runs the REAL arm bodies against a synthetic bank
library with S3 and the Hub stubbed — but it does not yet cover the Wave-1 job bodies, and that
gap is stated rather than papered over.

**W0-3 roster probe (selection only, no downloads).** All four bases clear the frozen ≥12
threshold, so the census-impossible pivot did NOT fire for any of them:
Llama-3.2-3B 12 · Qwen2.5-3B 12 · Mistral-7B-v0.3 12 · gemma-2b 12 (the positive control — the
pipeline must recover known structure on the family it was developed on, or a null on a foreign
base is uninterpretable). Probing before downloading is deliberate: discovering a 4-model roster
after a 200 GB pull is avoidable, and the probe's output is itself the pivot's evidence.

**`darwin_census` — the generic census.** HUMBOLDT's A4 prefilter asserts gemma-2b's exact
geometry, so it cannot census a foreign base at all. The DARWIN version reads the expected
geometry off the BASE's own config, so a derivative is rejected for disagreeing with ITS base
rather than with Gemma. Selection stays mechanical and logged with rejects and
`is_adapter`/`is_merge` flags (§8's PEFT/merge confound row).

**W1-N4 (ADDENDUM) executing.** Smoke first, then the full arm. All six arms reduce to ONE
effective matrix — the routed form materialises as `A Uᵀ + Q(W_bulk)(I − U Uᵀ)` — so every arm is
measured by the same swap-and-evaluate path with no bespoke evaluator. Arm b's outlier columns are
read from W0-1b's RECORDED medians rather than re-derived. Smoke results (1 type, 2 layers, so
not the arm's answer): **core_action_error 2.9e-15 on real PG1 weights**, confirming T1's
per-matrix exactness outside the toy; leak-law rows and KV-ratio rows all present.

**W0-6 + W0-12 implemented.** W0-6 records its cutoff explicitly: §4's "top-400 by downloads" is
~2 TB of checkpoint traffic, past this arm's CPU budget, so the arm walks the same frozen ordering
and stops at `--n-accept` with `cutoff_rank` / `n_examined` / `n_candidates_total` on every row —
a stated parameter, never silent shrinkage. W0-12 emits WAV artifacts plus the rows needed to
locate them and nothing that resembles a measurement, because "no statistics are claimed by this
arm" is its own REFUTER line. Sonification validated locally: 50 notes → 88200 frames at 22050 Hz,
and a constant series does not divide by zero.

**Fleet.** 2 CPU (censuses, quota-saturated at 16 vCPU) + 1 GPU (W1-N4). Zero idle; every
instance self-terminating.

**What's open.** W0-6/W0-12 queued behind the CPU quota; W0-5/8/9/10/11/13 not implemented;
Wave 1 beyond W1-N4; Wave 2; Wave P; stage 2.

---

## 2026-08-12 · Defect D8; the gemma-2b positive control lands; W1-D/W1-O built

**Defect D8 — a selection filter that admitted an unloadable checkpoint.** Census B exited 1 on
its second base:

    OSError: aws-neuron/Mistral-7B-Instruct-v0.3-seqlen-2048-bs-1-cores-2 does not appear to
             have a file named pytorch_model.bin or model.safetensors

Cause: `select_derivatives` tested `any(f.endswith((".safetensors", ".bin")))`. A Neuron-COMPILED
repo ships compiled graphs *as* `.safetensors`, so it passed the suffix test, was selected, and
only failed once the download began — i.e. after the roster was already fixed. The same class
covers TensorRT / OpenVINO / GGUF exports and ONNX-only mirrors.
*Fix:* the check now requires an actual transformers entrypoint — one of `model.safetensors`,
`model.safetensors.index.json`, `pytorch_model.bin`, `pytorch_model.bin.index.json` — so an
unloadable repo is rejected at SELECTION, where rejection is free and gets logged with its
reason, rather than crashing a job mid-cloud. Eight tests added, including the exact shape that
burned the launch (a file set that passes a suffix test and fails the entrypoint test).
*Blast radius:* one r7i run. **No rows lost** — the gemma-2b census in the same job had already
completed and its 545 rows were durable on S3 as `atlas.jsonl` before the crash. §0.2.5's
incremental-save rule did exactly what it exists for.

**W0-3 positive control (gemma-2b) — RECORDED.** The census pipeline was pointed at gemma-2b's
OWN derivative cloud discovered on the Hub, independently of PG1's 24 official fine-tunes, and
recovered the structure the program was developed on:

| bank | >5x-median leverage spikes (mean/cell) | leverage participation ratio |
|---|---|---|
| core32 | 39.06 | 1080.0 |
| anti32 | 5.72 | 1322.3 |
| haar32_s0/s1/s2 | 0.00 / 0.00 / 0.00 | 1929.6 / 1928.8 / 1929.6 |

bottom-32 eigenvalue fraction: **0.000844** against a uniform reference of 0.015625.
This is the control §4/W0-3 needs: the instrument recovers known structure on a known family, so
a null on a foreign base will be interpretable rather than ambiguous. The foreign bases
(Llama-3.2-3B, Qwen2.5-3B in flight; Mistral-7B-v0.3 relaunched with the D8 fix) are the actual
question and are not yet in.

**W1-D + W1-O implemented** (`darwin_w1_surgery.py`) on the same swap-and-evaluate ppl path as
W1-N, so their numbers are commensurable with the quantization arms and with each other.
- W1-D's incumbent is equal-rank SVD of the model's OWN delta. That is the honest choice:
  Eckart-Young makes it the best rank-r fit by construction, so the universal highway basis can
  only win on SHIP COST (65 536 vs 131 072 values per matrix at r=32, because the receiver
  already holds the basis), never on fit. Both numbers ride on every row.
- W1-O's doubly-cold score rank-normalises magnitude and hotness to [0,1] before summing.
  Without that the magnitude term's wider numeric range dominates outright and the arm silently
  becomes magnitude pruning under a different name — i.e. an arm that cannot fail against its own
  incumbent.
- W0-8 now banks `highway_top256` / `core_bottom256`, so W1-D's rank ladder to 256 does not
  re-stream the 24-checkpoint cloud that job already holds.

**Defect D7 follow-up — the gate now loads every job module.** `darwin_check.sh` runs
`python3 -m <mod> --help` across all 10 job modules, exercising top-level imports and the whole
argparse block. Both G2 defects were of exactly that class: invisible to `py_compile` and
`pyflakes`, fatal on the instance.

**What's open.** Llama/Qwen census in flight; Mistral relaunched; W1-N4 and W1-O on GPU.
Unimplemented: W0-5/9/10/11/13, W1 arms other than N4/D/O, Wave 2, Wave P, stage 2.

---

## 2026-08-12 · W0-3 first FOREIGN base lands; defects D9, D10

**Defect D9 — `highway_basis` took the wrong end of the spectrum.** The banks are stored in
ASCENDING eigenvalue order, so the highway top-r is the LAST r columns. The fallback path sliced
`anti32[:, :r]` — the r LEAST-written directions inside the most-written 32, close to the
opposite of what W1-D ships — and would have understated the universal basis at every rank below
32. Extracted to a module-level `highway_basis()` with a width guard and a test that pins the
actual column identities. **W1-O is unaffected** (it uses r = 32 exactly, where the two slices are
the same 32 columns) and W1-D had not run, so no recorded row is contaminated.

**Defect D10 — model construction aborted a census over tensors the arm never reads.** Census A
exited 1 on a Qwen derivative with

    RuntimeError: You set `ignore_mismatched_sizes` to `False`, thus raising an error

A fine-tune that resized its vocabulary is routine and is INVISIBLE to a decoder-geometry
prefilter — its decoder is perfectly well-formed — but `AutoModelForCausalLM.from_pretrained`
instantiates the embedding and lm_head too and refuses. *Fix:* `load_decoder_matrices` now opens
the safetensors shards directly and pulls only the decoder matrices, locating each by SUFFIX
match so the prefix convention (`model.` / `language_model.model.` / bare) is irrelevant, with
zero-or-ambiguous matches failing loud rather than guessing. It also skips constructing ~3B
parameters the arm never touches, so it is both more robust and much faster. Llama-3.2-3B's
census had already completed; its 545 rows were durable before the crash.

*Also observed (infrastructure, not code):* one relaunch failed at the code-upload step with
`S3UploadFailedError … IncompleteBody` when two launches ran concurrently. Transient; the retry
succeeded. Recorded so a future reader does not hunt for a code cause.

**W0-3 — Llama-3.2-3B, the first genuinely FOREIGN base. RECORDED.**
Roster 12 full fine-tunes; geometry read off the base
(hidden 3072, 28 layers, intermediate 8192, head_dim 128, 24 heads, 8 KV heads — nothing like
Gemma's).

| bank | >5x-median leverage spikes (mean/cell) | leverage participation ratio |
|---|---|---|
| core32 | 107.88 | 870.1 |
| anti32 | 2.19 | 2637.7 |
| haar32_s0/s1/s2 | 0.00 / 0.00 / 0.00 | 2893.6 / 2892.7 / 2893.3 |

bottom-32 eigenvalue fraction **0.000456** against a uniform reference of 0.010417 (n = 3072).

Alongside the gemma-2b positive control (39.06 spikes, PR 1080.0, fraction 0.000844 vs 0.015625),
these are two rows of the same shape on two unrelated architectures. **This is the observation
§8's "Gemma-only phenomenon" threat is adjudicated against, and it is a Register-A row: measured
X = v with its controls, nothing asserted.** Qwen2.5-3B and Mistral-7B-v0.3 are the remaining
cells and are in flight; the director's mining happens after all four land.

**What's open.** Qwen + Mistral censuses in flight; W1-N4 and W1-O on GPU. Unimplemented:
W0-5/9/10/11/13, W1 arms other than N4/D/O, Wave 2, Wave P, stage 2.

---

## 2026-08-12 · Defect D11; W1-N4 first full-model dose lands

**Defect D11 — an MLX-quantised checkpoint aborted a census.**
`mlx-community/Qwen2.5-3B-Instruct-4bit` declares its quantisation under the key `quantization`
(MLX's convention) rather than `quantization_config` (transformers / BnB / GPTQ), so the config
prefilter passed it; its **bit-packed** `q_proj` — (2048, 256), eight 4-bit values per uint32 —
then hit the shape assert and killed the run.
*Two changes.* `quantization_marker` now checks both keys. And a load-time shape mismatch DROPS
that derivative with a recorded reason instead of aborting: aborting discards every derivative
already streamed, while including it would corrupt the Gram. The surviving count is re-checked
against `MIN_FTS_FOR_CENSUS`, so a roster thinned at load becomes a recorded
`census-impossible-after-load` with its count — not a quiet small-n census.

**W1-N4 (ADDENDUM) — first full-model dose. RECORDED, no interpretation (§0.1).**
6 types x 18 layers, bits = 3 (the 4/5/6 doses are still running):

| arm | ppl | Δ vs fp16 base | bits/weight |
|---|---|---|---|
| a uniform INT4 | 136.30 | +116.43 | 3.00 |
| **b INT4 + fp16 outlier cols** (the honest incumbent) | **33.67** | +13.80 | 3.82 |
| c INT4 + fp16 core cols | 30.94 | +11.07 | 3.82 |
| d CEQ projector-routed | 83.29 | +63.42 | 4.01 |
| e CEQ rotated-block | 41.40 | +21.53 | 3.65 |
| f vault reuse (ft bulk + base vault) | 84.20 | +64.33 | 4.01 |

At this dose the addendum's arms d and f sit well ABOVE incumbent b while spending MORE bits
(4.01 vs 3.82), and e is above b at slightly fewer. The addendum's own pre-logged expectation was
that d/e would land *close* to b; at 3 bits they do not. Three doses remain and the arm's frozen
graduation clause reads the ppl comparison jointly with the leak law, so this is one row of the
table, not the arm's verdict.

**The two mechanism claims the addendum DOES license both hold on the real model.**
- `core_action_error` **max 4.96e-14 across 216 cells** — T1's per-matrix exactness, on PG1's
  actual weights under 3-bit bulk quantisation, not on a toy.
- Leak law: realized / predicted vault-reuse error = **1.000000 across all 108 cells**
  (min = max = 1.000000). T6's linear law is exact on real fine-tune deltas, which is the input
  the addendum's tie-branch graduation clause consumes.

So the mechanism is doing exactly what the dry-run said it would; whether that buys perplexity at
matched bits is the open question, and at 3 bits the answer recorded so far is no.

**What's open.** W1-N4 doses 4/5/6; W1-O; Qwen + Mistral censuses. Unimplemented:
W0-5/9/10/11/13, W1 arms other than N4/D/O, Wave 2, Wave P, stage 2.

---

## 2026-08-12 · W0-3 COMPLETE (4/4 bases); W1-O refuter fires; W1-N4 full sweep; D13/D14

**W0-3 — all four bases censused. RECORDED, no interpretation (§0.1).**
Each base's `core32` is the bottom-32 eigenspace of a consensus Gram built over **its own** 12
Hub derivatives, with its own Haar twins at its own ambient dimension. No object crosses between
bases; this is one procedure run four times, not one bank measured four ways.

| base | hidden | core32 spikes/cell | anti32 | haar x3 | bottom-32 written vs uniform |
|---|---|---|---|---|---|
| google/gemma-2b *(positive control)* | 2048 | 39.06 | 5.72 | 0.00 | 18.5x less |
| Qwen/Qwen2.5-3B | 2048 | 45.59 | 5.00 | 0.00 | 16.4x less |
| meta-llama/Llama-3.2-3B | 3072 | 107.88 | 2.19 | 0.00 | 22.8x less |
| mistralai/Mistral-7B-v0.3 | 4096 | 399.91 | 27.94 | 0.00 | 27.9x less |

The arm's named REFUTER — "no consensus-avoided, coordinate-spiky subspace exists outside the
Gemma family" — **did not fire**. All nine Haar controls are flat at exactly 0.00 spikes.

*DISCOVERY row for the director's mining, flagged not concluded:* both the spike count
(39/46 → 108 → 400) and the avoidance factor (16–18x → 22.8x → 27.9x) increase monotonically with
hidden size across these four bases. n = 4 bases, and hidden size is confounded with family,
parameter count and training corpus, so this is a pattern to test, not a result.

*Scope note carried on every W0-3 row:* all four clouds are HF community fine-tunes, so a shared
TRAINING-PRACTICE explanation (AdamW defaults, overlapping instruction data) is not excluded by
this arm. W0-10 (recipe forensics) and W2-B (optimizer-regime probe) are what separate that from
an architecture-independent property; neither has run.

**W1-O — the REFUTER fired.** base ppl 19.870:

| sparsity | doubly-cold | magnitude (incumbent) |
|---|---|---|
| 0.10 | 27.97 | **20.36** |
| 0.20 | 54.52 | **26.44** |
| 0.40 | 914 746 | **90.88** |
| 0.80 | ~2.6e138 | ~6.5e138 |

Magnitude pruning wins at every usable sparsity and the margin widens. Recorded outcome; per
§0.1 an invention that loses to its incumbent, honestly measured, is a complete result.
**The 0.40 and 0.80 cells are numerically degenerate** — a ppl of 9e5 or 1e138 means the model
emits near-noise, so the ranking between two destroyed models carries no information. Only the
0.10 and 0.20 rows are informative, and both favour the incumbent.

**W1-N4 — full sweep (4 doses x 6 arms, 6 types x 18 layers).** Both licensed mechanism claims
hold at full scale: `core_action_error` **max 4.96e-14 over 864 cells**; leak-law
realized/predicted **exactly 1.000000 over 432 cells**. Arm f plateaus at 28.4–30.6 ppl
regardless of bit depth — the leak-law floor made visible, exactly the shape T6 predicts.
Bits/weight are NOT equal at equal `bits`: d and f sit 0.2–0.4 bpw ABOVE b at every dose, so d
trailing b is d losing while spending more. The one cell where an addendum arm wins on both axes
is e at bits=4 (21.72 at 4.64 bpw vs b's 21.92 at 4.76 bpw). T7's KV ratio is real but modest:
mean 1.37 at 4-bit, 1.68 at 8-bit, max 2.17, against the toy's 3.9x.

**Defect D13 + the structural fix.** `SipsaLabs/mistral-7b-v0.3-uc-v3-bpw3` ships
`model.safetensors.index.json` with **no `.safetensors` file at all** (weights in `model.uc.bin`,
a third-party "ultracompress" format) — I had accepted a POINTER as evidence of DATA. That was
the fourth patch to one wound (D8, D11, D12, D13), all of them checking the file LISTING, which
only says what a repo is NAMED. Replaced with a header-only preflight: `validate_candidate` reads
the safetensors headers via `get_safetensors_metadata` (kilobytes, no weights) and verifies every
required decoder matrix exists at the base's exact shape, before anything downloads;
`decoder_shapes` does the same for the base, so the preflight no longer pulls a 14 GB checkpoint
to read six tuples. Verified live before relaunch. On Mistral the preflight passed 12/12.

**Defect D14 — an arm that could not evaluate its own decision rule.** The addendum's clause is
stated as "beats b by more than the bootstrap 95% CI half-width", but W1-N4 recorded only a POINT
ppl per (arm, bits): every verdict would have been VOID-underpowered *by construction*, while the
data for the interval sat in `_ppl_blankimg`'s discarded `per_window`. The question at bits=4
turns on a 0.21 ppl gap — precisely where significance cannot be eyeballed. Fixed by keeping the
per-window NLL blocks and contrasting against the incumbent with HUMBOLDT's already-validated
`_paired_contrast_ci` (same windows, same order, shared resample), then evaluating
`ceq_graduates` per dose from that interval. Re-running.

**What's open.** W1-N4 re-run with CIs; W0-4 (gemma-7b scale census). Unimplemented:
W0-5/9/10/11/13, W1 arms other than N4/D/O, Wave 2, Wave P, stage 2.

---

## 2026-08-12 · W0-4 COMPLETE — and it kills the monotonicity flag raised one entry above

**W0-4 (scale census, gemma-7b).** Roster 12 of 147 candidates, header preflight 12/12.

| bank | spikes/cell | |
|---|---|---|
| core32 | 213.66 | |
| anti32 | 4.44 | |
| haar32_s0/s1/s2 | 0.00 / 0.00 / 0.00 | |

hidden 3072; bottom-32 written fraction **0.000788** vs uniform 0.010417 → **13.2x less**.
W0-4's REFUTER ("the gemma-7b zoo shows no consensus-avoided spiky subspace") did not fire.

**Correction — the hidden-size pattern does NOT hold.** The entry above flagged, as a
DISCOVERY row explicitly labelled "a pattern to test, not a result", that spike count and
avoidance factor both rose monotonically with hidden size across four bases. Adding gemma-7b
breaks it in both coordinates:

| base | hidden | core32 spikes | avoidance |
|---|---|---|---|
| gemma-2b | 2048 | 39.06 | 18.5x |
| Qwen2.5-3B | 2048 | 45.59 | 16.4x |
| **gemma-7b** | **3072** | **213.66** | **13.2x  ← lowest avoidance of all five** |
| Llama-3.2-3B | 3072 | 107.88 | 22.8x |
| Mistral-7B-v0.3 | 4096 | 399.91 | 27.9x |

Two bases at the SAME hidden size (3072) differ by 2x in spike count (213.66 vs 107.88) and sit
at opposite ends of the avoidance range (13.2x vs 22.8x). Whatever sets these magnitudes, it is
not hidden size. The flag is withdrawn; it survived about one hour, which is what a
hypothesis-to-kill labelled as such is supposed to do (CLAUDE.md Epistemics §1).

**What survives across all five bases** is the qualitative row, unchanged: a consensus-avoided
subspace exists, it is coordinate-spiky, and all fifteen Haar controls are flat at exactly 0.00.
The shared-training-practice confound (W0-10, W2-B) remains unexcluded.

**What's open.** W1-N4 re-run with CIs. Unimplemented: W0-5/9/10/11/13, W1 arms other than
N4/D/O, Wave 2, Wave P, stage 2.

---

## 2026-08-12 · W1-N4 re-run with paired CIs — the clause is evaluable, and it needs a scope flag

**Paired bootstrap contrast vs incumbent b** (positive = the arm is WORSE; same windows, same
order, shared resample):

| bits | c core-cols | d CEQ routed | e CEQ rotated | f vault reuse |
|---|---|---|---|---|
| 3 | **−2.73** SIG | +49.62 SIG | +7.72 SIG | +50.52 SIG |
| 4 | **−0.77** SIG | +0.26 SIG | −0.21 *ns* | +8.64 SIG |
| 5 | **−0.17** SIG | +0.04 *ns* | +0.20 SIG | +8.60 SIG |
| 6 | +0.03 SIG | +0.03 *ns* | +0.17 SIG | +8.53 SIG |

**Frozen clause outcome: 3 of 8 (arm, dose) cells graduate — e@4, d@5, d@6 — every one of them
via the `tie_plus_leak_law` branch, none via `beats_b`.** The leak law is exact (ratio 1.000000),
so under the addendum's rule any statistical tie with b converts to a graduation. That is what the
clause says; it was written so the family-vault reuse value could carry a tie.

**SCOPE FLAG the graduation rows must carry — `matched bits` is ambiguous and the two readings
disagree.** The clause compares at equal *quantizer bit-depth*. My `storage_bits` accounting says
the arms do not spend equal *storage* at equal depth, because a rank-k vault must ship the basis
U (n·k values) on top of the coefficient block (m·k):

| bits | b bpw | d bpw | e bpw |
|---|---|---|---|
| 4 | 4.76 | 5.01 | **4.64** |
| 5 | 5.69 | 6.01 | 5.62 |
| 6 | 6.63 | 7.01 | 6.61 |

So **d@5 and d@6 tie with b while spending ~0.32–0.38 more bits/weight** — at matched storage
those are losses, not ties, and their graduation is an artifact of the equal-depth reading.
**e@4 is the one cell that survives both readings**: 4.64 bpw against b's 4.76, i.e. CHEAPER, with
contrast −0.208, CI [−0.421, +0.011], not significant → a genuine tie at a genuine discount. e is
also the arm whose n×n rotation amortises across the 108 matrices that share it, which is why its
bpw sits below b's at every dose.

Recorded, not adjudicated: which reading of "matched bits" governs is the director's call, and
both numbers are on every row.

**Arm f is flat at +8.5 ppl worse than b across bits 4, 5 and 6** (+8.64 / +8.60 / +8.53). Bulk
precision does not move it at all. That is the leak-law floor in the perplexity units the arm
actually cares about: reusing the base vault costs a fixed penalty set by ‖ΔW·U‖, exactly as T6
predicts, and no quantizer setting buys it back.

**What's open.** Unimplemented: W0-5/9/10/11/13, W1 arms other than N4/D/O, Wave 2, Wave P,
stage 2.

---

## 2026-08-13 · W0-12 + W0-6 land; the retention training harness is built and tested

**W0-12 (sonification, curiosity wing).** 99 WAV artifacts across all 5 B1 models, 99 atlas rows
locating them. No statistic is claimed and none is computed — "no statistics are claimed by this
arm" is its own REFUTER line, and §1.2 requires only that it still emit rows, which it does.

**W0-6 (gemma-2b family tree).** 16 derivatives profiled of 158 candidates (cutoff recorded:
`cutoff_rank=16`, `n_examined=80`, `spec_cap=400`, with the ~2 TB reason on every row).
Off-diagonal profile correlation: min −0.229, median 0.659, max 1.000.

**Four duplicate-checkpoint candidates (profile r > 0.999):**

| r | pair |
|---|---|
| **1.000000** | `Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0` ↔ `pmking27/PrathameshLLM-2B` |
| 0.999997 | `NexaAI/Octopus-v2` ↔ `mervegundogdu/fraud-detection-gemma2b-fp16` |
| 0.999970 | `NexaAI/Octopus-v2` ↔ `google/gemma-2b-aps-it` |
| 0.999955 | `google/gemma-2b-aps-it` ↔ `mervegundogdu/fraud-detection-gemma2b-fp16` |

The last three form a mutually near-identical 3-clique. **These are CANDIDATES, and the word is
load-bearing:** the statistic is a correlation between bank-projection PROFILES, so r = 1.000000
says the two deltas are indistinguishable in this 8-bank × cell coordinate system — not that the
weights are bit-identical. Confirming an actual duplicate needs a weight-space check, which this
arm does not do. Recorded for the director and for the §6/S2-C(iii) provenance-atlas product.

**Retention training harness (`infra/pg/darwin_train.py`, 12 tests).** The machinery W1-U, W1-T
and WP-1 share, and the hard half of the critical path to G0.
- `ExactAdam` — fp32 master weights and fp32 moments behind bf16 parameters, **tested to match
  `torch.optim.AdamW` to 1e-6**. Written out rather than delegated with `fused=False`, because
  these are exactly the arms §0.2.7 forbids approximate optimizers on and a flag is a weaker
  guarantee than readable arithmetic. Trainable scope = q_proj + o_proj (~151M params) → ~1.8 GB
  of exact fp32 state, native on a 48 GB L40S with **no CPU-offload throughput tax**, and the
  scope is identical across arms so the contrast between update rules is unaffected.
- `SubspaceProjector` projects the GRADIENT, so the restriction survives momentum; projecting the
  weight after the fact would not.
- `CoreActivationAnchor` (activation drift at module inputs) vs `EwcLiteCore` (weight-coordinate
  drift), same subspace, same λ ladder. A test pins that the two are genuinely different objects,
  because §4/W1-U's REFUTER is precisely "the anchor is no better than EWC-lite ⇒ generic
  regularisation, not core-specific".
- Design point the tests forced rather than assumed: the anchor hooks module INPUTS, since `U_l`
  is an input-space basis (HUMBOLDT's site discipline). A weight change therefore reaches the
  anchor only through what it feeds downstream — on a single module the penalty is identically
  zero, which is correct. The test exercises a two-layer stack, the real case.

**What's open.** The W1-U job module (wiring this harness to refcoco-seg, four arms, λ ladder,
retention readouts) and W1-T; W0-5/9/10/11/13; Wave 2; Wave P; stage 2.

---

## 2026-08-13 · Defect D15 — W0-8 measured the wrong object; corrected, and the answer moves 8x

**D15.** §4/W0-8 asks for the compression frontier "from A4 + house-24 **deltas**" — what
fraction of the FINE-TUNES' updates a rank-r basis captures. My first pass recorded
`base_energy_captured`: the BASE matrix's energy on each basis. Wrong object, and not a small
distinction — the base's action and the fine-tunes' updates live very differently in these bases.
The arm ran clean and produced a plausible-looking table, which is what makes this class of
defect dangerous: nothing failed.

**The fix needed no re-stream, because the consensus Gram already is the quantity:**

    mean_i ‖dW_i U‖²_F / ‖dW_i‖²_F  =  trace(Uᵀ G U) / N ,   G = Σ dW_iᵀ dW_i / ‖dW_i‖²_F

For G's own eigenbasis that trace is a partial sum of eigenvalues, so the highway (top-r) and
core (bottom-r) curves are partial sums of the spectrum W0-8 already banked, and the Haar
reference is analytic (E[trace(UᵀGU)]/N = r/n). Exact, not an approximation — re-downloading
144 GB of checkpoints would recompute the same numbers. Corrected pass ran in 121 s.

**W0-8 delta-compression frontier (mean over 6 types x 18 layers, 108 cells, 2268 rows):**

| rank r | core (bottom-r) | Haar (r/n) | highway (top-r) | highway / Haar | core / Haar |
|---|---|---|---|---|---|
| 4 | 0.0000 | 0.0020 | 0.1088 | **55.7x** | 0.022x |
| 8 | 0.0001 | 0.0039 | 0.1517 | 38.8x | 0.034x |
| 16 | 0.0004 | 0.0078 | 0.2065 | 26.4x | 0.047x |
| 32 | 0.0010 | 0.0156 | 0.2760 | **17.7x** | 0.061x |
| 64 | 0.0024 | 0.0312 | 0.3649 | 11.7x | 0.077x |
| 128 | 0.0059 | 0.0625 | 0.4766 | 7.6x | 0.094x |
| 256 | 0.0142 | 0.1250 | 0.6095 | 4.9x | 0.114x |

W0-8's REFUTER — "the universal basis captures no more delta energy than a matched-rank random
basis" — **did not fire**, and not marginally: a rank-32 universal basis holds 27.6% of the
24 fine-tunes' write energy against a 1.6% random reference.

**How much the wrong object mattered:** the base-energy version put highway/Haar at ~2.3x. The
delta version puts it at 17.7x at the same rank. Same code path, same banks, ~8x different
answer, and only one of them is the frontier the arm exists to measure. Recorded here rather
than quietly superseded; the base-energy rows stay in the atlas under their own statistic name,
which is a different and still-true measurement.

This also hands W1-D its prior: rank-32 universal capture is 27.6%, so W1-D's eval is asking
whether that fraction is the part that matters behaviourally.

**W0-8 also published 216 wide banks** (108 `highway_top256` + 108 `core_bottom256`), which is
what unblocks W1-D's rank ladder without re-streaming the cloud.

**What's open.** W1-D (now unblocked); the W1-U/W1-T job modules; W0-5/9/10/11/13; Wave 2;
Wave P; stage 2.

---

## 2026-08-13 · W1-U EXECUTED — the mission-central arm's REFUTER FIRES. Defects D16, D17.

**Damage positive control: PASS.** naive raised wikitext ppl by **+1.619** against a required
1.049 (5% of base 20.987), at 400 steps / lr 5e-5. The recipe genuinely damages the base, so
every retention number below is measured against real damage rather than against nothing — which
is what the 8-step smoke could not say.

**W1-U results** (400 steps, 4 update rules, λ ladder {0.01, 0.1, 1, 10}, 241 rows):

| arm | dose | retention ppl | Δ vs base | task loss |
|---|---|---|---|---|
| naive | — | 22.606 | +1.619 | 1.983 |
| **anchor** (treatment) | 0.1 (best) | 22.051 | **+1.064** | 2.062 |
| **ewc_lite** (control) | 0.01 (best) | 21.943 | **+0.957** | 2.081 |
| replay (incumbent) | 0.25 | 19.507 | −1.480 | 2.073 |

**§4/W1-U's REFUTER — "anchor's retention ≤ EWC-lite control at matched task score" — FIRES.**
At comparable task loss (2.062 vs 2.081) the core-ACTIVATION anchor retains **less** than the
core-WEIGHT EWC-lite control (+1.064 vs +0.957). Both beat naive; neither beats the other in the
anchor's favour. On this recipe, at this scale, the anchor's benefit is not distinguishable from
generic regularisation in the same subspace — which is precisely what the refuter was written to
detect. Per §0.1 this is a complete result, not a failure.

**Defect D17 — the replay incumbent is scored on the distribution it replays.** replay reaches
**−1.480**, i.e. wikitext ppl BELOW base. It is not retaining; it is training on wikitext while
the retention metric IS wikitext. Disjoint splits (replay draws the train split, the readout
scores the blank-image test harness) make the samples disjoint but the DISTRIBUTION identical, so
400 steps of it improve the metric outright. The anchor-vs-EWC comparison is untouched — neither
sees wikitext — but **replay's number is not comparable to the others and must not be read as a
retention win.** The fix for any rerun is a third corpus: replay from one base-distribution
source and score retention on a different one, so no arm can train on its own readout. Recorded
rather than quietly dropped, because the incumbent's apparent dominance is the kind of number
that would otherwise propagate.

**Consequence for G0.** §5 opens stage 2 only if WP-1 completes AND at least one of
{W1-U anchor, W1-T restriction} GRADUATES. W1-U's refuter has fired, so the anchor does not
graduate. W1-T is not executed (its LoRA/GaLore incumbents are unimplemented — see the W1-U
module note). Unless that changes, **G0 fails and stage 2's flagships do not launch**, which §5
and §0.1 both define as a complete, successful stage-1 outcome rather than a shortfall.

**Defect D16 — recipe labelling matched substrings.** `endpoints_compatible` contains "dpo"
(en-**dpo**-ints_compatible) and sits on nearly every HF repo, so W0-10 labelled **14 of 14**
derivatives DPO, zero SFT, zero RLHF. The roster-sufficiency gate refused to fit a classifier on
a single-class roster and returned `roster-insufficient` — it caught the consequence, but the
labels were wrong regardless. Now matched on WHOLE TOKENS (split on non-alphanumerics); "it" is
deliberately excluded as a keyword because it is the Italian language tag, and the "-it" instruct
suffix is checked against the model id's last path component only. The regression test uses the
exact real tag list that produced the bug. Relaunched with a 24-wide roster.

**What's open.** W1-D and W1-N in flight; W0-10 relaunched. W1-T needs its incumbents;
W0-5/9/11/13; Wave 2; Wave P; stage 2 (pending G0).

---

## 2026-08-13 · W1-N is the first Register-B win; W0-10 VOID; W1-D measures the wrong thing (D19)

**W1-N — treatment beats its honest incumbent at genuinely matched memory.** Arm c (INT4 + fp16
CORE columns) against arm b (INT4 + fp16 OUTLIER columns, the standard trick), paired bootstrap,
same windows:

| bits | contrast (c − b) | 95% CI | |
|---|---|---|---|
| 3 | **−2.7315** | [−3.5605, −1.9776] | SIG |
| 4 | **−0.7739** | [−0.9878, −0.5855] | SIG |
| 5 | **−0.1747** | [−0.2257, −0.1298] | SIG |
| 6 | +0.0288 | [+0.0097, +0.0468] | SIG (reversed) |

Negative = lower ppl = better. Unlike the CEQ arms, **this is a matched-budget comparison**: c and
b are both k-column fp16 lists at identical bits/weight (3.82 / 4.76 / 5.69 / 6.63). Same
quantizer, same storage, same eval — the only difference is WHICH columns are protected.
W1-N's REFUTER ("fp16-core no better than the fp16-outlier-list trick at equal memory") does not
fire at 3/4/5 bits; it reverses at 6, where every arm is within 0.03 of the fp16 base.

**Graduation table populated** (`out/graduation.parquet`, 28 cells, 6 with EFFECT passing). Every
passing cell reads `NOT-GRADUATED-pending-composition`: §5 needs EFFECT ∧ ENVELOPE ∧ COMPOSITION,
COMPOSITION is W2-F's interaction matrix, and W2-F has not run. Carried as
`composition_evaluable: false` on every row rather than passing an arm on two of three criteria.

**W0-10 on Mistral-7B-v0.1 — VOID-underpowered, correctly labelled.** All three classes present
for the first time (5 SFT / 5 DPO / 2 RLHF from 258 candidates); base-native spectral banks
worked at 4096 dim; split 6 fit / 6 held; held-out accuracy 0.333 vs majority 0.667 — but
`n_minority_held = 1`, so the power gate returned VOID rather than letting a below-baseline score
read as a refutation. **The census confound remains unanswered**, and the five-base result keeps
its scope flag. Powering it needs per_class ~10, i.e. ~420 GB at Mistral's checkpoint size.

**Defect D19 — W1-D's readout answers a different question than the arm asks.** §4/W1-D specifies
"**battery delta** vs full delta vs equal-rank SVD-of-own-delta". I implemented the readout as
wikitext ppl. On `ft-refcoco-seg` the full delta drives wikitext ppl from 19.87 to **13066.8** —
that fine-tune is catastrophic for language — so applying LESS of the delta always scores better:

    r=8   universal ppl  78.07  (captured 0.212)   own_svd ppl  309.47  (captured 0.517)
    r=128 universal ppl 3726.3  (captured 0.605)   own_svd ppl 3257.4  (captured 0.875)

The universal basis "wins" at low rank precisely BECAUSE it captures less of the delta. That
inverts the arm's intent: W1-D asks whether a rank-r universal basis PRESERVES the fine-tune's
capability, which requires the fine-tune's TASK score, not a retention metric that improves as
you discard the update. **No W1-D row may be read as a compression-quality comparison.** What the
rows do validly record is (a) retention under truncated deltas, and (b) `captured_energy_fraction`,
which reproduces Eckart-Young exactly — own-SVD captures more than the universal basis at every
matched rank (0.517 vs 0.212 at r=8, 0.875 vs 0.605 at r=128), while the universal basis ships
half the values because the receiver already holds the basis.
*Fix path:* wire `battery_tasks`' refcoco/vqav2 scorers as the primary readout and re-run; the
current rows stay under their own statistic name.

**What's open.** W1-D needs its task readout; W0-10 needs a wider roster; W1-T needs its
incumbents; W2-F blocks every graduation; W0-5/9/11/13; Wave 2; Wave P; stage 2.

---

## 2026-08-13 · Stage-1 interim tally — G0 FAILS, five refuters fire, one un-composable win

**G0 evaluated mechanically: `passed = false`, on both conditions independently.**
`qualifying_graduations: []` (neither W1-U nor W1-T graduated) and `pilot_ci_widths_finite:
false` (WP-1 has 0 rows). §5's consequence, verbatim: *"stage 2 flagships do not launch; stage 1
ships as the full deliverable."* §5 and §0.1 both define this as a complete successful outcome,
so S2-A/B/C are NOT-RUN-BY-RULE, not omitted.

**Register-B results, all against honest incumbents at stated budgets:**

| arm | incumbent | outcome |
|---|---|---|
| W1-U anchor | EWC-lite | **REFUTER FIRES** — anchor +1.064 vs EWC-lite +0.957 at matched task loss |
| W1-T restriction | LoRA-r32 | **REFUTER FIRES** — LoRA −0.062 vs restriction +3.070, at 1/32 the optimizer memory |
| W1-O doubly-cold | magnitude pruning | **REFUTER FIRES** — magnitude wins at every usable sparsity |
| W1-H core perturbation | twin band | **REFUTER FIRES** — core32 js/kl 0.0210, tied with haar32_s2, below bottomsigma32 |
| W1-P highway-aware merge | TIES | **REFUTER FIRES** — worse at every arity, gap WIDENS with arity (+0.74/+2.08/+2.54) |
| W1-N core-column fp16 | fp16-outlier-list | **EFFECT PASSES** −2.73/−0.77/−0.17 ppl at 3/4/5 bits, matched bits/weight; **COMPOSITION FAILS** (W2-F interaction +2.503 [+2.154, +2.884]) |
| W1-N4 CEQ d/e/f | arm b | tie-branch only; d/f spend MORE bits/weight; f flat at +8.5 ppl (the leak-law floor) |
| W0-10 recipe forensics | majority baseline | **VOID-underpowered** (n_minority_held = 1) |

**The shape of it, recorded without interpretation:** the measured structure reproduces across
five model families (W0-3/W0-4: all five bases show a consensus-avoided, coordinate-spiky
subspace, fifteen Haar controls flat at 0.00), and the weights-side frontier is large (W0-8: a
rank-32 highway holds 27.6% of write energy vs a 1.6% random reference, 17.7x). Six attempts to
convert that structure into an advantage over an existing method have produced five refutations
and one win that does not compose. Whether those are the same fact seen twice is the director's
question, not the executor's.

**W1-P's refuter is worth one extra line** because the failure runs opposite to its design. The
highway-aware merge SUMS highway components precisely because collisions should worsen with
arity; the measured gap to TIES widens with arity instead (+0.74 → +2.08 → +2.54). Summing
over-applies more than averaging's n-fold shrinkage costs. Naive averaging also beat TIES at
arities 2 and 3.

**W1-X delivered its engineering number:** the streaming projector costs **+32.79%** wall-clock
(ratio 1.3279 over 5 ALTERNATING paired hooked/unhooked forwards — a block design would have
folded thermal ramp into it), producing 2.33M telemetry floats on a 4-window capture. The
pre-logged expectation said "small overhead"; 33% is recorded as measured, not relabelled.

**Two infrastructure transients, neither a code defect**, recorded so a later reader does not
hunt for a cause: g6e capacity exhaustion across all sizes and AZs on W1-U's first launch (retry
landed); and `pg watch` reporting "instance not found" for a running instance on W1-X, which is
EC2 describe-instances eventual consistency right after RunInstances.

**Coverage: 26 of 53 arms.** The remainder splits three ways and the kinds are not equivalent:
NOT-RUN-BY-RULE (S2-A/B/C, per G0); RUN-BUT-NOT-YET-VALID (W1-D's D19 readout, W0-10's power);
and GENUINELY UNRUN (W0-5/9/11/13, ~11 Wave-1 arms, W2-A–E, WP-1), each of which is a distinct
instrument — small pretrains, LIBERO rollouts, SAE feature transport — against a frozen budget of
~700 L40S-h.

## 2026-08-14 · Nine new arms built and gated; W0-11's readout settled from its artifact

**What was built.** Nine previously-unrun arms now have implementations that pass the full
pre-launch gate (py_compile, pyflakes, 8 unit-test files, HUMBOLDT substrate tests, `--help` on
all 19 job modules, every step manifest parsed):

| module | arms | what it is |
|---|---|---|
| `darwin_w1_icl.py` | W1-A, W1-B, W1-C | the in-context cluster on one activation harness |
| `darwin_w0_ext.py` | W0-9, W0-11, W0-13 | ontogeny, spike retrodiction, the core-relative frame |
| `darwin_w2_envelope.py` | W2-A | the failure envelope (§5's ENVELOPE leg) |
| `darwin_w1_edit.py` | W1-L, W1-M | durable edits and the reset button |
| `darwin_w1_optdata.py` | W1-S, W1-V | the optimizer tail and the data that attacks the core |

New primitives in `darwin_train.py`: `Muon` (Newton-Schulz orthogonalized momentum), `fake_quant`
+ `QATLinear` (straight-through 4-bit forward), `motion_fraction`. New test file
`test_darwin_w1_icl.py` (13 tests) covers the paired-accuracy bootstrap, the intercom probe's
information accounting, the frame picker, and the shape contracts.

**Defects caught before any of it ran — D25–D32.**

### D25 — the accuracy contrast used a perplexity-only estimator
`invariant_core_func._paired_contrast_ci` consumes `(W,2)` `[nll_sum, n_tok]` arrays and
exponentiates a token-weighted mean. Feeding it 0/1 correctness produces a number, and that number
is meaningless; it also returns `lo`/`hi`, not `ci_lo`/`ci_hi`, so the atlas columns would have
been silently empty. W1-A/W1-B now use a local paired-ITEM bootstrap.

### D26 — `subspace_agreement` reports `mean_cos2`, not `mean_cos`
A `KeyError` that would have fired *after* every OLMo checkpoint had been downloaded. The
crystallization threshold is now stated on the cos² (Grassmann-overlap) scale it actually uses.

### D27 — `_bottom_eigvecs` returns `(basis, eigenvalues)`
The tuple was being stored as if it were the basis. Caught by a unit test that asserts the window
bank is orthonormal and `(n, k)`-shaped. The eigenvalues are now banked as their own curve — the
consensus-avoided energy floor over training was being discarded for free.

### D28 — the smoke truncated subjects *after* drawing training queries
A training query could name a subject with no exemplar prefix. Truncation moved inside
`mmlu_pools`. Its sibling: the smoke then asked for 8 unlabeled queries from a 2-subject pool that
has 3 spare, and `mmlu_pools` correctly refused. The assert is right and stays; the smoke budget
was what was wrong. Full runs draw ~900 spare for 256.

### D29 — the W1-L installation gate was set against the algebra, not the dtype
The rank-1 insert is exact in fp64, but the model stores bf16, so reading an edit back costs
~4e-3 relative error however correct the update is. The 1e-3 gate I first wrote would have failed
every placement for a reason with nothing to do with the science. The gate now sits well above the
dtype floor, and the floor is named on the row.

### D30 — the random-decile control re-drew its set per element
`[i for i in range(n) if i not in set(rng.choice(...))]` evaluates the `choice` on **every**
iteration. The kept set would have been of essentially random size — a control that is not the
control it is labelled as. Drawn once now, with a matched-count assert on every arm.

### D31 — W1-V's "all data" arm was a data-size confound
Comparing a 90%-data arm against a 100%-data arm measures data size. The reference arm is now a
matched-size random subset.

### D32 — the §0.2.7 optimizer gate was hardcoded to the wrong arm
`train_arm` passed `arm="W1-S"` on W1-V's path, mislabelling the gate row.

**W0-11's pre-registered readout is settled, and it is a null of the right kind.** The arm searches
six candidate locations for a public per-step loss series for `allenai/OLMo-2-0425-1B` and all six
miss, so the frozen question — do core-band statistics move at LOG-RECORDED spike steps — stays
unanswered and is recorded LOGS-UNAVAILABLE with the miss list. A DISCOVERY-tagged companion reads
spikes off the checkpoint delta energies instead; it says on every row that it is not the
registered readout, because answering a different question under the same arm name is the
post-unblind rule swap the discipline exists to prevent.

**A number the arm did produce for free:** the suite exposes **267 step revisions**, so W0-9's
ontogeny movie has a genuinely dense frame set rather than the handful a pivot would have forced.

**Two power-floor lookups now read their artifact instead of prose.** W2-A fetches TENANT's banked
aggregate and inspects it for a motion-scale interval; TENANT's `n2_reprint` object is
accuracy-scale, so a floor lifted from it would be a floor on the wrong quantity, and the arm
records which floor it used. W1-S does the same against REFEREE's aggregate for the helpful dose.

**Smoke status at the time of writing:** W1-C, W1-A, W1-B and W0-11 smokes green; W2-A, W0-13 and
the W1-L/M/S/V smoke in flight. Full runs of W1-C/W1-A/W1-B launched.

## 2026-08-14 · Twelve arms executed; four instrument defects the RUNS found, D33–D40

The nine arms built earlier today ran, plus W1-R. What follows is what the artifacts say, and
what running them exposed that building them had not.

### Results

| arm | verdict | the number |
|---|---|---|
| W1-R | measured (refuter does NOT fire) | one global rank-32 basis absorbs **0.523** of each layer's `q_proj` core32 (best twin `anti32` 0.363, haar 0.115) — but `o_proj` core32 is **0.120** against haar 0.115 |
| W1-L | measured (refuter does NOT fire) | core-placed edits lose **0.0096** of the edit after 80 FT steps; best twin 0.0162, `topsigma32` worst at 0.0245 |
| W1-S | measured | stock Adam core motion **0.0073** vs haar **0.0156** (0.47x); breathe gain 8 drives it to **0.152** — 21x stock, 10x the haar band — at flat task loss |
| W1-M | measured, and it reports a mechanism | gradient-projected "highway-restricted" training **leaks 0.51–0.58** of the realized update out of the subspace |
| W0-9 | measured | the consensus bottom-32 crystallizes at step **1,543,680 = 80.9% of training**, identically across all four cells |
| W0-11 | LOGS-UNAVAILABLE | 6/6 candidate locations miss; DISCOVERY companion on checkpoint delta-energy |
| W1-A | **VOID-INSTRUMENT** | 16-shot lift **-0.0069 [-0.060, +0.053]** at n=432 |
| W1-B | **VOID-INSTRUMENT** | 16-shot lift **-0.080 [-0.173, +0.012]** at n=162 |
| W1-V | **VOID-NO-DAMAGE** | reference retention loss **-0.97** (the fine-tune IMPROVED ppl) |
| W1-C | VOID-NO-CHANNEL-AT-DEPTH | write lands at L1 (0.807 vs measured null); L0→L17 recovers 0.00 bits at every amplitude in every bank |

**W1-R's shape is worth stating separately.** The aggregate (core 0.322 vs best twin 0.291) hides
the finding. The cross-layer global core structure is entirely `q_proj`: 0.523 vs 0.363 there, and
0.120 vs 0.115 — i.e. nothing — on `o_proj`. ERLANGEN scoped `H_repelled` to `q_proj` by a
completely different instrument. Two arms, two methods, same scoping.

**W1-M is a mechanism report, not a null.** The arm projects the GRADIENT onto the highway and
then asks whether subtracting the coefficients returns the model. The battery returns (24.567 vs
base 24.561) and the task skill leaves (3.45 vs base 3.33) — but the residual says 51–58% of the
realized update was never in the subspace at all. The cause is not a bug in the projector: Adam's
update is an ELEMENTWISE function of the gradient's history, and elementwise operations do not
preserve a right-multiplied subspace constraint. Projecting the gradient does not confine the
update under Adam. That is a direct hazard for any "highway-restricted training" design, W1-T's
included, and it was found because the reset residual was built to double as the audit.

### Defects the runs found — D33–D40

### D33 — the W1-M rank ladder was not log-spaced
`(4, 32, 128)` is ratios 8 then 4. The frozen dose-grid gate refused it, correctly. Now
`(8, 32, 128)`, which is also W1-D's ladder verbatim rather than a second invented grid.

### D34 — the edit scale was confounded with each bank's base gain
W1-L sized its target offset as `scale * ‖W k‖`. `bottomsigma32` IS the base's lowest-gain input
subspace, so that installed a microscopic edit in exactly one bank and a large one in the others,
then normalised the readout by the same tiny number: bf16 rounding alone read as a 9.5e-2 failure
to install there against 4e-3 elsewhere. Every cross-bank durability number would have been scaled
by the subspace's gain — the exact quantity a twin battery exists to hold fixed. The offset is now
`scale * rms(W) * ‖k‖`, and recovery is measured as a fraction of the EDIT.

### D35 — ten rank-1 edits summed do not satisfy their own keys
Each insert is exact for its own key and non-zero on every key not orthogonal to it, and this arm
deliberately places all ten keys inside ONE 32-dim subspace, where random keys overlap ~1/√32.
Measured residual before a single training step: **0.20** on the model, **0.62** in the unit test.
The arm would have reported edit interference as edit durability. §4/W1-L says the edits are
"placed via constrained least-squares" and that is literally the fix: one joint solve
`dW = (V* - W K)K⁺`, residual 1.8e-15. Post-fix installation error is 0.006–0.008, uniform across
all eight banks.

### D36 — W1-C wrote into the wrong tensor
A `forward_pre_hook` on `layer.self_attn.q_proj` sees `input_layernorm(hidden_states)` — the
attention BRANCH's input, consumed by that projection and discarded. It never enters the residual
stream, so nothing could reach layer 17 at any amplitude. The measurement said so unmistakably:
bit accuracy **0.50000 at all five amplitudes in all eight banks**. Flat chance across a 16x
amplitude range is a channel that was never opened, not a lossy one. (`humboldt_act.BankInject`
hooks q_proj deliberately and correctly — W1-H asks what an attention-input perturbation does to
attention. Different question, different site.)

### D37 — the W1-C write audit was a guessed level
The corrected write recovers 0.8068 one block downstream. My audit gate demanded ≥0.9, on the
assumption that the residual carries a message "essentially untouched" over one block — false, a
block adds a whole attention and MLP output. The gate was failing a working instrument. Rather
than move a constant after seeing the number, the gate now compares against a null it MEASURES:
the identical probe at amplitude 0. Both numbers and the original threshold are on the row.

### D38 — W1-A and W1-B had no positive control, and needed one
Both arms are DEFINED against the 16-shot model. The measured ladder does not rise: at n=432 the
16-shot lift is -0.0069 [-0.060, +0.053]. PaliGemma-3b-pt-224 with a blank image does not do MMLU
in-context learning, so there is no target to reach and no gap to close, and every `gap_closed` was
a ratio with a meaningless denominator. Both arms now record VOID-INSTRUMENT.

### D39 — W1-V had no damage control
The arm asks whether removing core-attacking examples improves RETENTION. Base ppl 24.561; every
arm landed at 23.6–23.8, i.e. the fine-tune IMPROVED perplexity. With no forgetting there is
nothing to improve. W1-U's existing gate, reused verbatim: VOID-NO-DAMAGE.

### D40 — assembly would have eaten the smoke rows and the pipeline logs
The smoke filter was a SUFFIX test, so `darwin_w1_icl_smoke2` read as an arm and its
deliberately-truncated rows would have been concatenated into the atlas — the coverage inflation
the filter exists to prevent. And `sync_arms` pulled every object under every prefix, including
multi-hundred-MB pipeline `job.log`s. Both fixed.

**Four of the ten arms above are VOID.** That is the instrument discipline working rather than
failing: in every case a positive control that was named in advance refused to certify a
comparison, and in three of the four the arm would otherwise have reported a REFUTER FIRING on
numbers that could not carry it (two noise ratios, a zero-lift ladder, an undamaged baseline).

**One infrastructure transient, no code defect:** a `pg run` for the W1-C re-run hit
`InsufficientInstanceCapacity` across all four g6e sizes in every AZ; the retry with a widened type
list landed.

## 2026-08-14 · All twelve arms landed; atlas reassembled; D41

**Execution complete for this batch.** W2-A and W0-13 finished last; the fleet is idle at $0.

**W2-A produced a fully ordered failure envelope**, which is what §5's ENVELOPE leg needed:

| regime | final ppl (base 24.561) | task loss |
|---|---|---|
| adam_lr1x | 23.935 | 2.094 |
| adam_lr4x | 24.344 | 2.224 |
| adam_lr16x | 28.460 | 2.211 |
| muon | 93.801 | 2.908 |
| sgd_long (360 steps) | 7,844.9 | 7.580 |
| qat4 | 5,110,448 | 7.637 |

7,825 atlas rows. The power floor is recorded as arm-local: TENANT's banked aggregate carries no
interval on the MOTION scale (its `n2_reprint` object is accuracy-scale), so a floor lifted from it
would have been a floor on the wrong quantity, and the row says which floor was used.

**W0-13's DISCOVERY variant, at full size** (24 fine-tunes, 512 features): core32 feature-coordinate
drift 0.0188 against raw32 0.0190 — indistinguishable — with `bottomsigma32` the most stable frame
at 0.0158. The core frame is not more stable than raw coordinates. Pre-registered readout remains
COVERAGE-IMPOSSIBLE (the SAE repo declares no width readable against the 2048-dim bank frame).

**W1-C's null is now interpretable rather than mysterious.** The host residual norm at layer 0 is
**174.9**, so the frozen amplitude ladder spanned 0.14%–2.3% of the stream. The write lands at L1
(0.807 against a measured amplitude-0 null); nothing survives to L17; max bits over every bank and
amplitude is 0.0086. VOID-NO-CHANNEL-AT-DEPTH, with the reason on the row.

### D41 — the provenance stamp went stale for all twelve arms

`pg run` tars only `infra/`, so the instance has no `.git` and every atlas row takes its commit sha
from `infra/pg/darwin_provenance.json`. `scripts/darwin_launch.sh` exists to stamp that file in the
same invocation as the launch. I launched today's twelve arms with `pg run` directly, so the stamp
was never refreshed: every row they banked names `c51fbd6c` while the code that produced them ran
up to `1e1243af` — twenty-odd commits later, including every confound fix in this entry.

The rows are correct science carrying a sha that does not contain the code that wrote them, which
is precisely what §0.18 is written against. Two changes so it cannot recur: `darwin_check.sh` now
compares the stamp against `git HEAD` and fails loud, and `darwin_launch.sh` stamps BEFORE it
checks so the gate verifies the stamp that launch will actually ship. The atlas was reassembled
through the launcher and carries `e4c3e778`.

### Assembly

| | |
|---|---|
| atlas | **76,564 rows across 39 arms** (was 68,052 / 27) |
| coverage | **39 of 53 arms executed** (was 28) |
| figures | **105**, none skipped |
| graduation | 28 cells, 6 EFFECT-passed, **0 GRADUATED** |
| G0 | **false** — stage-2 flagships do not launch; stage 1 ships as the full deliverable (§5) |
| surprise log | 22 surprises over 58 rows |

**Still genuinely unrun: 14 arms** — W0-5, W1-E/F/G/Q/T/W, W2-B/C/D/E, WP-1, and S2-A/B/C which
are not-run-by-rule per G0. Each is a distinct instrument (VLA census, KV-cache quantization, π0
re-shell readers, γ-fold + rotation, small pretrains, LIBERO rollouts), not a repeat of anything
built here.
