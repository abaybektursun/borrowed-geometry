# DARWIN — execution journal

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
