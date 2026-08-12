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
