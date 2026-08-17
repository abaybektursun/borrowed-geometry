# COPERNICUS execution journal

Append-only. Never backfilled. Every milestone gets an entry, whichever way the result lands.
Spec: `2026-08-17_copernicus_program_spec.md` (v0.7, frozen). Board: `copernicus_board.md`.
Arm ledger: `copernicus_arms.tsv`.

Executor mandate (§0.1): validity, correctness, organization, clarity, quality of code, lack of
bugs. The science belongs to the research director. No result is interpreted here beyond recording
whether a pre-registered gate fired.

---

## 2026-08-17 — substrate

Worktree `../ntm-frozen-gemma-copernicus`, branch `science/copernicus`, created from `main`
(99e0af23, which already carries the merged MERCATOR tree — the A1/A2 instruments on `main` are
byte-identical to `science/mercator`'s, verified by `git diff --quiet`). `.pgvenv` symlinked and
importing. `pg ps` reports an empty fleet ($0 GPU spend) and `fuelos` credentials resolve to
account 769063704696.

## 2026-08-17 — §14.1 code-surface verification

Re-verified against the tree, not from memory or from the spec's own binding table.

CONFIRMED as the spec describes: `invariant_core_func.py` (hardcoded 4-arm battery, `--k-grid
8,32,128`, cached-MMLU preflight, `ACT_LIVE_RATIO=2.0` early return, in-script `verdict` field, no
bank flag); `mercator_mq2.py` (`delivery_ratio = motion_share/grad_share`, `--lr` exists,
`assert len(seeds) >= 3`, q_proj × 18, `fetch_all_banks` + `orth(R diag(g) U)` transport,
`ExactAdam`, TF32 off); `ExactAdam` holds `self.v` in fp32 and applies DECOUPLED weight decay as
`w.add_(w, alpha=-lr*wd)` — which independently confirms §2.2's stated reason for excluding a wd
ladder; `_load_decoder` loads genuine fp32 (so the Gram and σ banks derive cleanly there, and the
bf16 σ path §2.1 flags is the in-model one).

CORRECTED (four instrument findings, all pre-freeze, all recorded in spec §15 v0.7):
1. `_processor_text_ids` is dead code inside its own file; the anchor's ppl path can raise on
   windows CO-A1 will newly score. Corrected path used; both paths measured in the preflight.
2. The anchor projects in bf16; COPERNICUS projects in fp32 and banks the residual.
3. The anchor's random null is not nested; the structured banks are. Nested null implemented.
4. §2.1's frozen article-marker regex also matches section headings, which would have let two
   sections of one article straddle the D/C firewall. Corrected to the single-'=' rule.

None of these reinterprets a rule to change a verdict; each is a measurement made honest before
any data exists.

## 2026-08-17 — ⟦BIND-AT-FREEZE⟧ resolution

Two resolutions change the program and are recorded before any run:

- **CO-M4 needs no GPU.** `results/tenant_x4/out/sgd_s0/lag_bank.npz` and `sgd_s1/` exist, each
  beside its own `lag_bank_rand.npz` — which is exactly what §6.3's gate demands (the SGD arm's
  OWN matched-random reference, never the adamw arm's). The fallback run is cancelled, W-1 returns
  3 L40S-h, and item 63 re-files as DEFERRED-with-unlock per §13.
- **CO-X4 PARKS.** Its stated input does not exist: `darwin_w1_u` banked 241 atlas rows of scalars
  with zero vector refs and no object over 50 MB, and no DARWIN short-run prefix banks ΔW at all.
  §6.4 says pivot to a named fallback or park with unlock; CO-X4 has no named fallback, so it
  parks. Unlock = any run that banks short-FT ΔW or per-layer Grams. CO-A2's fine-tunes are NOT
  substituted for it: they are one recipe, and X4's estimand needs a task cloud.

Anchors bound to S3 URIs (nothing assumed local): A1 `results/invcore_func/out/`; A2
`results/mercator_mq2/out/` + `results/mercator_a3s2/`; V3 `results/mercator_m7/out/`; V5
`results/mercator_e3/`; M5 `results/xgen_fperp_pg1/out/`; F3 `humboldt/humboldt_b1/`. V4's W1-M
code resolves (`darwin_w1_edit.py`); its banked result prefix does not, and is carried as a W-2
precondition rather than a W-0 blocker.

The 24-delta manifest is frozen at `infra/pg/copernicus_delta_manifest.json`, sha256
`ca2aa04b0c47531d…`, extracted from the anchor artifact's own resolved (repo, sha) pairs. It lives
under `infra/` because `pg run` ships only that tree, and every consuming job takes it as an
argument with a content-hash assert — the live Hub roster query is gone.

## 2026-08-17 — anchor quantities, recomputed from the artifact

Recomputed from `s3://…/results/invcore_func/out/invariant_core_func.json`, never quoted from
prose. Clean ppl 22.42582860877315 (120 windows, 61320 tokens). Δppl(core) +41.91 / +51.12 / +49.14
at k = 8 / 32 / 128, so the dose is NON-monotone — reported as a finding, and there is no
monotone-dose gate. Core-128 mean activation-energy share 0.2756, which independently confirms the
"~27.6%" §15 records and is the arithmetic reason equal-k contrasts nearly force the traffic
reading. On the ΔNLL scale core sits 232.8× / 63.8× / 71.4× outside w_rand at k = 8 / 32 / 128,
confirming §15's "~250×" for small k and confirming that the null floor ALONE could not express the
claims — m_sup is dominated by the 0.10 × core scale at every k, exactly as §6.1.3 designed.

## 2026-08-17 — FREEZE

Spec v0.7 frozen; tag `copernicus-freeze-v0.7`. §14.2 dry-run gate: 58 weight-free tests, planted
effect AND matched null on every routine, including all six CO-A1 verdict branches, both
precedence tables, the CO-A2 branch set, the exact 3-vs-3 permutation floor (p = 0.05 attainable
and shown to be the floor), and the D/C splitter's no-shared-block property. Wired into
`scripts/copernicus_check.sh`, which every launch runs.

Staged-execution deviation, stated plainly: the freeze covers the spec and the two primaries plus
their riders. Each later arm carries its own dry-run gate as a precondition of its own launch.
Authoring 40 arms before any compute would idle the whole budget for no epistemic gain. No arm
runs ungated.

## 2026-08-17 — W-0 launched

`copernicus_a1_banks` (r7i.2xlarge, prefix `results/copernicus_a1_banks`) and `copernicus_a2`
(g6e.2xlarge) launched through `scripts/copernicus_launch.sh`, which stamps provenance, runs the
§14.2 dry-run gate, refuses a dirty tree, and claims the S3 prefix before booting. `copernicus_m4`
followed on the CPU quota.

CO-A2 wrote `copernicus_expectations.jsonl` in its first seconds — both its own primary prediction
and CO-B3's depth prediction are logged BEFORE the per-layer field they concern exists. The blind
is holding by construction, not by discipline.

## 2026-08-17 — two runs killed and relaunched, both for defects found while they were in flight

Recorded in full because a caught error is a win of the process, and because the artifacts of both
killed runs remain in S3 under their original prefixes.

**CO-M4, first launch (`results/copernicus_m4`) — killed on performance.** After ~900 CPU-seconds
it had not printed a single cell. Cause, found by reading rather than by waiting: each banked cell
is 500 steps × 65536 components, so the block bootstrap's `V[idx]` materialised a 262 MB array PER
DRAW. D over any concatenation of blocks is exactly ‖Σ S‖ / Σ P for per-block sums S and path
lengths P, so the resample now costs O(n_blocks × d) instead of O(T × d). Measured on the real
shape afterwards: 2.1 minutes for all nine cells, against a projected hour-plus. The seven dry-run
tests pass unchanged — the statistic is identical, only the arithmetic is not wasteful. Relaunched
as `results/copernicus_m4b`.

**CO-A2, first launch (`results/copernicus_a2`) — killed on a calibration defect.** Reading the
threshold block while the job downloaded, two problems in a PRIMARY's admissibility gate:
(1) the dispersion and leverage bands were built from a DUPLICATED list, `[a,b,c] * 2`, which
narrows the quantiles toward min/max for no stated reason; (2) the scorer hardcoded ρ_min = 0.9 —
an invented threshold, which §0.1 forbids outright. Both bands now come from the unrotated
reference arm's own spread, and ρ gets a real band from the PAIRWISE seed-to-seed Spearman of its
column profiles (three seeds give three pairs, exactly the ≥3 draws a band requires). The scorer
reads every bound from the frozen file. Relaunched as `results/copernicus_a2b`.

Neither defect would have announced itself in the artifact: the first would have looked like a slow
job, the second like a passing gate.

## 2026-08-17 — W-F implementation

CO-F1 (item 74) written and gated: γ = 1 + norm.weight, o_proj EXCLUDED from the (b) gate rather
than given a borrowed gain it does not have at its input, and the banked comparison distribution
restricted to the same sites so the contrast compares like with like. It reuses `mercator_predict`'s
`measured_address` / `predict_address` / `score_prediction` verbatim — a re-implementation would
make the comparison against M-8's 72 banked cells meaningless.
