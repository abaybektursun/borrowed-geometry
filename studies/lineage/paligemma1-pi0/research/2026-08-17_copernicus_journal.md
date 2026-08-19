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

## 2026-08-17 — CO-M4 BANKED (item 54)

Ran from banked data, zero GPU, as the freeze sweep predicted. Artifact:
`s3://…/results/copernicus_m4b/out/copernicus_m4.json` (first scoring) and
`results/copernicus_m4c/` (identical numbers, corrected verdict label — see below).

The gate, as frozen: DIFFUSIVE-CORE requires every SGD cell's paired D(core) − D(random) interval
to lie wholly below zero, against that arm's OWN `lag_bank_rand.npz`. Result across all six SGD
cells (2 seeds × 3 layers): **every interval covers zero.** Core diffusivity 0.2334–0.3921 against
a matched-random reference of 0.2416–0.3462; the largest single contrast is +0.046 (sgd_s1 L14)
and the most negative is −0.008 (sgd_s0 L9), none separated.

Verdict: **REFUTER-FIRED.** The §11 prediction was "core net ≪ path under SGD". Net IS far below
path in absolute terms — D ≈ 0.23–0.39 means the net displacement is a third of the distance
travelled — but that is equally true of a matched-random subspace of the same width, so the motion
is diffusive without being *specifically* diffusive in the core. The adamw context rows sit at
D ≈ 0.23–0.24 with contrasts of +0.0001 to +0.008, also unseparated.

**A label correction, recorded with both readings (§9.7).** The first scoring called this
AMBIGUOUS because the code's refuter branch required the core to sit strictly ABOVE its random
band. §6.3's frozen text is "refuted iff D(core) sits inside/above that band" — inside counts. A
core that a matched-random subspace matches is not a diffusive CORE, it is a diffusive subspace.
The implementation was corrected to the frozen letter and re-run; the NUMBERS are byte-identical
and only the label moved, from AMBIGUOUS to REFUTER-FIRED. Both readings are on the record here,
and the first artifact is retained at `results/copernicus_m4b/`. This is an implementation being
brought back to the frozen rule, not a rule being reinterpreted to change an outcome.

The highway context row ships EMPTY, as §6.3 pre-registered it would when the fallback SGD run is
not needed: no banked highway projection exists in the lag banks. Item 63 stays
DEFERRED-with-unlock.

## 2026-08-17 — a self-inflicted race, and the launcher bug under it

Two `copernicus_a2` instances ran against ONE prefix for about two minutes. Sequence: a
background launch appeared to produce no output and no instance, so its CLAIM was cleared by hand
and the arm relaunched — but that first `pg run` was still inside its capacity/AZ retry loop and
booted afterwards, onto `g6e.xlarge` via the fallback list. Both were killed and the arm relaunched
to a fresh prefix (`copernicus_a2c`) rather than reasoning about which bytes came from which
instance; `copernicus_a2b` is abandoned and its artifacts are not read.

The CLAIM marker exists precisely to close this window (M-D98) and it did its job — it was defeated
by hand. The rule that follows: clearing a CLAIM requires confirming the LAUNCHER PROCESS is dead,
not merely that no instance is visible yet, because the visible-instance check is exactly the
time-of-check/time-of-use gap the marker covers.

Underneath it, a real bug in the inherited launcher, now fixed: `set -e` aborts the script at a
failing `pg run`, so the claim-release written below it was unreachable. A capacity refusal
therefore left a corpse CLAIM that refuses every later attempt at that prefix — observed when the
first `copernicus_a2c` launch was refused because the two killed instances were still draining the
32-vCPU G quota (skill gotcha 13).

## 2026-08-17 — CO-F10 unlock condition VERIFIED (item 51 carry-forward)

§3 makes CO-F10 conditional on "FIRST verify the recensus banked eigenvectors (the unlock
condition — never assume)". Verified, not assumed: `results/mercator_recensus6/out/banks/` holds
196 objects of the form `<model>__q_proj__L<k>__<bank>.npy` at 524416 bytes each, i.e. 2048×32
fp64 bases, for the four preflighted bases (Qwen2.5-3B, gemma-2b, Llama-3.2-3B, Mistral-7B-v0.3).
The eigenvector banks exist and the arm is UNLOCKED.

It is not run in this session. What a successor needs is not data but two definitions bound to
their artifact: M-9a's "cross-layer verticality" and its "published-outlier-index" statistic. Both
must be read from the M-9a artifact rather than reconstructed from the queue prose, in the same way
CO-F1 reuses `mercator_predict`'s address machinery verbatim so its numbers stay comparable to the
72 banked M-8 cells. Recorded here so the unlock is not re-litigated.

## 2026-08-17 — CO-A2 scorer: a KeyError that would have killed the primary

Found by writing the scorer's dry-run gate rather than by running it. `copernicus_core.a2_verdict`
reads `above_net` / `above_path` / `inside_net` / `inside_path` at the TOP level of each ladder
entry; the builder wrote them nested under `S_net` / `S_path`. The verdict would have raised
KeyError at the very last step of a primary, AFTER the GPU run that produced its inputs.

Scoring is now a pure function of (artifact, thresholds, anchor rows), and the §14.2 gate plants
both substantive outcomes — MECHANISM-CLEAN and DEGRADATION-DRIVEN — plus VOID (the validity gate
cannot fail), the COVERAGE-IMPOSSIBLE precedence, anchor failure, whole-battery VOID-FOR-CONFOUND,
and the CO-B3 depth gate in both directions. Nine tests.

## 2026-08-17 — CO-A1: two correctness fixes before the decisive run

Also found by reading, while `copernicus_a1_banks` streamed its deltas:

1. `energy_frac` averaged over all 18 layers, but the layer-group context cells are defined on 6 —
   a KeyError hours into the job.
2. The branch evaluation and the instrument gates compared against a matched-random band recomputed
   from the C half's OWN draws. §6.1.2 calibrates that band on D and freezes it to thresholds.json
   BEFORE C is computed; scoring against a C-half band returns the confirmation half's own noise to
   the decision and defeats the blind. Every scored comparison now reads the frozen D band, and the
   C-half draws ship as a context row.

## 2026-08-17 — DIRECTOR ACK received; five items, dispositions

1. **Staged-freeze deviation ACCEPTED as a dated amendment.** Carried into the closeout as a
   DEVIATION, not a defect. Wording fixed now so it cannot drift: the freeze tag
   `copernicus-freeze-v0.7` covers the spec, the two primaries and their riders; every later arm is
   gated at its own launch by `scripts/copernicus_check.sh`, which runs the full §14.2 dry-run suite
   at the shipped sha and refuses a dirty tree.
2. **CO-M4 label correction CONCURRED** as implementation-brought-to-frozen-letter, pending the
   standard closeout re-derivation. Queued: §9.7's reproducibility test re-derives the M4 headline
   by a second process from the committed sha + logged config before the result doc ships.
3. **CO-X4 park and CO-M4's no-GPU resolution accepted.** The 3 L40S-h returned by cancelling the
   M4 fallback stay in W-1 UNALLOCATED — recorded here and in the board so they are not silently
   spent by a later arm's overrun.
4. **Topenergy publication — request accepted, with one precision correction.** The request named
   `copernicus_a1_banks` as the producer. It is not: topenergy is a function of the READOUT D-half
   activation energy, which does not exist until the scoring job has run its ACT pass, so
   `copernicus_a1_banks` explicitly declares it `not_built_here` and it is constructed inside
   `copernicus_a1.py` (§4: "topenergy is CONSTRUCTED per arm"). Building it in the banks producer
   would have meant either leaking the confirmation half or deriving the energy from a different
   corpus — the MMLU-denominator error §2.1 names.
   So the two artifacts publish separately, both prominently, when their jobs land:
   * `results/copernicus_a1_banks/out/a1_banks_manifest.json` — the GRID banks (core, anti,
     topsigma, bottomsigma, complement) with per-bank sha256, k-grid, layers, and the frozen
     24-delta manifest hash.
   * `results/copernicus_a1/out/topenergy_banks.npz` + `topenergy_manifest.json` — the topenergy
     generator's OUTPUT, raw and γ-corrected twin, with per-bank sha256, the D-half corpus
     provenance, the γ convention, and an explicit do-not-regenerate contract.
   Hashes alone are not consumable, so the arrays now ship too (committed 86c5243a). SHACKLETON's
   V1(a) cells consume by hash; a regenerated bank is the same object only if the corpus half, the
   ACT Gram and the γ convention all match exactly.
5. **CLAIM-clearing rule adopted program-wide.** Stated for the closeout pack rules: *a CLAIM may
   be cleared only after confirming the LAUNCHER PROCESS is dead, never merely that no instance is
   visible yet — the visible-instance check is exactly the time-of-check/time-of-use gap the marker
   exists to cover.* Carries its incident (two instances, one prefix, 2026-08-17) and the companion
   launcher fix (`set -e` made the claim-release unreachable on a failed launch).

## 2026-08-17 — CO-F1 BANKED (item 74, the γ retrofit)

Artifact: `s3://…/results/copernicus_f1/out/copernicus_f1.json`. CPU only, 5 min.
γ = 1 + norm.weight; o_proj excluded (it reads the attention output, so no input-side gain exists),
and the banked comparison distribution restricted to the same five sites — 54 activation cells
against 90 γ cells.

**(b), the scored gate — `f1b_gamma2_matches_activation_scorer` FAILS → REFUTER-FIRED.**
γ² as a sink-address predictor scores mean Jaccard **0.0273 [0.0197, 0.0352]** against the
activation-magnitude scorer's **0.4764 [0.4371, 0.5161]** over its own banked cells — roughly
seventeen-fold worse, with no overlap. The companion gate `f1b_gamma2_above_random` PASSES
(0.0197 > the random scorer's 0.0100), so γ² is not literally uninformative; it is simply nowhere
near the incumbent address.

**(a) γ² vs sink leverage, per site (medians):** gate_proj −0.331, up_proj −0.330, q_proj −0.087,
k_proj −0.028, v_proj +0.008. Negative or null at every site — γ² does not track sink leverage, and
at the two MLP sites it leans the other way.

**(d) the pass-through cell, γ² ON the sink address ÷ OFF it:** median below 1 at EVERY site —
gate_proj 0.536, up_proj 0.540, v_proj 0.835, q_proj 0.843, k_proj 0.881. The sink coordinates
carry LESS gain than the coordinates around them.

§11 logged "γ² correlates with topenergy, not with sink coordinates; sink is tiny-γ at most reader
sites (pass-through)", low-mid. The sink half of that prediction is confirmed in direction by both
(a) and (d). The topenergy half is NOT measured here — topenergy is a D-half readout object built
in `copernicus_a1`, which banks a γ-corrected twin beside the raw bank precisely so that clause can
be closed against a real artifact rather than asserted.

**A threat that did not materialise:** §8 warned that γ-correction manufactures spikes at tiny γ.
Bottom-decile-γ flagged cells: **0**. No corrected cell in this arm sits in the regime where the
correction could invent structure.

## 2026-08-17 — §9.7 re-derivation, second process (director item 2)

`scripts/copernicus_rederive.py` re-applies each arm's FROZEN rule to that arm's own stored
quantities, through an implementation written independently of the job that produced them, and
asserts the verdict matches. §6.5.8 is what makes this possible: every gate row stores its
quantities, so the rule can be re-applied without reading the job's own conclusion.

Result on the two banked arms — **zero disagreements**:
- CO-M4 banked REFUTER-FIRED, re-derived REFUTER-FIRED (all six SGD paired upper bounds ≥ 0:
  +0.0250, +0.0093, +0.0072, +0.0681, +0.0336, +0.0150) at commit 597d8393.
- CO-F1 banked REFUTER-FIRED, re-derived REFUTER-FIRED (γ² mean 0.02735 below the activation
  scorer's CI lower bound 0.43709) at commit 9ad0df46.

Scope stated honestly: this catches a misapplied rule, a mislabelled branch, or a verdict that does
not follow from its own stored quantities — exactly the class the CO-M4 label defect belonged to.
It does NOT re-do the arithmetic underneath. For CO-M4 that second check is separately on the
record: two runs at different shas returned byte-identical paired contrasts. A1 and A2 are wired
and report NO-ARTIFACT until they land.

## 2026-08-17 — CO-A2 first invocation complete; the ONE frozen bisection extension fires

Artifact: `s3://…/results/copernicus_a2c/out/copernicus_a2.json` — 27 rows (9 arms × 3 seeds),
3888 per-layer rows for the CO-B3 rider, thresholds frozen at
`e651582246a783a9dc24b3914509b86045ddb436cd56962d949dc5e829f8b14d` after the unrotated reference
and before any ladder delivery was read.

Arm means (ppl · S_net · S_path · core delivery):

| arm | ppl | S_net | S_path | core delivery |
|---|---|---|---|---|
| unrotated | 19.533 | −3.6863 | −3.7793 | 0.1700 |
| hadamard | 20.639 | −0.0413 | −0.1177 | 2.3194 |
| lr:2.5e-6 | 19.515 | −3.7316 | −3.8903 | 0.1792 |
| lr:5e-6 | 19.507 | −3.6226 | −3.7585 | 0.1833 |
| lr:2e-5 | 19.612 | −3.6334 | −3.6900 | 0.1712 |
| lr:4e-5 | 19.855 | −3.6769 | −3.7163 | 0.1689 |
| noise:1e-3 | 19.548 | −3.6468 | −3.7607 | 0.1751 |
| noise:3e-3 | 19.565 | −3.7086 | −3.8311 | 0.1771 |
| noise:1e-2 | 19.475 | −3.6888 | −3.7908 | 0.1782 |

**The bracketing gate (§6.2.2) does NOT pass.** Ladder ppl spans [19.475, 19.855]; hadamard sits at
20.639. No degradation arm reached hadamard's perplexity cost, so the regression contrast is not yet
evaluable on either mechanism.

§2.2 grants exactly ONE bisection extension and assigns it to the LR ladder — "extend past the
nearest endpoint by one log-step, ×2 in lr" — while "a non-bracketing init-noise ladder is
COVERAGE-IMPOSSIBLE without extension". The lr grid was ×2-spaced (2.5e-6, 5e-6, ref 1e-5, 2e-5,
4e-5), its nearest high endpoint is lr:4e-5 at ppl 19.855, so the frozen extension is **lr:8e-5**
and nothing else. It is launched now, BEFORE its outcome is known, because the rule that triggers
it is frozen and the trigger — non-bracketing — is already on the record above. The noise ladder
gets no extension; if the lr ladder still fails to bracket after this one point, the A2 contrast is
COVERAGE-IMPOSSIBLE overall, which §6.2.4 ranks ABOVE both substantive branches.

Recorded now, unblinded to nothing: every ladder arm's release signature sits within ~0.06 of the
unrotated reference (−3.62 to −3.73 against −3.69) while hadamard sits 3.645 above it, and no
ladder arm's core delivery leaves 0.169–0.183 against unrotated's 0.170 and hadamard's 2.319. What
that means for the primary is the director's call and depends on the extension.

## 2026-08-17 — CO-A2 anchor pre-check (independent of the scorer)

Checked by hand against `results/mercator_mq2/out/M-Q_stage2_result.json` before the scorer runs it
formally, because a failed anchor voids the arm and I would rather know now than after the
extension: banked core32 delivery_ratio is [0.1521, 0.2090] unrotated and [2.1478, 2.4037]
hadamard; COPERNICUS recomputed [0.1544, 0.1755, 0.1801] and [2.1444, 2.2495, 2.5645]. Both sit
inside the banked seed band widened by its own width, so §6.2.1 reproduces.

Perplexity is NOT compared across the two: mq2 read 8 windows through the anchor's legacy
tokenisation and this arm reads 32 through the corrected one (§15 v0.7 finding i), so its ppl
(~19.53 unrotated) is a different measurement from mq2's (~22.98). That is why §6.2.1's anchor
comparison is defined on delivery_ratio and not on ppl, and why this job re-derives its own ppl
axis rather than importing one.

## 2026-08-17 — B-tier cost finding: the L17 ROW banks are already banked

Not an arm result; a finding about what a successor has to pay for. `s3://…/mercator/banks/` holds
row-side banks for all seven types at every layer, including the two item 22 is about:
`gate_proj__L17__row__{core32,anti32,topsigma32,bottomsigma32,complement32,haar32_s0,s1,s2}.npy`
at 4194432 bytes each (16384×32 fp64) and the matching `up_proj__L17__row__*`.

Consequences, stated so the next executor does not re-derive them:
- The FULL-24 gate/up L17 agreement statistic — item 22's "second discriminator", the one the
  director note records as 14/32 shared top coordinates and cos² 0.196 ≈ 100× Haar — is computable
  from banked data alone, with its Haar reference banked beside it. It needs no re-stream, and it
  should be RECOMPUTED from these artifacts rather than quoted.
- CO-B5 (item 77) likewise: the "shared L17 concentrated-write top subspace" is the TOP row
  subspace, `*__L17__row__anti32.npy`, per item 75's reframe that the object at L17 is
  concentrated-write structure and not avoidance. Its only missing input is the PRAGNANZ rank-32
  endpoint object.
- What still REQUIRES the 24-delta re-stream is precisely CO-B1's contamination battery — the
  jackknife LOO, the disjoint half-split and the subsample-stability curve — because all three need
  PER-REPO Gram terms, and only the summed consensus is banked. That is the same shape as the CO-B3
  finding: the sum survives, the addends were discarded before banking.

So the B-tier splits cleanly into a banked-data half that is nearly free and a re-stream half that
is not, and only the re-stream half was ever the expensive part.

## 2026-08-17 — CO-A1 STAGE 1 COMPLETE: the grid banks are published (director item 4, part 1)

`copernicus_a1_banks` exit=0 after 1.4 h on r7i.2xlarge, streaming all 24 deltas.

**ARTIFACT — consume this, do not rebuild it:**
`s3://pg-lineage-769063704696/results/copernicus_a1_banks/out/`
· `a1_banks.npz` (296 MB, keys `<bank>/<k>/<layer>`) · `a1_banks_manifest.json` (per-bank sha256)

| field | value |
|---|---|
| object | `copernicus_a1_banks_v1` |
| base | `google/paligemma-3b-pt-224` @ `35e4f46485b4` |
| delta cloud | 24 fine-tunes, frozen manifest sha256 `ca2aa04b0c47531d…` |
| k-grid | 2, 4, 8, 16, 32, 64, 128 · layers 0–17 |
| bank rows | **522** = (core, anti, topsigma, bottomsigma) × 7 k × 18 L, plus complement × 18 at k=32 |
| hash integrity | all 522 sha256 distinct |

Representative hashes (the manifest carries all 522):

| bank | layer | dim | sha256 |
|---|---|---|---|
| core-128 | L0 | 128 | `8142254be1c3f71a1e934c8f…` |
| anti-128 | L0 | 128 | `556aa2787782eb2a5d108684…` |
| bottomsigma-128 | L0 | 128 | `3f02cfa05206ae30afbd6ea1…` |
| topsigma-128 | L0 | 128 | `6895d2d4cb2163622a5ae4d5…` |
| core-128 | L17 | 128 | `6e76bf979641ed641a7e856c…` |

Generating objects, so a consumer can tell what it is holding: core/anti are the bottom-k/top-k
eigenvectors of the q_proj consensus Gram Σᵢ ΔWᵢᵀΔWᵢ/‖ΔWᵢ‖²_F over the frozen 24; topsigma and
bottomsigma are right-singular vectors of the **fp32** base q_proj (never the bf16 live model, whose
σ path §2.1 flags); complement is a random k-subspace inside core's orthogonal complement, k=32 only.
**topenergy is deliberately NOT here** — the manifest says so in its own `not_built_here` field —
because it is a D-half readout object and belongs to `copernicus_a1`.

**Provenance discloses `dirty: true`**, and that is the system working rather than failing: at launch
the tree carried an uncommitted TEST file (`tests/test_copernicus_core.py`, committed shortly after).
The launcher refuses a dirty `infra/` or `scripts/` and did not, so the shipped science tree was
clean at `b69c64b6`; the dirty flag names a test, not the code that built these banks. Recorded here
rather than quietly re-run, because a stamp that hides a dirty tree is worth less than one that
admits it.

## 2026-08-17 — CO-A1 LAUNCHED (the decisive arm)

`i-09d89d08`, g6e.2xlarge, prefix `results/copernicus_a1`, budget 480 min, tree CLEAN at
`b65dd029`. Consuming the banks above by prefix with a per-bank hash assertion on load.
`--n-ppl-seq 400` so that both halves clear §2.1's ≥120-window floor after the article-block split.

## 2026-08-17 — CO-A2 BANKED (item 86): MECHANISM-CLEAN, scoped to the lr ladder

Artifact: `s3://…/results/copernicus_a2_score3/out/copernicus_a2_score.json`, scoring
`copernicus_a2c` merged with the one frozen bisection extension `copernicus_a2ext`
(added `lr:8e-5`; its own unrotated/hadamard replicates recorded and NOT pooled).

**Gates:** `a2_anchor_recompute` PASS · `a2_vhat_gate_fails_on_hadamard` PASS (the positive control
does fail on the rotated arm, so the gate discriminates) · `a2_primary` PASS ·
`b3_depth_nonuniform` FAIL.

**The release, as measured.** Unrotated S_net −3.6863, hadamard −0.0413 → gap **3.6449**
(S_path −3.7793 → −0.1177, gap 3.6617). Core delivery 0.170 → 2.319.

**The lr ladder, 18 points over 6 admissible arms, brackets hadamard's ppl 20.639.** Its
prediction interval at that ppl is **[−4.0716, −3.3438]** on S_net, half-width 0.3639; hadamard sits
at −0.0413, **above** it. On S_path the interval is [−4.0721, −3.2890] and hadamard −0.1177 is
above it too, so net and path AGREE and the SPLIT branch does not fire. The §2.2 precision floor
passes with a factor of ten to spare (0.3639 ≤ 3.6449). The fitted slope is **−0.0433**: across the
whole lr ladder, MORE degradation goes with a slightly LOWER release signature — the opposite sign
from what a degradation account of the release requires.

**Seed layer:** exact 3-vs-3 permutation against the nearest-ppl admissible arm (`lr:8e-5`),
observed difference 3.620, **complete separation, p = 0.05** — the attainable floor at this n, which
is what §2.2 pre-registered as the test.

**SCOPE, stated plainly and not softened.** ONE ladder survives. The init-noise ladder is
admissible but never bracketed hadamard's perplexity cost (its arms sit at 19.475–19.565 against
20.639), and §2.2 forbids extending it — the single bisection belongs to lr. So the verdict is
"degradation delivered by LEARNING RATE does not explain the release", not "no degradation of any
kind explains it". The noise mechanism is COVERAGE-IMPOSSIBLE and stays named.

## 2026-08-17 — CO-B3 BANKED (item 24): the depth prediction does NOT survive

Rider on CO-A2's per-layer banking, at zero extra GPU, from 1296+3888 per-layer rows.
Per-seed count of interior layers whose release exceeds L17's: **[8, 8, 8] of 16**, against a
frozen requirement of ≥12 in ALL seeds. `b3_depth_nonuniform` does not fire.

§11 logged "release strong interior, weak L17" at mid confidence, and the prediction was written
into `copernicus_expectations.jsonl` BEFORE the per-layer field existed anywhere — the mq2 atlas
carries `layer=null` on all 397 rows, which is why this rider was chartered at all. The release is
not concentrated in the interior in the pre-registered sense: exactly half the interior layers beat
the boundary layer, in every seed.

## 2026-08-17 — CO-A1 in flight: an anticipated branch, recorded BEFORE the C half exists

Preflight passed exactly: clean ppl 22.4258 against the anchor's 22.4258 (|d| = 0.0000) and
core-k128 damage +49.454 against +49.138 (|d| = 0.315, tolerance 9.822). Corpus 400 windows →
D = 181, C = 219 over **62 article blocks**, which is itself a check on the §15 v0.7 splitter fix:
62 is an article count, not the several-hundred a section-heading match would have produced.
Projector residue fp32 7.9e-07 versus bf16 1.26e-02 — four orders of magnitude, which is the
measured justification for the fp32 change rather than an assertion of it.

**The observation, logged now because the C half is not computed yet.** In the D battery,
`anti/8` reads ΔNLL +4.8391 at ppl 2899.7 against a clean 22.9. The saturation flag is
cap_sat = 10× clean ≈ 229, so **anti is saturation-flagged at k = 8** and, being monotone in k,
presumably above it at every larger width too. core/8 by contrast reads +1.0591 (ppl 66.2),
reproducing the anchor's k=8 core value.

The pre-registered consequence, stated before the numbers that will trigger it: §6.1.4 makes
cap_sat a REPORTING flag and sets "decisive k ≡ 128; if any ADJUDICATED bank is flagged at 128, the
decisive k falls to the largest unflagged k and BOTH readings are journaled". anti IS an adjudicated
bank (the round-1 fix made the adjudicated set {core, anti, topenergy}), so this fallback is the
live branch, and if anti is flagged at every k on the C half then `unflagged` is empty and §6.1.4's
own rule yields VOID-INSTRUMENT. That is a pre-registered outcome, not a surprise to be argued
around, and the stage-2 cells are pinned at k=128 by construction — the `a1_stage2_decisive_k_mismatch`
gate added earlier exists precisely to make that visible if the decisive k falls.

Worth naming for the successor either way: the spec anticipated the instrument CONTROL (topsigma)
saturating — "that is their job" — but the adjudicated rival `anti` saturating is a different
matter, because it is the fallback trigger rather than an expected flag.

## 2026-08-17 — CO-A1 D-half saturation, complete picture (still pre-C)

The D battery finished the adjudicated grid. Recorded now, before the C half is scored, because it
determines which §6.1.4 branch the arm takes and I would rather that be on the record in advance
than look chosen afterwards. Clean ppl on D ≈ 22.9, so cap_sat = 10× clean ≈ 229.

| k | core ΔNLL (ppl) | anti ΔNLL (ppl) | topenergy ΔNLL (ppl) |
|---|---|---|---|
| 2 | +0.8736 (55.0) | +4.1541 (1461.7) **SAT** | +1.6896 (124.3) |
| 4 | +0.9704 (60.6) | +4.3425 (1764.7) **SAT** | +3.9064 (1141.0) **SAT** |
| 8 | +1.0591 (66.2) | +4.8391 (2899.7) **SAT** | +5.8559 (8015.2) **SAT** |
| 16 | +1.1022 (69.1) | +5.2376 (4319.2) **SAT** | +8.7028 (138139.8) **SAT** |
| 32 | +1.1969 (76.0) | +6.0801 (10030.3) **SAT** | +13.8924 (2.478e7) **SAT** |
| 64 | +1.2374 (79.1) | +6.1220 (10459.5) **SAT** | +21.8343 (6.970e10) **SAT** |

Matched-random draws sit at ΔNLL ≈ −0.003 to +0.007 across k — the null is flat, as designed.

Two things follow, and they are different in kind.

**The measurement.** core is the ONLY adjudicated bank that never saturates; at every width both
rivals damage the model far more than core does. core/8 reproduces the anchor's k=8 value (+1.0591
against +1.054 recomputed earlier), so this is the same instrument reading the same object.

**The rule.** §6.1.4 defines the decisive k as the largest k at which EVERY adjudicated bank is
below the flag, and `anti` is flagged at every width on this half — including k=2. If C behaves the
same way, no such k exists, `unflagged` is empty, and the implementation yields VOID-INSTRUMENT. I
am not going to change that rule now that I can see which way it points; it was frozen, it is what
the code computes, and §9.7 exists for exactly this moment.

**Named for the successor, as an instrument-design defect rather than a result.** The round-1 review
moved topsigma OUT of the adjudicated set precisely so a saturating control could not decide the
arm — and then the adjudicated set it left behind, {core, anti, topenergy}, contains two banks that
saturate a 10×-clean perplexity cap by construction: `anti` is the most-moved consensus directions
and `topenergy` is the activation-energy maximiser, i.e. the massive-activation coordinates. A cap
defined on the PERPLEXITY scale cannot survive contact with banks whose removal costs four to ten
orders of magnitude, even though §2.1 states in the same breath that "saturation is GRACEFUL on the
ΔNLL scale" and "cap_sat is a reporting flag, not an exclusion" — which is true, and which the
ΔNLL column above demonstrates: every entry is finite, ordered and comparable.

So the frozen rule can void an arm whose underlying measurement is intact and whose ordering is
unambiguous. `scripts/copernicus_a1_reading.py` exists to make sure the ordering ships anyway, from
the banked per-window rows, whichever branch the verdict takes.

## 2026-08-17 — a SECOND possible VOID path in CO-A1, also recorded pre-C

The D half's twin cells: `twin_core` +0.1006 against dense references +0.0976, +0.0796, +0.0943 —
comfortably inside. `twin_topenergy` **+0.2025** against one-hot references +0.1144, +0.0937,
+0.0686 — roughly twice the largest reference so far, with two draws still to land.

§6.1.6 requires each permutation twin to sit inside its OWN same-construction reference band, so if
the remaining draws stay in that range the twin gate fails, `instrument_ok` is False, and the arm
VOIDs on the instrument-gate path BEFORE the saturation question is even reached. Recorded now, in
advance, for the same reason as the saturation branch.

The construction is genuinely exchangeable, which is what makes the failure interesting rather than
a bug: `coordinate_permutation_twin` reindexes the rows of a one-hot bank, so its support is a
uniformly random 128-subset of the 2048 coordinates — exactly what `twinref_onehot` draws directly.
Verified by reading the routine, not assumed.

What that leaves is a statistical property of the gate itself, worth naming: the damage from
removing 128 RANDOM coordinates is heavy-tailed on this model, because a draw that happens to catch
one of the massive-activation coordinates jumps. Comparing ONE twin against a band built from FIVE
draws of a heavy-tailed quantity has a substantial false-failure rate, and §6.1.6 spends the whole
arm on it. The house has a name for the mirror of this — a gate that cannot fail is a defect; a
gate that fails on a draw is the same defect wearing the other sign.

Not changed, and not going to be: the rule is frozen and the data is now in view. Named here so the
successor can re-specify it (more reference draws, or a quantile of the twin's own distribution)
before spending another arm on it.

## 2026-08-17 — TOPENERGY BANKS PUBLISHED (director item 4, part 2) — SHACKLETON consumes this

**ARTIFACT — consume by hash, do NOT rebuild:**
`s3://pg-lineage-769063704696/results/copernicus_a1/out/`
· `topenergy_banks.npz` (252 arrays: 7 k × 18 layers, raw + γ-corrected twin)
· `topenergy_manifest.json` (per-bank sha256 + full provenance)

| field | value |
|---|---|
| object | `copernicus_topenergy_banks_v1` |
| site | q_proj input (post-input_layernorm residual) |
| construction | one-hot top-k coordinates by activation energy — the `mercator_e2` construction |
| corpus | READOUT wikitext-2 test, **D HALF ONLY** (120 ACT windows of the 181 D windows, 62 article blocks) |
| γ convention | γ = 1 + norm.weight (Gemma family); the RAW bank is what the verdicts read |
| k-grid | 2, 4, 8, 16, 32, 64, 128 · layers 0–17 |
| hashes | 126 raw + 126 γ-twin, all distinct |

| bank | layer | raw sha256 | γ-corrected twin sha256 |
|---|---|---|---|
| topenergy-2 | L0 | `214aa78116762c87d738c6fd…` | `2477bf34a421be0268e66214…` |
| topenergy-8 | L0 | `3db54a96177fbe21fdb2c462…` | `eb5508322564b5ca5fa7b74b…` |
| topenergy-128 | L0 | `125f5da9488d738e281f3aa5…` | `26fb4c00d17b0689bcc58f4a…` |

The consumption contract is in the manifest itself: a regenerated bank is the SAME OBJECT only if
the corpus half, the ACT Gram and the γ convention all match exactly. Rebuilding it from the full
corpus would leak the confirmation half; rebuilding it from MMLU prompts (the instrument's stock ACT
pass) would divide a wikitext numerator by an MMLU denominator, which §2.1 names as the error to
avoid. Both γ variants ship so that a consumer's interpretation does not have to wait on CO-F1's
outcome — and CO-F1 has since landed REFUTER-FIRED, with γ² not tracking the sink address at all.

## 2026-08-17 — CO-A1 BANKED (items 27 + 87): VOID-INSTRUMENT

Artifact `s3://…/results/copernicus_a1/out/copernicus_a1.json`, exit=0, ~2.6 h on g6e.2xlarge.
D = 181 windows, C = 219, over 62 article blocks. Full recovered reading in
`copernicus_a1_reading.json`; figures in `figures/copernicus_a1_dose_{D,C}.{png,pdf}`.

**Gates.** anchor_reproduction PASS (clean ppl 22.42582860877315 against the anchor's
22.42582860877315, Δ = 0.0000; core-k128 damage Δ = 0.3154 against a tolerance of 9.8222) ·
equal_k_adjudicating PASS (mean cos²(core, topenergy) = 0.2300, just under the frozen c* = 0.25) ·
topsigma_dynamic_range PASS (5.2927 against a required excess of 0.3670) · bottomsigma_floor PASS
(0.0495 ≤ 0.1026) · sane_ppl PASS (21.118 < 44.852) · **permutation_twins_inside_reference FAIL**.

**Why it voided, twice over.** `twin_core` 0.10092 sits inside its dense reference band (hi
0.11682), but `twin_topenergy` **0.19843** sits above its one-hot reference band (hi **0.14436**),
so §6.1.6's twin gate fails and `instrument_ok` is False. Independently, `decisive_k` is None:
`anti` is saturation-flagged at every width including k=2, so no k leaves all three adjudicated
banks unflagged. Either condition alone voids the arm; both held. Both were recorded in this
journal BEFORE the C half was computed.

**The measurement, which is intact and which §6.1.4/§6.1.5/§5 require be shipped anyway.**
Recomputed from the banked per-window rows on the C half (clean ppl 21.1182):

| k | core | anti | topenergy |
|---|---|---|---|
| 2 | +0.8764 | +4.3165 SAT | +1.6991 |
| 8 | +1.0807 | +4.9457 SAT | +5.7561 SAT |
| 32 | +1.2275 | +6.2171 SAT | +13.1984 SAT |
| 128 | +1.2178 | +4.7963 SAT | +20.5357 SAT |

Matched-random draws sit at −0.001 to +0.10 across k. core is the ONLY adjudicated bank that never
saturates, and at every width both rivals damage the model more than core does.

The two adjudicating cells, which are the ones §2.1 built to decide this:
* **equal-ENERGY.** k_b resolved to **2** — the top TWO activation-energy coordinates already carry
  as much D-half energy as core-128, which is the massive-activation structure stating itself.
  core − kb_topenergy = **−0.4813 [−0.5101, −0.4540]**: at equal removed energy core damages LESS,
  with the interval strictly negative.
* **set difference (dim 128).** core⊖topenergy = **+0.0361**, below its own matched-dimension random
  draw (+0.0669); topenergy⊖core = **+12.8830**; contrast −12.8469 [−13.2399, −12.4366].

**§6.1.7's scored small-k gate FIRES.** core⊖topenergy at k=8 (realised dim 8): ΔNLL +0.3195,
contrast against matched-dimension random +0.3180, one-sided lower bound +0.3104 against
m_sup 0.1059. Recomputed with the frozen rule from banked rows, because the in-job gate sits inside
the branch a VOID skips.

Context rows: SCOPE (full residual stream) core 12.8508 vs topenergy 42.9030 — both far above their
q/k-only counterparts, as expected when the projection reaches v/o/MLP too. Layer groups at the
decisive width: 6 highest-ACT-ratio layers 0.5274 against 6 lowest 0.2916.

**§11 both ways.** The director logged "at the decisive k the equal-ENERGY contrast lands
topenergy ≥ core (TRAFFIC direction); at k≤8 core⊖topenergy exits the random band", low-mid. Both
halves are borne out by the measurement. The VERDICT OF RECORD is nevertheless VOID-INSTRUMENT,
because §6.1.6 and §6.1.4 are frozen gates and they did not pass. Those are different statements and
this journal keeps them apart: the payload register does not open or close on a voided arm, and
item 27 is not decided by this run.

Re-derived independently (§9.7) from the stored gate quantities rather than the verdict field:
VOID-INSTRUMENT, agrees, zero disagreements across all four banked arms.

---

# SESSION 2 (v0.8 amendment)

## 2026-08-17 — v0.8 received and committed; CO-A1r feasibility computed BEFORE implementing

Amendment `2026-08-17_copernicus_amendment_v08.md` committed unchanged; frozen v0.7 text untouched.
No banked verdict moves.

**A consequence of §A1.1's frozen numbers, computed from the ALREADY-PUBLISHED v0.7 C half and
recorded before CO-A1r is written or run.** MEASUREMENT-VALID requires (i) paired-bootstrap ΔNLL CI
half-width ≤ 0.10 nats and (ii) ΔNLL < ln(1000) ≈ 6.908. Applying it to the v0.7 C-half table:

| k | core | anti | topenergy | all valid? |
|---|---|---|---|---|
| 2 | 0.876 / hw 0.0143 | 4.317 / 0.0663 | 1.699 / 0.0272 | **yes** |
| 4 | 0.990 / 0.0153 | 4.528 / 0.0688 | 3.881 / 0.0925 | **yes** |
| 8 | 1.081 / 0.0178 | 4.946 / 0.0852 | 5.756 / **hw 0.1416** | no |
| 16 | 1.120 / 0.0190 | 5.395 / 0.0919 | **8.385** / 0.2242 | no |
| 32 | 1.227 / 0.0212 | 6.217 / 0.0967 | **13.198** / 0.4286 | no |
| 64 | 1.264 / 0.0218 | 6.121 / 0.0987 | **20.919** / 1.0916 | no |
| 128 | 1.218 / 0.0212 | 4.796 / **hw 0.1112** | **20.536** / 1.0420 | no |

So **k = 128 is NOT MEASUREMENT-VALID**: topenergy breaches BOTH clauses there and anti breaches the
precision clause. §A1.1's "decisive k ≡ 128 unconditionally, provided core, anti, topenergy are all
MEASUREMENT-VALID there" therefore does not bind, and the arm falls back per v0.7's rule. On the
v0.7 C half the largest all-valid width is **k = 4**.

C2 will be the 165 unused windows (corpus holds 565; v0.7 scanned 400 as D=181 ∪ C=219), which is
above the amendment's 120 floor so no corpus extension is triggered. Fewer windows means wider
intervals — scaling by √(219/165) ≈ 1.15, k=4's topenergy half-width goes 0.0925 → ≈0.107, over the
0.10 bound — so the decisive k on C2 is most likely **2**, possibly 4.

Stated plainly so it is not a surprise later: the repaired instrument will SCORE rather than void,
which is what the amendment was for, but its headline will sit at k=2–4 rather than at 128, and the
v0.7 rationale for pinning 128 ("anchor continuity") does not survive the new validity rule. The
ΔNLL < ln(1000) clause is breached by `topenergy` at every k ≥ 16 BY CONSTRUCTION, for the same
reason the old ppl cap was: removing the top activation-energy coordinates destroys the model. The
precision clause is what removes k=8 and, on C2, probably k=4.

This is not a request to change the rule — it is frozen and I am implementing it verbatim. It is
recorded here, before the run, because the director should be able to see that the decisive width
moved for a stated reason rather than discover it in the verdict.

## 2026-08-17 — CO-A1r launched; CO-A2n calibration sweep derived

**CO-A1r** launched (`i-0dc364f8`, g6e.xlarge, prefix `results/copernicus_a1r`, budget 240 min,
clean tree at `b5d2d999`). It consumes the published topenergy banks BY HASH under their
do-not-regenerate contract, inherits the v0.7 `thresholds.json` by hash, reconstructs the stage-2
banks and asserts them against the frozen v0.7 hashes, and scores on C2 — asserted disjoint from
v0.7's D ∪ C. Three expectations logged before any C2 window is scored.

**CO-A2n calibration sweep, derived from the v0.7 noise points as §A2 requires.** Those points are
FLAT: σ = 1e-3 → ppl 19.548, 3e-3 → 19.565, 1e-2 → 19.475, a span of 0.09 across a tenfold
magnitude range, against a hadamard target of 20.639 and an unrotated reference of 19.533. There is
no trend inside that range to extrapolate along — the honest reading is that isotropic init noise
at ≤1e-2 does not perturb this recipe measurably at all, so the informative region lies strictly
above it. The 4-point log sweep is therefore **σ ∈ {3e-2, 1e-1, 3e-1, 1.0}**, one seed, thresholds
suppressed (a single seed cannot form a band, and a calibration artifact must not be mistakable for
a scored one — enforced in code, not by habit).

Pre-named per §A2: if these four cannot bracket 20.639, CO-A2n is COVERAGE-IMPOSSIBLE with the dose
curve shipped, and no extension is taken. σ = 1.0 perturbs each trainable matrix by noise of the
same Frobenius scale as the matrix itself, so if THAT does not reach the target, "isotropic init
noise cannot reach hadamard's ppl cost in this recipe" is the finding rather than a shortfall.

## 2026-08-17 — DOC75 CLOSED (item 75 catch 1, the program-wide relabel)

§13 requires the avoidance-ratio relabel to close before any COPERNICUS report ships. Audited by
grep across every COPERNICUS module, script, journal and result doc: the string "avoidance-ratio"
occurs exactly twice, both times inside CO-B1 stating that the label is NOT used in that arm. No
COPERNICUS output carries an avoidance-ratio row, so there is nothing to recaption — the rule was
satisfied by construction rather than by a later edit.

The companion clause holds too: "bottom-share claims require a matched-spectrum null or they do not
ship." CO-B1's bottom-32 agreement is scored against a Haar band over 12 draws, not against a bare
share. Item 75's reframe (the object at L17 is CONCENTRATED-WRITE structure, not "avoidance") is
carried in CO-B1's own docstring and in its banked artifact.

DOC75: closed, charter row, no compute.

## 2026-08-17 — CO-B1 launched; A1r validating

CO-B1 launched (`i-0e218c45`, r7i.2xlarge, budget 420 min) — one re-stream of the frozen 24 deltas
for gate_proj + up_proj at L17, three instruments, planted positive control.

CO-A1r's first checks passed, and two of them are worth recording because they are the ones that
could have silently gone wrong:
- **C2 = 165 windows, ASSERTED disjoint** from v0.7's D(181) ∪ C(219). A fresh confirmation slice
  that quietly overlapped the seen half would have been undetectable in the artifact.
- **The stage-2 banks reconstructed from core + the consumed topenergy banks HASH-MATCHED the
  frozen v0.7 set** (k_b = 2, sd_dim = 128, small_dim = 8). That is a strong independent check: it
  confirms the topenergy arrays consumed under the do-not-regenerate contract really are the
  published objects, and that the set-difference construction is deterministic across runs.

## 2026-08-17 — CO-A2n CALIBRATION complete; scored ladder selected BEFORE it runs

Artifact `results/copernicus_a2n_cal` (exit=0, calibration flag set, thresholds deliberately NOT
written). One seed, four magnitudes above the flat v0.7 region:

| arm | ppl | S_net | core delivery |
|---|---|---|---|
| unrotated | 19.528 | −3.8113 | 0.1544 |
| hadamard | 20.646 | +0.1206 | 2.5645 |
| noise:3e-2 | 19.595 | −3.7219 | 0.1614 |
| noise:1e-1 | 20.230 | −3.5934 | 0.1835 |
| noise:3e-1 | 24.651 | −3.4678 | 0.1891 |
| noise:1 | 12263.342 | −2.8303 | 0.2502 |

**The sweep BRACKETS.** σ = 1e-1 sits at 20.230 and σ = 3e-1 at 24.651, straddling hadamard's
20.646, so §A2's COVERAGE-IMPOSSIBLE branch does not fire and the scored run proceeds.

**Scored ladder, chosen now and stated with its reason before any of it is run:**
`noise ∈ {3e-2, 1e-1, 1.7e-1, 3e-1}` × 3 seeds, with 1.7e-1 the geometric midpoint of the
bracketing pair so the fit has a point near the target rather than only either side of it.

**σ = 1 is EXCLUDED from the scored ladder, and this is the reason.** At ppl 12263 it is a
destroyed model roughly 600× the ladder's range; in a regression of S against ppl it would be a
leverage monster that alone determines the slope, and the v0.7 machinery fits linearly in ppl by
frozen design. It is not needed to bracket — 1e-1 and 3e-1 already do — and it ships in the
ladder-shape row (§6.2.5 requires ALL arms, admissible or not) as a calibration point. Excluding a
point to make a fit tractable is a decision that can go wrong, so it is recorded here, in advance,
rather than discovered in the artifact.

Observation, not a verdict: across the whole calibration the noise arms' release signature moves
from −3.72 to −2.83 while their perplexity moves from 19.6 to 12263. Hadamard sits at +0.12 with
ppl 20.6. Whether that survives the scored ladder's regression and its admissibility gates is what
CO-A2n is for.

## 2026-08-17 — CO-A1r run 1 BANKED: VOID-INSTRUMENT, and the gate caught a defect in MY code

Artifact `results/copernicus_a1r` (exit=0). C2 = 165 windows, clean ppl 21.0079.

**§A1.1 worked exactly as intended.** `a1r_decisive_k_exists` PASSED: MEASUREMENT-VALID k = [2, 4]
→ **decisive k = 4**, precisely the fallback predicted from the v0.7 C half before this run
existed. The arm no longer dies on saturation; the ppl cap is gone and the validity rule carries it.
topsigma dynamic range, bottomsigma floor and sane-ppl all PASSED.

**§A1.2 also worked — by failing, on a defect I introduced.** `a1r_twin_battery__core` PASSED
(p = 0.151). `a1r_twin_battery__topenergy` FAILED (p = 0.032, U = 23/25): twin draws
[0.1331, 0.1613, 0.1866, 0.1391, 0.2258] against references
[0.1231, 0.0921, 0.0622, 0.0766, 0.1497] — a displaced POPULATION, not one hot draw. So the arm
voids again, and the verdict of record for run 1 is VOID-INSTRUMENT.

**Diagnosis, run before any fix and confirmed empirically rather than argued.** Two hypotheses: the
twin construction is not exchangeable with its reference, or my seeding broke the battery's
independence.
- Exchangeability HOLDS. Over 4000 draws the twin's support is uniform — marginal coordinate
  frequency 250.0 ± 14.8 against the reference's 250.0 ± 15.8 (expected 250.0), and overlap with
  the ORIGINAL topenergy support 3221 vs 3256 against an expected 3200. The constructions are the
  same object per layer, as v0.7's reading claimed.
- The SEEDS were the defect. Twin seeds `1337 + 11(r+1) + L` and `1337 + 23(r+1) + L` COLLIDE
  across draws: 28 of 90 (draw, layer) cells share a seed with another cell, while the references'
  `900(r+1) + L` spacing gives ZERO collisions. The five twin draws were therefore not
  independent — one unlucky shared layer-permutation lifts several draws together, which is a
  mechanism for exactly the correlated upward shift observed, and it breaks the independence a
  rank-sum assumes.

So the amendment's new gate did its job on its first outing: it detected a displaced twin
population, and the displacement was real — it just came from my seed spacing rather than from the
model. A gate that fails on a genuine defect is the gate working.

**Disposition.** Run 1's VOID-INSTRUMENT stands as recorded and is not retro-scored. The spacing is
now 10000/20000 (far wider than the 18 layers, zero collisions, asserted in the dry-run alongside a
test that the colliding spacing really did collide). CO-A1r is re-run as the SECOND of §A1.3's two
permitted jobs. Both runs are reported.

## 2026-08-17 — CO-A2n BANKED: COVERAGE-IMPOSSIBLE, for a MEASURED reason

Artifacts: `results/copernicus_a2n` (6 arms × 3 seeds, 144 rows, 2592 per-layer rows) and
`results/copernicus_a2n_score`. Thresholds hash `e651582246a783a9…` — byte-identical to CO-A2's,
which independently confirms the unrotated reference reproduces across runs.

Gates: `a2_anchor_recompute` PASS · `a2_vhat_gate_fails_on_hadamard` PASS (0.018–0.021 against a
band lower bound of 0.7664 — the positive control fails hard) · `a2_primary` FAIL ·
`b3_depth_nonuniform` FAIL.

| arm | mean ppl | S_net | core delivery | v̂ Spearman (band lo 0.7664) | admissible |
|---|---|---|---|---|---|
| unrotated | 19.533 | −3.6863 | 0.1700 | 0.8119, 0.8464 | yes |
| noise:3e-2 | 19.561 | −3.7656 | 0.1616 | 0.8623, 0.8279, 0.8453 | yes |
| noise:1e-1 | 20.050 | −3.5879 | 0.1850 | 0.8582, 0.8181, 0.7824 | yes |
| noise:1.7e-1 | 20.814 | −3.6790 | 0.1745 | 0.8204, **0.7651**, 0.8441 | **no** |
| noise:3e-1 | 24.621 | −3.5090 | 0.1946 | **0.7540**, **0.7546**, 0.8015 | **no** |
| hadamard | 20.639 | −0.0413 | 2.3194 | 0.0181, 0.0203, 0.0205 | no (positive control) |

**Verdict: COVERAGE-IMPOSSIBLE**, and the reason is NOT the one §A2 anticipated. §A2 pre-named the
branch for "noise-to-ppl saturates below the target"; the calibration showed it does not — σ=3e-1
reaches ppl 24.6 and σ=1.7e-1 reaches 20.814, ABOVE hadamard's 20.639. The ladder fails to bracket
because the two arms that DO bracket are excluded by the denominator-intactness gate: admissible
arms top out at 20.050.

**The finding underneath, which is graded rather than binary.** The v̂ column-profile Spearman
degrades MONOTONICALLY with init-noise magnitude — 0.85 at σ=3e-2, 0.82 at 1e-1, 0.81 at 1.7e-1,
0.77 at 3e-1 — walking into the reference band's lower edge exactly as the noise becomes large
enough to match hadamard's perplexity cost. For this mechanism "denominator-intact" and "damaging
enough to bracket" are in TENSION: isotropic init noise big enough to cost 1.1 ppl also perturbs
which coordinates Adam's second moment ranks highest, so it is not a clean control for a claim about
Adam's denominator. That is a measured property of the noise axis, not a shortfall of the sweep.

Recorded precisely and NOT acted on: `noise:1.7e-1` misses admissibility by **0.0013** on a single
seed (0.7651 against 0.7664). Had that seed landed a hair higher the ladder would have bracketed.
The gate is frozen, it was calibrated before any ladder delivery was read, and it is not being
relaxed after seeing which side of it an arm landed on.

**Context that cannot be scored, stated as such.** Every noise arm's release signature sits between
−3.51 and −3.77 across a perplexity range of 19.56 → 24.62, while hadamard sits at −0.0413. The
deflationary account draws no support from these arms either — but two of them are inadmissible, so
that observation is a context row and not a verdict.

**Consequence for item 86, per §A2's own semantics.** MECHANISM-CLEAN here would have upgraded
CO-A2's scope; DEGRADATION-DRIVEN would have reopened item 86. COVERAGE-IMPOSSIBLE does neither.
CO-A2's verdict stands exactly as banked — "learning-rate degradation does not explain the
release" — and the noise axis stays open, now with a measured obstruction rather than an unreached
target.

## 2026-08-17 — CO-A1r run 2 BANKED: the instrument is repaired, the verdict is AMBIGUOUS

Artifact `results/copernicus_a1r2` (exit=0). C2 = 165 windows, clean ppl 21.0079.
Register: CONFIRMATORY-WITH-DISCLOSURE.

**Every instrument gate PASSES.** Twin batteries both pass after the seed fix — core p = 0.548
(twin median 0.0786 vs reference 0.0893), topenergy p = 0.690 (0.0905 vs 0.0921). Compare run 1's
topenergy p = 0.032 with twin median 0.161: with independent seeds the twin population sits right
on its reference, which is what confirms the run-1 failure was the seeding and not the model.
topsigma dynamic range, bottomsigma floor, sane ppl, and `a1r_decisive_k_exists` all PASS.
MEASUREMENT-VALID k = [2, 4] → **decisive k = 4**, as predicted before the run.

**The verdict is AMBIGUOUS — no branch fired — and here is exactly why.**

`a1r_equal_k_adjudicating` **FAILED**: mean cos²(core, topenergy) at k = 4 is **0.4790**, well over
the frozen ceiling c* = 0.25, so the equal-k contrast is NON-ADJUDICATING and §6.1.5's fallback
hands the topenergy leg to the set-difference cells. (cos²(core, anti) = 0.0000 — orthogonal
extremes of one Gram, exactly as §6.1.5 assumed when it let the anti leg stand.)

At k = 4 on C2: core +0.9877, anti +4.4603, topenergy +3.9998. The decisive cells:

| cell | point | 95% CI | one-sided lower |
|---|---|---|---|
| core vs random | +0.9882 | [+0.9657, +1.0104] | +0.9690 |
| core − topenergy | −3.0121 | [−3.0953, −2.9319] | −3.0841 |
| core − anti | −3.4726 | [−3.5436, −3.4012] | −3.5340 |
| **equal-ENERGY: core − k_b topenergy** (k_b = 2) | **−0.7299** | **[−0.7616, −0.6988]** | −0.7556 |
| **core⊖topenergy vs matched-dim random** | **−0.0451** | **[−0.0489, −0.0413]** | −0.0483 |
| core⊖topenergy − topenergy⊖core | −14.1553 | [−14.5477, −13.7785] | −14.4905 |

SINK-SPECIFIC cannot fire: under the fallback its topenergy leg needs core⊖topenergy separated
ABOVE random, and it is below; its anti leg needs core above anti, and core is 3.47 below.
EXTREMES cannot fire: anti − core = +3.4726 against an equivalence band of ±0.2426. ARTIFACT cannot
fire: core sits 0.99 outside the random band.

TRAFFIC did not fire either, and the reason is a genuine gap in the branch's coverage rather than a
close call. TRAFFIC's fallback form requires core⊖topenergy INSIDE the matched-dimension random
band; the measured cell is **BELOW** it — the part of core that is not in topenergy does LESS damage
than a random subspace of the same width. "Below the band" is a third state the branch set does not
name, so nothing fires and the frozen precedence returns AMBIGUOUS.

**§11 / §A1.3 both ways.** The director's §A1.3 row predicted TRAFFIC; TRAFFIC did not fire, for the
coverage reason above, even though the equal-ENERGY contrast (−0.7299, interval strictly negative)
points hard in the traffic direction and replicates the v0.7 C-half sign on unseen windows. The
small-k row predicted the residual would replicate and fire on C2: **`a1r_small_k_residual_sink_specific`
PASSES** (one-sided lower bound +0.3084). So one pre-registered prediction landed, one did not, and
the headline verdict is neither.

**Item 27 remains UNDECIDED.** An AMBIGUOUS arm decides nothing, and the payload register does not
move. What CO-A1r did settle is that the v0.8 repairs work: the arm now scores instead of voiding,
the twin battery survives a hot draw and still catches a real defect, and the measurement-validity
rule produces a decisive k rather than an empty set.

## 2026-08-17 — CO-B2 (item 23) + CO-B4 (item 25) BANKED: the shadow account SURVIVES at L17

Artifact `results/copernicus_b2b4` (exit=0, CPU minutes). Both arms use the same instrument; only
the map and the layer change.

The open BIND-AT-FREEZE loader row is resolved, and not the way it was assumed: `_lm_decoder_sd`
strips down to `lm.model` and therefore DROPS `lm_head`, which is exactly the matrix CO-B2 needs, so
it could not be reused. The head, the final RMSNorm gains and `embed_tokens` are resolved off the
loaded model instead — lm_head (257216, 2048), γ_final (2048,), embed (257216, 2048).

| cell | cos² | Haar band | rotation-twin band | MATCH |
|---|---|---|---|---|
| **B2 L17 output shadow** (lm_head · diag γ) | **0.22652** | [0.01464, 0.01660] | [0.01438, 0.01644] | **yes** |
| B2 L17, UNFOLDED lm_head (context) | 0.33327 | [0.01453, 0.01762] | [0.01531, 0.01655] | yes |
| **B4 L0 embedding shadow** | **0.02136** | [0.01485, 0.01691] | [0.01396, 0.01673] | **yes** |

**CO-B2 = REFUTER-DID-NOT-FIRE.** The killer §3 named in advance was "cos² vs the shared subspace at
Haar"; it is ~14× Haar and clears the spectrum-preserving rotation twin by the same margin. The
directions L17's writes leave unlit ARE the directions the effective output map is least sensitive
to. Both nulls agree closely (0.0146–0.0166 vs 0.0144–0.0164), which is itself the check that
neither is accidentally measuring the map's conditioning.

**CO-B4 = REFUTER-DID-NOT-FIRE, but barely** — 0.02136 against a Haar upper edge of 0.01691, about
1.26× the null, against L17's 14×. §11's CO-B4 row predicted "L0 shadow weaker than L17's
(embedding side messier)" at LOW confidence: **confirmed**, and `b4_weaker_than_b2` fires.

A context row worth naming rather than burying: the UNFOLDED lm_head aligns MORE strongly (0.333)
than the γ-folded effective map (0.227). Folding the final-norm gains in — which is the correct map,
the one the residual stream actually sees — REDUCES the alignment by a third. Whatever the shadow
is, it is not made by the output gains.

Disclosed: the multimodal projector was not found by attribute search on this checkpoint, so §3's
"embed_tokens + multimodal projector structure" ships with the embedding half only. Reported as
absent rather than substituted.

## 2026-08-17 — CO-F3 (item 15) PARKS: the per-token labels were not banked

Archaeology done to the point of an exact answer rather than a vague blocker, because the inputs
were listed as verified at freeze and the gap is one level below that.

What IS banked, and it is a lot: 1782 per-token e_U series under `humboldt/humboldt_b1/vectors/`,
each `(n_tokens × n_banks)` float32 — e.g. `B1__eU__gemma-2b__code__L10__q_proj_in.npy` is
(49761, 21). The bank→column map resolves from the atlas's `vector_ref` convention
(`…npy#<col>`): seven banks per type in fixed order — core32(0), anti32(1), bottomsigma32(2),
complement32(3), haar32_s0/s1/s2(4/5/6) — so q_proj_in holds q/k/v × 7. The twin channels §6.3
requires are therefore banked columns, and five corpora plus a 5-language parallel set exist.

What is NOT banked is the thing MI needs. `e_U_series` rows carry **zero** non-null `token_class`
(checked over all 24948 of them), and the `parallel` corpus pools ar/en/ru/sw/zh into ONE series
with only `e_U_mean_by_class` banked beside it — per-class MEANS, 3780 rows per language. Mutual
information needs the per-token JOINT distribution of (sink energy, class); a table of per-class
means cannot produce it. Position is in the same position: the series is a flat concatenation with
no banked sequence boundaries.

So CO-F3 PARKS under §6.4, with an unlock that is now specific rather than generic: **bank the
per-token class and position labels alongside the e_U series** — a small addition to the HUMBOLDT
B1 job, since those labels demonstrably existed at build time (they produced `e_U_mean_by_class`) —
or re-derive them by re-tokenising the five corpora in the identical order.

This is the third instance of one pattern in this program, and it is worth naming as such: CO-B3
found the per-layer addends summed away before banking, CO-X4 found the short-run ΔW never banked
at all, and CO-F3 finds the per-token labels dropped after use. Aggregates were banked; the
per-unit objects that a later question needs were not. That is a banking-policy finding, not three
unrelated accidents.

## 2026-08-17 — W-F tier input triage, so the remainder is precise rather than a to-do list

Checked every remaining session-2 W-F arm against its stated input, rather than leaving them as
undifferentiated "not run".

**PARKED — the stated input does not exist:**
- **CO-B5 (item 77).** The PRAGNANZ ladder banked only `refit_ft-aokvqa-da_K16.npz`; there is **no
  K32 object**, consistent with the recorded "ladder K32 VOID". B5's stated comparator — "the
  PRAGNANZ rank-32 endpoint object" — was never banked. Unlock: re-run the PRAGNANZ ladder at
  K32, or re-charter B5 against the K16 endpoint with the rank change disclosed. Re-chartering
  changes the arm's object and is the director's call, not the executor's.
- **CO-V6b (item 20).** No J-lens prefix exists anywhere in the bucket. §3 already conditioned this
  arm on "CPU, once vectors exist"; they do not.
- **CO-F3 (item 15).** Per-token class/position labels not banked (recorded above).

**INPUTS EXIST, binding work remains (PLANNED, not blocked):**
- **CO-B6 (item 61).** `mercator_ontogeny{,2,3}` prefixes exist and CO-B2's machinery — bottom
  right-singular subspace, Haar band, spectrum-preserving rotation twin — is now written and
  tested, which is exactly what §3 said B6 would ride. What it still needs is the OLMo step-0 and
  final checkpoints pulled and their shadow subspaces compared against the self-band ceiling.
- **CO-F6 (item 80).** 179 PLENUM prefixes; needs M-C1's feature set bound to its artifact before
  the leave-one-out-vs-predict-the-mean gate can be written honestly.
- **CO-X2 (item 53 + 82).** 70 Llama-3.2-3B bank objects in `mercator_recensus6`; the row-Gram
  treatment additionally needs a Llama fine-tune DELTA cloud, which is a different object from the
  per-base recensus banks and is not yet confirmed to exist.
- **CO-F2 (item 76).** QUORUM artifacts hold `per_donor` / `aggregate` / `census_ranks`, but no
  agreement-vs-pool-size curve; the retrodiction needs that curve, so it is the same
  aggregate-banked/per-unit-missing shape and may resolve to a park once confirmed.

**CO-B1 risk, recorded now.** It is 4 of 24 LOO folds in at roughly 12 minutes per fold (two
16384² Lanczos solves plus two term recomputations each). The remaining folds will consume most of
its 420-minute budget, so the disjoint half-split and the subsample-stability curve may be reaped
before they run. The job saves after every fold, so the jackknife influence instrument — item 22's
[FIRST] question and the arm's primary gate — survives regardless; instruments (ii) and (iii) are
the ones at risk. Flagged rather than discovered later.

## 2026-08-17 — CO-B6 (item 61) BANKED: the shadow is LEARNED, not newborn tissue

Artifact `results/copernicus_b6` (exit=0). Suite `allenai/OLMo-2-0425-1B`, 267 step revisions;
compared the earliest (`stage1-step0-tokens0B`) against the latest
(`stage1-step1907359-tokens4001B`, 4001B tokens). Output maps 100352 × 2048 each.

| quantity | value |
|---|---|
| cos²(step-0 shadow, final shadow) | **0.01535** |
| Haar floor band (12 draws) | [0.01507, 0.01660] |
| final-vs-final SELF-BAND ceiling (12 bootstrap draws) | [0.90466, 0.93002] |

**Verdict: CHANGED.** The observed alignment sits INSIDE the Haar band — the step-0 output shadow is
at chance with respect to the final one. §11's CO-B6 row predicted "shadow content substantially
unchanged step-0 → final" at low-mid confidence: **refuted**, and not marginally.

The self-band is what makes that statement worth anything. Two bootstrap estimates of the SAME
final shadow agree at 0.905–0.930, so the instrument had roughly sixty times the resolution needed
to detect persistence if there were any. This is a gate that could have fired and did not, rather
than a null from a blunt instrument.

**Scope, stated because it is easy to overreach here.** CO-B2 found, on PG1, that the directions
L17's writes leave unlit are the directions the effective output map is least sensitive to. CO-B6
says, on OLMo-2-1B, that a model's output shadow at initialisation bears no relation to its trained
one. These are DIFFERENT MODELS and different lineages; B6 does not license "PG1's L17 shadow is
learned". What it does establish is that an output shadow is not an artifact of initialisation
geometry in general — the newborn-tissue reading of item 61 does not survive — which is exactly the
question §3 chartered it to ask, and the cross-model step is a connect-not-proof context row.

---

## 2026-08-18 — two census/metadata defects, both caught by the arm they broke

Neither of these is a science result. Both are recorded because each one produced an artifact that
was *readable as* a result, and in one case that artifact had already been written to S3.

### D99 — CO-X1a read an index file that cannot answer the question the arm asks

The first X1a run died on its own base: `AssertionError: lerobot/smolvla_base exposes no
safetensors index`. `smolvla_base` is single-shard, so it publishes `model.safetensors` and no
`model.safetensors.index.json` at all.

The crash was the cheap half. Fixing it surfaced the real defect: **the index carries a `weight_map`
and no shapes.** An arm chartered as *key-aligned shape validation* was reading a file with no
shape in it, and would have "validated shapes" by comparing key names — for every repo, including
the sharded ones where it ran without complaint. Had the base been sharded, this arm would have
completed, banked, and reported a shape census it never performed.

Replaced with `get_safetensors_metadata`, which returns names *and* shapes for sharded and
single-shard repos alike and is still header-only — no weights move. The shape comparison it enables
is now a live reject branch (`shapes[k] != base_shapes[k]`), not a described one, and the test suite
gained a case asserting the mismatch branch can reject before a repo is marked surviving.

Re-run at `results/copernicus_x1a2` (`copernicus_x1a` holds the failed v1; both retained).

### D100 — CO-F9's census was a truncated name search, and it had already banked

CO-F9 ran to `exit=0` and wrote a complete artifact with counts for all five item-39 bases. The
counts were not a census.

Two independent defects, both pushing the same direction:

1. **The cap bound.** Enumeration was `api.list_models(search=<base name>, limit=1000)` over two
   terms. `search("gemma-2b")` returns exactly 1000 results at `limit=1000` and exactly 5000 at
   `limit=5000` — the population exceeds any cap tried, so the banked `n_candidates=1979` for
   gemma-2b (and 1889 for gemma-7b) were **truncation artifacts**, the two-term sum of a cap.
2. **A name match is not lineage.** `search=` returns repos whose name contains the string. It
   never established that a repo was trained *from* the base, which is the only relation under
   which a delta against that base is defined.

**Consequence for the banked v1, stated precisely:** `three_class_roster_ok=false` for gemma-2b and
gemma-7b is **un-established, not false**. Those are exactly the two bases whose searches saturated.
The claim that rlhf is the binding constraint survives at Llama-3.2-3B and Mistral-7B-v0.3, whose
enumerations did not saturate — but it was never tested at the two that did.

Replaced with `base_model:finetune:<base>`, enumerated exhaustively (`limit=None`). The relation
scoping is not incidental. Mistral-7B-v0.3's 828 declared derivatives split:

| relation | n |
|---|---|
| finetune | 371 |
| adapter | 369 |
| quantized | 85 |
| merge | 5 |

So the unscoped derivative count overstates the usable roster by ~2.2×, and its single largest
contaminant is the LoRA mass that **CO-X1a exists to reject**. The excluded relations are now
counted and recorded per base rather than dropped, because "most declared derivatives of this base
are adapters, not fine-tunes" is itself the forensic answer item 39 is asking for.

Re-run at `results/copernicus_f92`; v1 at `results/copernicus_f9` is superseded, retained, and must
not be read as a census.

### What these two share

Both arms asked a question about a *population* and answered it with a *sample whose boundary was
set by the tool* — an index file's schema in one case, a pagination cap in the other — with nothing
in the artifact recording that a boundary had been hit. The X1a version failed loudly only by the
accident of its base being single-shard. The F9 version did not fail at all.

The generalisable guard, now in both test files: **an enumeration must record whether it was
bounded.** A count that silently equals its own limit is not a count. `--limit` was deleted from F9
rather than defaulted higher, because a cap flag left in place is how the truncation returns.

### Two test-hygiene defects, same root

`test_thresholds_come_from_w010s_manifest_not_from_here` and `test_single_shard_repos_are_supported`
both failed on their own explanations — substring assertions (`"MIN_PER_CLASS = 4" not in SRC`,
`"model.safetensors.index.json" not in SRC`) fired on docstrings that named the forbidden thing in
order to record why it is forbidden. Fixed by matching **code shapes** rather than bare names
(`filename="model.safetensors.index.json"`), and by removing the restated threshold values from the
F9 docstring — a number copied into prose beside a number read from an artifact is how the two
drift apart.

One of these mattered more than a red test. The F9 failure was masked at commit time by
`bash scripts/copernicus_check.sh 2>&1 | tail -2 && git add … && git commit`: a pipe's exit status
is `tail`'s, so **the gate reported failure and the commit proceeded anyway.** This is aws-pg gotcha
17 arriving through a door the gate script could not close. Every gate invocation in this session
now runs unpiped with its rc read directly.

---

## 2026-08-18 — CO-X1a BANKED (CHARTER): X1b unlocked, and the shape check paid for itself

`results/copernicus_x1a2`. Base `lerobot/smolvla_base` (500 parameter tensors); 399 candidate
derivatives examined by safetensors header only, no weights moved.

**331 survivors.** The census floor is 12, so **CO-X1b is unlocked** — the scored half of item 40
has a roster nearly thirty times the size it needs.

Reject ledger, all 68:

| reason | n |
|---|---|
| no readable safetensors metadata | 60 |
| key set does not align (0/500 shared) | 4 |
| adapter/LoRA repo | 2 |
| **shape mismatch on 136 shared keys** | **1** |
| key set does not align (10/500 shared) | 1 |

That single row is the one worth pausing on. It is a repo whose key set aligns with the base — it
would have passed the key-name comparison D99 replaced — and whose 136 mismatched shapes make a
delta against the base undefined. The instrument that could not have caught it ran, undetected, in
the first version of this arm. One repo in 399 is a small number, and it is also the difference
between a roster and a roster with a silent hole in it.

The 60 no-metadata repos are not a defect: a repo can publish `.bin`, publish nothing, or be gated.
They are recorded, not silently dropped.

## 2026-08-18 — CO-F9 BANKED (CHARTER): no three-class roster exists at any of the five bases

`results/copernicus_f93` supersedes `f9` (D100 truncation) and `f92` (lineage-tag contamination).
Enumeration `base_model:finetune:<base>`, exhaustive, recipe classified from tags and repo name
with `base_model:*` excluded.

| base | n finetunes | sft | dpo | rlhf | undeclared | 3-class |
|---|---|---|---|---|---|---|
| google/gemma-2b | 306 | 9 | 180 | 2 | 115 | no |
| meta-llama/Llama-3.2-3B | 518 | 28 | 412 | 2 | 76 | no |
| Qwen/Qwen2.5-3B | 512 | 29 | 416 | 0 | 67 | no |
| mistralai/Mistral-7B-v0.3 | 371 | 53 | 254 | 1 | 63 | no |
| google/gemma-7b | 367 | 6 | 344 | 2 | 15 | no |

**0 of 5 bases clear `min_per_class = 4` on three classes; 5 of 5 clear it on two (sft vs dpo).**
W0-10's VOID-underpowered verdict is therefore not a roster that was assembled badly — under these
criteria a three-class roster does not exist at any of its five passing bases, and rlhf is the
binding constraint everywhere (0–2 repos).

Two things this does *not* say. It does not say W0-10's own probe was wrong; that probe used
different criteria and its numbers are not comparable to these. And it does not say a
recipe-classification arm is impossible — the two-class design is amply powered at all five bases,
by a wide margin.

**The instrument's own limit, disclosed and now measured.** rlhf binds everywhere, and the frozen
rlhf markers (`rlhf`, `ppo`, `rlaif`, `reward`) name the PPO-era vocabulary. If that set has gone
stale, "no three-class roster exists" is an artifact of the classifier rather than of the Hub. The
post-PPO markers (`grpo`, `rloo`, `reinforce`, `rlvr`, `verl`, `openrlhf`) are counted in a
re-run at `results/copernicus_f94` and reported **separately** — folding them into `CLASS_MARKERS`
after seeing rlhf come back near zero would be precisely the post-unblind rule change §6.5 forbids.
The frozen counts above remain the statistic; the gap is measured and handed to the successor.

**Adapter mass, recorded because it is the item-39 answer nobody asked for.** Non-finetune relations
excluded per base: gemma-2b 23,696 adapters / 36 quantized / 8 merges; gemma-7b 9,194 / 22 / 1;
Llama-3.2-3B 390 / 153 / 36; Qwen2.5-3B 436 / 53 / 17; Mistral-7B-v0.3 369 / 85 / 5. For gemma-2b
the declared adapters outnumber the full fine-tunes **77 to 1**. Any future arm that needs a
full-weight delta cloud at scale is fishing in a much smaller pond than "derivatives of this base"
suggests, and the contaminant is exactly the LoRA mass CO-X1a rejects.

### CO-F9 addendum — the RL-marker sensitivity, and why it was measured rather than assumed

`results/copernicus_f94`. Same census, same frozen classification, plus a separate count of the
post-PPO RL vocabulary (`grpo`, `rloo`, `reinforce`, `rlvr`, `verl`, `openrlhf`).

| base | rlhf (frozen markers) | modern-RL | new |
|---|---|---|---|
| google/gemma-2b | 2 | 0 | 0 |
| meta-llama/Llama-3.2-3B | 2 | 6 | 6 |
| **Qwen/Qwen2.5-3B** | **0** | **118** | **118** |
| mistralai/Mistral-7B-v0.3 | 1 | 0 | 0 |
| google/gemma-7b | 2 | 1 | 1 |

**Qwen2.5-3B's rlhf count of zero is an artifact of the marker vocabulary, not of the Hub.** It has
118 declared RL fine-tunes; the frozen set — `rlhf`, `ppo`, `rlaif`, `reward` — cannot see any of
them. Qwen2.5 is the standard base for RL-reasoning work, and that entire population is invisible
to a PPO-era classifier.

The consequence for the charter is not marginal. Under the frozen markers, **0 of 5** bases support
a three-class roster. Counting post-PPO RL, Qwen2.5-3B (29 sft / 416 dpo / 118 RL) and
Llama-3.2-3B (28 / 412 / 8) both clear `min_per_class = 4` — **2 of 5**, and Qwen2.5-3B clears it
by a factor of thirty.

Both numbers are on the record and neither replaces the other. The frozen count is the statistic,
because changing `CLASS_MARKERS` after seeing rlhf come back near zero is the post-unblind rule
change §6.5 forbids, and a rule that gets relaxed until it returns a roster is not a rule. The
sensitivity is the instrument's own bound, measured because the alternative was to hand the
successor "no three-class roster exists" as though it were a fact about the world. Which of the two
governs a successor roster is a spec decision, not an executor one; both are here so that decision
can be made on numbers.

This is the same defect class as D100, caught one layer up. The truncated census bounded the
population by the tool's pagination; the stale marker set bounds it by the tool's vocabulary. In
both cases the artifact would have read as a complete answer.

### D101 — a missing attribute cost a live instance, and was decidable statically all along

CO-F5 launched, took an r7i.2xlarge, synced its inputs, and died on:

```
AttributeError: module 'infra.pg.copernicus_core' has no attribute 'hf_setup'
```

`hf_setup` lives in `humboldt_core`, which is what CO-B1 calls. The §14.2 dry-run gate did not catch
it and could not have: the call sits inside a `main()` a weight-free test cannot execute, and
`py_compile` checks syntax, not resolution.

Fixed, and the class closed rather than the instance. `tests/test_copernicus_job_attrs.py` walks
each job's AST for `<alias>.<name>` over `infra.*` aliased imports and asserts the attribute
resolves on the real module. A missing attribute is decidable without running anything, so it
should never reach an instance. Verified against the actual defect — reintroducing `C.hf_setup()`
fails the gate, restoring it passes — and it covers all 14 COPERNICUS jobs.

Relaunched at `results/copernicus_f5b`.

### D102 — CO-F4 compared coordinate labels from two different spaces, and got a clean-looking zero

The first F4 run completed, exit 0, and reported read/write top-32 coordinate agreement of **0/32 at
every depth** — L0, L9 and L17 alike, against a chance level of 0.5.

That is not a measurement. `humboldt/banks/down_proj__L9__core32.npy` is a **16384-dimensional**
input-side frame — the MLP intermediate — while `q_proj__L9__core32.npy` is 2048-dimensional
residual. A coordinate *index* only means the same thing in two frames when both index the same
space. Comparing them is comparing labels drawn from different alphabets, and 0 shared is an
arithmetic guarantee rather than a finding. The uniform zero across three depths was the tell: a
real quantity does not sit exactly at its floor everywhere.

The output-side frames are banked separately, in `mercator/banks` under a `__row__` infix. With
those, the arm independently reproduces the 2026-08-14 director mining note:

| quantity | F4 (recomputed) | mining note |
|---|---|---|
| read/write top-32 shared, L9 | 26/32 | 26/32 |
| write bank leverage max, L9 | 0.6988 at coordinate **1967** | 0.699 at coordinate 1967 |

Independent agreement to three decimals on a number derived by a different person from the same
banks, through a separate implementation. This is the §9.7 re-derivation standard applied to a
mining note rather than a verdict, and it is the first time coordinate 1967 has been reproduced
outside the note that named it — which is item 62's (CO-F8) whole subject.

`coord_agreement` now refuses frames of unequal ambient dimension and derives its chance level from
the actual `d` rather than a hardcoded 2048. Re-run at `results/copernicus_f4c`.

**The generalisation, since this is the second of its kind today.** D100 answered a question about a
population with a sample the tool had silently bounded. D102 answered a question about a shared
basis with two bases that were silently different. In both cases the artifact was complete,
well-formed, and wrong in a way no gate was watching for — and in both, the tell was a number that
was *too clean*: an `undeclared` count of exactly zero, a shared-coordinate count of exactly zero at
every depth. Uniformity across cells that ought to differ is now on the list of things to look at
before banking.

## 2026-08-18 — CO-F4 BANKED (CHARTER): the L9 dossier

`results/copernicus_f4c`. Banked artifacts only: HUMBOLDT column frames, MERCATOR row frames,
`humboldt_b1` activation energy with its own Haar nulls, W0-1c massive-activation overlap. Every
statistic at L0, L9 and L17, so "L9 is special" is a reading of a profile rather than an assertion
over a single cell.

| quantity | L0 | L9 | L17 |
|---|---|---|---|
| read/write top-32 shared coords (chance 0.50) | **0** | **26** | **16** |
| write bank leverage max | 0.6677 @ **1967** | 0.6988 @ **1967** | 0.8992 @ 565 |
| read bank leverage max (Haar 0.0156) | 0.7974 | 0.8992 | 0.8859 |
| lone read direction, max component | 0.8202 | 0.8057 | 0.6579 |
| lone read direction, participation ratio | 2.2 | 1.9 | 3.5 |
| **core32 activation energy / Haar** | **0.0007×** | **24.80×** | **17.88×** |
| massive-activation overlap, base (Jaccard) | 0.0323 | 0.2740 | 0.1717 |

**First: an independent re-derivation.** Every row-side number reproduces the 2026-08-14 director
mining note — 0/32, 26/32, 16/32 coordinate agreement, and write leverage 0.668/0.699 at coordinate
1967 — from the same banks through a separate implementation. §9.7's re-derivation standard applied
to a mining note rather than a verdict; nothing in the note needed correcting.

**Second, and this one is new: the L0 core carries no activation energy at all.** The bottom-32
subspace at L0 sits at 0.0007× its Haar expectation — three orders of magnitude *below* chance,
not near it — while the same construction at L9 carries 24.8× and at L17 17.9×. The avoided
subspace at L0 is not a lightly-used part of the residual stream; on this corpus it is
approximately unused. That is a different kind of object from the L9/L17 core, which is heavily
loaded and heavily avoided at once.

Read with the coordinate agreement, the depth story is legible: at L0 the read and write sides share
**zero** of their top-32 coordinates and the read-side core is energetically empty; by L9 they share
26 and the core carries 25× chance energy; by L17 agreement falls back to 16 while the write side's
rank-1 coordinate moves off 1967 to 565. L9 is where the two sides are most nearly the same object.

**What is not claimed.** This is a CHARTER row: a described artifact, no verdict, and the
convergence record marks which two of the five instruments were recomputed here (the lone direction
and read-column arrival) and which three are cited from their own arms. Two figures from item 49's
prose — the 4.4× bottom-eigenvalue separation that names the direction "lone", and the 7.6×
position-0 spike — are **not reproduced and must not be read off this artifact**. The banks publish
eigenvectors, not the spectrum they came from, so re-deriving the separation needs the 24-delta
Gram; the position spike is an `e_U_mean_by_class` quantity with no frozen token-class binding here,
the same missing object CO-F3 is parked on.

## 2026-08-18 — CO-F8 BANKED (CHARTER): coordinate 1967 has a twin, and the two split by side

`results/copernicus_f8`. Every banked bottom-32 frame living on the 2048 residual axes: 162 cells
admitted (108 column / read, 54 row / write), 90 excluded by measured dimension — 54 at d=16384 (MLP
intermediate: down_proj columns, gate/up rows) and 36 at d=256 (MQA k/v row frames). Excluding by
`d` rather than by name is D102 applied before the fact.

**The control is the result.** Some coordinate is rank-1 in every cell, so 1967's count means
nothing until every coordinate's count is on the table. The leaderboard:

| coordinate | cells where it is rank-1 (of 162) |
|---|---|
| **674** | **48** |
| **1967** | **23** |
| 50 | 19 |
| 1699 | 8 |
| 752 | 6 |
| …48 others | 1–5 each |

**1967 is not the model's most-avoided direction. It is second, and 674 leads it two to one.**
53 distinct coordinates take rank 1 somewhere, so this is a population and not a singleton — but
not a flat one either: the top three hold 90 of 162 cells.

**The split that makes it structure rather than a leaderboard.** The two leaders do not compete;
they partition by side.

| side | cells | leader | share | 1967's rank-1 count |
|---|---|---|---|---|
| column (read) | 108 | **674** | 44% | **0** |
| row (write) | 54 | **1967** | 43% | 23 |

1967 is rank-1 in **zero** of 108 read-side cells. All 23 of its rank-1 cells are row-side, and all
23 fall in exactly the two output-writing types: `down_proj` (14) and `o_proj` (9) — the MLP writer
and the attention writer. Of the 36 writer cells, 1967 leads 23, or 64%.

So the honest statement is not "the most-avoided direction in the model" but **the writers' shared
distinguished coordinate** — agreed on by the attention and MLP write paths alike, and not by the
readers, who have their own in 674. That 674 is also the coordinate carrying CO-F4's L9 read-side
lone direction (max component 0.806, bank leverage 0.899) is the same fact seen from the other arm.

1967 is nonetheless strongly loaded everywhere, which is why the singular framing survived so long:
its median rank across all 162 cells is 18 of 2048, and its mean leverage is 24.5× the Haar
expectation. Being second is not being ordinary.

**What this costs the earlier story.** The 2026-08-14 mining note's R1(d) reading — "the write column
leads; the read column follows", with 1967 as the rank-1 write coordinate at L0 and L9 — is
confirmed and sharpened: it holds across 18 layers and both writer types, not just the two layers
sampled. What does not survive is the promotion of 1967 to *the* avoided direction of the model. A
memorable number attached to a real but side-specific object is exactly the shape premature
unification takes, and the arm that would have celebrated it is the one that found the twin. The
curiosity reserve paid for the control, and the control is what produced the finding.

## 2026-08-18 — CO-F5 BANKED: REFUTER-FIRED. Massive-activation drift is not ordered by write size

`results/copernicus_f5d`. 216 paired cells (2 PG1 fine-tunes × 18 layers × 6 types), overlap drop
from DARWIN W0-1c's `outlier_overlap_jaccard`, paired against ‖ΔW‖_F at the same (layer, type).

| quantity | value |
|---|---|
| Spearman ρ (216 cells) | **0.0017** |
| bootstrap CI (2000 draws, pairs resampled) | [−0.1344, +0.1341] |
| shuffled-pairing null band | [−0.1258, +0.1303] |

§6.3's rule: MONOTONE iff the CI excludes 0 **and** exceeds the shuffle band. It does neither — the
point estimate sits essentially on top of the null's mean, and the CI is barely wider than the band
built by destroying the pairing. **REFUTER-FIRED.** §11 carried CO-F5 at mid confidence; the
prediction does not land.

**Disclosed, because it points the other way and someone will find it later.** Both per-model
estimates are *negative*: vqav2 ρ = −0.044, refcoco-seg ρ = −0.280. The frozen statistic is the
pooled one and it is what decides the row, but within each fine-tune the weak tendency is for
outlier-set drift to *decrease* as the write grows — the opposite of the hypothesis. With n=2
models and no pre-registered per-model gate this is an observation, not a claim, and it is recorded
so a successor can test it rather than rediscover it.

**Power bound, stated in the artifact and repeated here.** W0-1c harvested five models, of which
only two are PG1 fine-tunes (`gemma-2b` is the LM ancestor, `pi0-reshell` a re-shelled VLA, neither
with a fine-tuning ΔW against this base). The Spearman is well-posed at cell level; a claim about
fine-tunes in general is not. The unlock is one job: harvest the massive-activation set for the
other 22 manifest fine-tunes.

## 2026-08-18 — CO-F7 BANKED (CHARTER): the overshoot is a ratio of two thousandths

`results/copernicus_f7`, read from M-6's own artifact at `mercator_wpb5`. Two accounts were named
with their killers before the numbers were read.

**Account A — reconstruction as regularization — is killed at its named killer.** It predicts the
decoded model beats the BASE, not merely the fine-tune it reconstructs. Mean(decoded − base) is
**positive at every rung** (r = 8/16/32/64/128), so no rung's decoded model is better than base on
average. Low-rank reconstruction is not cleaning anything up here.

**Account B — a ratio with a vanishing denominator — is supported, and it is worse than "small".**
The relative gap divides by the base→fine-tune task-loss distance. Across the 8 fine-tunes that
distance is:

| | |
|---|---|
| mean | +0.00115 nats |
| range | [−0.00158, +0.00691] |
| worse than base / better than base | **4 / 4** |
| sign stable | **no** |

Half the cohort's fine-tunes are *better* than base on this eval, so their denominator is negative
and the same absolute overshoot enters a pooled mean with the opposite sign. Computing the relative
gap only where the sign is meaningful (the 4 worse-than-base fine-tunes):

| r | absolute overshoot (nats) | beats own fine-tune | beats base | relative gap (n=4) |
|---|---|---|---|---|
| 8 | +0.000323 | 2/8 | 2/8 | −0.165 |
| 16 | +0.000471 | 3/8 | 1/8 | −0.101 |
| 32 | −0.000151 | 4/8 | 4/8 | −0.290 |
| 64 | +0.000034 | 3/8 | 3/8 | −0.018 |
| 128 | −0.000451 | 5/8 | 3/8 | −0.482 |

**M-6's headline −0.394 is a ratio whose numerator is 0.00045 nats and whose denominator is
0.00115 nats**, taken over a cohort in which the denominator changes sign. The overshoot is real in
the sense that 5 of 8 decoded models at r=128 do score below their fine-tune — and it is
four ten-thousandths of a nat. It is not evidence of regularization; it is what a ratio does when
fine-tuning barely moves the measured quantity.

**M-6's verdict is untouched.** `m6_ladder_reaches_the_true_finetune` stays VOID-INSTRUMENT. A
ladder that does not bracket its target cannot price it, and knowing *why* the gap is unstable does
not make the ladder bracket. This dossier characterizes; it does not rehabilitate. What it does
change is the standing of item 43's own framing: "reconstruction as regularization" was the
interesting reading, and it is the one the artifact rules out.

## 2026-08-18 — CO-F6 launched: M-C1 and PLENUM never shared a population

`results/copernicus_f6`. Item 80 reads "PLENUM's survival question with M-C1's feature set", which
sounds like a join of two banked artifacts. It is not, and the reason is worth recording because it
was invisible from either arm's own report.

**The two rosters are disjoint.** M-C1 built its roster with `darwin_census.select_derivatives`, a
live Hub census, and got 23 **community** fine-tunes — `DepositorOP/paligemma_vqav2`,
`NYUAD-ComNets/FaceScanPaliGemma_*`, `eagle0504/…`, `jesusgs01/…`. PLENUM's 24 units are the
**official** `google/paligemma-3b-ft-*-224` family. Checked rather than assumed:

| intersection | n |
|---|---|
| M-C1 roster ∩ frozen delta manifest | **0** of 23 |
| PLENUM units ∩ frozen delta manifest | **24** of 26 |
| M-C1 roster ∩ PLENUM units | **0** |

So M-C1's *fitted coefficients* cannot be carried to PLENUM's units — there is no shared model to
anchor them. Its *feature definitions* can, and F6 imports `features()` and `BANKS` from
`mercator_c1` verbatim (a test asserts the imported objects are identical, so "M-C1's feature set"
cannot drift into a lookalike) and recomputes the eleven numbers on PLENUM's own 24 units.

Two consequences worth carrying past this arm. First, "run arm X's model on arm Y's data" is a
population question before it is a statistics question, and neither arm's report states its roster
in a form that makes the mismatch visible — both say "the PG1 fine-tune family". Second, the
recompute is cheap precisely because M-C1's features are weight-space: no forward pass, no
perplexity, just 24 deltas against the base. M-C1 needed a GPU only because its *target* was
`log_damage`; F6's target is PLENUM's banked survival score `S`.

Design notes fixed before launch: folds hold out whole **units**, since each unit contributes three
faculty rows and a row-wise fold would train on the fine-tune it scores; the bootstrap resamples
units for the same reason; and `WORSE-THAN-MEAN` is a distinct outcome from `REFUTER-FIRED`,
because PLENUM's own law found all three of its predictors made held-out prediction actively worse,
and that is a different finding from adding nothing.

## 2026-08-18 — CO-F2 PARKED: the agreement-vs-pooling curve has no runs to pool

§6.3 freezes CO-F2's gate as: synthetic run-ensembles from the banked per-delta spectra, **pooling
m of 24**, envelope = the simulation's 95% band, REFUTER fires iff the real curve exits it on the
low side at ≥2 pool sizes. The arm is scoped "banked artifacts only".

**The object is CLEAVE's, not QUORUM's.** Item 76's 18.6%-at-r=20 traces to CLEAVE R1: three
independent measurements of the SPECTER/CARRY GGN operator on the *same* frozen PG1 — disjoint
operator-item draws × Lanczos seeds × Hutchinson seeds — agreeing on 18.6% of `U_sus` at r=20. A
"run" here is an independent operator estimate, not a fine-tune.

**Input census, verified rather than assumed.** QUORUM's banked artifacts carry `per_donor` census
values (energy / susceptibility / random / chance_floor at ranks 20, 50, 350, 679) and an
`aggregate` — no per-delta spectra and no agreement-vs-pool curve. Neither `quorum_arm0_merged` nor
`quorum_conf_a` contains any of `spectr`, `singular`, `agree`, `pool`, `sval`, or `suppress`. The
independent Q estimates live under `cleave_qcert_{a,b,c,d}`, each recording `repeats = 3`.

So the ceiling is **12 operator estimates across four differently-configured prefixes**, against a
gate that specifies pooling m of 24. Two disjoint pools cap at m ≤ 6 even if all twelve were
exchangeable, which across four configurations they are not established to be.

**Why this is a park and not a run at reduced m.** The refuter fires only if the real curve exits
the envelope on the low side *at ≥2 pool sizes*. With a short m-range and an envelope widened by
few draws, the gate approaches one that cannot fire — the "signals that cannot fail" failure the
program has already paid for once. Reporting a non-firing refuter from an instrument that could not
have fired would read as evidence for the contested-gradient account when it is evidence of
nothing.

**UNLOCK (costed, so the successor can price it).** Generate ≥24 independent Q estimates at a fixed
configuration — same items-draw protocol, distinct seeds — then the arm runs as frozen with no
further inputs. That is GPU work on the GGN operator, which item 76's "banked artifacts only"
scoping excludes by construction; F2 cannot be run *as scoped* and its scoping is the thing that
needs amending, not its gate. The per-delta spectra the simulation needs are computable in-job from
the frozen 24-delta manifest and are not a blocker.

Recorded per §6.4: park with an unlock, never improvise.

## 2026-08-18 — CO-F10 BANKED: M-9a's verticality cell runs; its ordering was spike-count

`results/copernicus_f10b`. M-9a recorded two cells COVERAGE-IMPOSSIBLE. One unlock is satisfied and
is run here; the other is not and is carried.

**The unlock was verified, not assumed.** §3 requires checking the re-census banks before computing
on them. "The files exist" is not the unlock condition — "the frames are the object M-9a needed"
is. The re-census banked both the `core32` frames and the derived spike-coordinate INDEX sets,
whose absence was M-9a's stated blocker, so the check recomputes the indices from each frame with
`mercator_recensus.spike_coords` and compares:

| | |
|---|---|
| frames checked | 46 |
| index sets reproduced **exactly** | **46 / 46** |
| max orthonormality error | 5.0e-15 |

**The result, and the correction that changes how to read it.** Cross-layer shared spike-coordinate
fraction on `q_proj`, per base, with the chance level for random sets of the *observed* per-layer
sizes:

| base | raw verticality | chance | **enrichment** | spikes/layer | defined pairs |
|---|---|---|---|---|---|
| mistralai/Mistral-7B-v0.3 | **0.544** | 0.0087 | 62× | 83.9 | 28/28 |
| google/gemma-7b | 0.497 | 0.0108 | **46×** | 68.6 | 45/45 |
| meta-llama/Llama-3.2-3B | 0.396 | 0.0045 | 89× | 33.1 | 45/45 |
| google/gemma-2b | 0.182 | 0.0025 | 71× | 14.6 | 36/36 |
| Qwen/Qwen2.5-3B | **0.167** | 0.0007 | **225×** | 2.4 | 15/36 |

**The raw ordering is almost exactly reversed by its own chance level.** Raw says Mistral ≫ Qwen;
enrichment says Qwen ≫ Mistral. The reason is in the last column but one: raw verticality tracks
spike COUNT monotonically across all five bases, because a base flagging 84 coordinates per layer
has vastly more opportunity to share than one flagging 2. Ordering bases by the raw statistic
orders them by how spiky they are and says nothing about universality.

**What the arm supports, and what it does not.** Every base sits **46–225× above its own chance
level**, so the shared-coordinate structure is real everywhere and by a wide margin — that is the
universality claim, and it survives. What is *not* supported is any ordering of bases: the raw
ordering is a spike-count artifact, and the enrichment ordering rests on ratios with very small
denominators. Qwen's 225× in particular comes from 2.4 spikes per layer with only 15 of 36 pairs
defined — 21 pairs had a layer with no spiky coordinate at all — and an enrichment ratio built on
sets that small is not something to rank on. **Verticality is universal in kind, unranked in
degree.**

Had this run without a chance level it would have shipped "Mistral is the most vertical base", which
is backwards, and the first run of this arm did produce exactly that table.

**Scope, disclosed:** the re-census banked `q_proj` only, at 8–10 sampled layers per base.

**The second cell stays COVERAGE-IMPOSSIBLE.** M-9a's published-outlier-index comparison needs
"the same re-census, PLUS a cite-verified index list from the source paper". The re-census half is
now satisfied; no cite-verified list exists in this repo. Not run rather than run-and-failed:
inventing the published indices would be a fabricated citation, not a result. The unlock is carried
forward verbatim.

## 2026-08-18 — CO-X2 preflight: a Llama-3.2-3B delta cloud, frozen after one degenerate build

`results/copernicus_x2m2`; manifest committed at `infra/pg/copernicus_llama_delta_manifest.json`,
sha256 `92a8e8b1869a9b374fbd6850691b8528101049ed217cfa12261edf3e529a75bf`. It loads through
`copernicus_a1_banks.load_manifest` unchanged, so the consuming arm verifies this cloud with the
machinery it already uses.

Built from two instruments validated earlier today rather than new selection rules: CO-F9's
lineage-scoped exhaustive enumeration (`base_model:finetune:`, not a capped name search) and
CO-X1a's safetensors-header key-and-shape validation.

**The first build was degenerate, and the rule that produced it was declared in advance.** Sorting
518 lineage-declared finetunes by repo id and taking the first 24 gave: 9/24 from one owner's
`llama32-3b-redo-{dpo,kto}_*` sweep, 3/24 from another's `subject{2,3,4}-test1`, 2/24 a third's
V1/V2 — **14 of 24 within-sweep siblings from three owners**. Sweep members share initialisation,
data and hyperparameters, so their deltas are near-duplicates. X2's row-Gram treatment asks what
structure is shared across *independent* fine-tunes; a consensus dominated by one lab's KTO sweep
answers a different question and inflates its own agreement.

A deterministic rule declared before seeing the data is necessary and evidently not sufficient. The
fix is a one-repo-per-owner cap, added as a **pre-freeze amendment to a CHARTER preflight** — no X2
measurement exists, so nothing is reinterpreted after the fact. Rebuilt cloud: **24 repos, 24
distinct owners**, spanning DPO, GRPO, math, multilingual, RAG, safety and creative-writing recipes.

Reject ledger over 156 candidates scanned of 518:

| reason | n |
|---|---|
| owner quota filled | 47 |
| adapter/LoRA repo | 46 |
| no readable safetensors metadata | 22 |
| **shape mismatch on exactly 1 key** | **11** |
| key set incomplete | 5 |
| shape mismatch on 193 keys | 1 |

**Two entries in that table are worth reading.** The single 193-key rejection
(`abdullah1101/MDCAT-Llama3.2-3B`) mismatches on `q_proj`/`k_proj`/`v_proj` — a genuinely different
attention geometry, correctly excluded. But all **11** single-key rejections are the same key:
`model.embed_tokens.weight`. Those are vocabulary resizes — fine-tunes that added special tokens —
and **their decoder matrices are intact**. X2 measures the decoder row-Gram, so those eleven deltas
would have been perfectly well-defined for it.

The strict rule is kept, and the over-rejection is disclosed rather than quietly fixed: a
fully-shape-matched roster guarantees every delta is defined without a per-key exemption, and the
candidate pool was nowhere near exhausted (24 filled from 156 scanned of 518). The cost is a mild
selection bias — vocab-resized repos skew instruction/chat-tuned — partly offset by the cloud
already containing ChatQA, RAG-Instruct, calme and creative-writer members. **UNLOCK for a
successor wanting a wider cloud: admit `embed_tokens`-only mismatches for decoder-scope arms.**

## 2026-08-18 — CO-F6 BANKED: WORSE-THAN-MEAN. The fourth predictor family fails the same way

`results/copernicus_f6b`. M-C1's eleven features recomputed on PLENUM's own 24 units (the rosters
were disjoint), paired against PLENUM's banked forced-choice survival score `S`, leave-one-UNIT-out
ridge against predict-the-mean.

| | |
|---|---|
| units / rows | 24 / 72 |
| MAE, M-C1 feature model | 0.12636 |
| MAE, predict-the-mean | **0.08491** |
| improvement | **−0.04145**, CI **[−0.0793, −0.0077]** (2000 unit-bootstrap draws) |

§6.3's rule is BEATS iff the improvement's CI excludes 0. It excludes 0 **on the negative side**, so
the recorded outcome is `WORSE-THAN-MEAN` — the branch kept distinct from `REFUTER-FIRED` precisely
because "actively hurts" is a different finding from "adds nothing". It is consistent across all
three faculties: vqa −0.046, ocr −0.037, caption −0.041.

**This replicates PLENUM's law rather than dissenting from it.** §4.1d found recipe membership
(ΔLOO −0.0043), ‖ΔW‖_LM (−0.859) and task similarity (−0.092) all *negative* — every predictor
making held-out prediction worse. M-C1's feature set was the strongest candidate left: it predicts
DAMAGE 1.6× better than no model on its own roster. Aimed at survival it lands in the same place as
the other three, and with a CI that excludes zero.

**Two mechanisms are on the table and this arm does not separate them.** Stated because the result
is easy to over-read as "weight-space geometry cannot predict survival":

1. **Over-parameterisation.** Eleven features on 24 units at ridge α=1.0 is a rich model for a small
   sample. The LOO is not interpolating (24 units > 12 parameters, asserted before fitting), but a
   negative ΔMAE is exactly what an over-fit model does out of sample.
2. **A concentrated outcome.** Survival `S` has mean 0.949 and sd 0.136 over the 72 cells, range
   [0.242, 1.000] — most faculties survive most fine-tunes. Predict-the-mean is a strong baseline
   against a concentrated outcome, and beating it requires signal in the tail, where the data are
   thinnest.

So the claim this arm supports is narrow and it is the claim §6.3 asked for: **M-C1's feature set,
at this ridge strength and on this roster, does not transfer from damage to survival.** It does not
establish that no weight-space feature could. A successor that wants the stronger claim needs
either a bigger unit roster or a feature set chosen for this outcome — and PLENUM's open U3
residual stays open.

**Power bound, unchanged from launch:** 24 units is the entire PG1 fine-tune family, so this is not
a sampling limit that more compute fixes. It is the population.

## 2026-08-18 — CO-X2 restructured after measuring its own download rate

The first full X2 run was launched on a g6e.2xlarge and streamed 6 of 24 Llama checkpoints in 1.2
hours. Then its throughput collapsed:

| window | net_rx rate |
|---|---|
| first ~50 min | ~17 MB/s |
| 05:02 → 05:04 | 3.1 MB/s |
| 05:04 → 05:14 | **1.4 MB/s** |

Heartbeats stayed fresh and CPU kept advancing (svdvals work), so this was throttling, not a wedge —
and the known Xet wedge was already guarded (`hf_setup` sets `HF_HUB_DISABLE_XET=1` and a 60 s
download timeout). At 1.4 MB/s the remaining 18 checkpoints are **~23 hours**, with an L40S idle
for essentially all of it. That is 15+ L40S-hours on one W-F arm, nearly all of it waiting on the
Hub, against a 120 L40S-h program ceiling.

**Killed and split.** `--stage stream` accumulates the Grams and per-delta spectra on an
r7i.2xlarge and writes them to S3; `--stage score` loads them on a GPU box for the avoidance, nulls
and adjudication; `--stage all` keeps the single-box path the smoke uses. The estimand does not
change — the tensors handed over are the ones the single-box path would have held in memory — and
the arithmetic is unchanged.

The handover through S3 is a place two runs could be silently crossed, so the stage carries the
manifest hash it was built from and the delta count it actually streamed; `score` refuses a stage
from a different cloud or one that did not finish, rather than scoring a partial cloud as if it
were the frozen 24.

Stream stage running at `results/copernicus_x2stream` (r7i.2xlarge, 1400-min budget). The score
stage is a short GPU job once it lands.

**The generalisable point.** The first design put a download-bound stage and a GPU-bound stage on
one machine because they are one arm. They are not one workload, and the measurement that showed it
was already being written to the heartbeat file every minute — the rate was there to read from the
first hour. Checking a job's own throughput against its budget is cheap and was not part of the
launch routine; it is now.

## 2026-08-18 — CO-B1 BANKED: the jackknife is void by its own positive control; the half-split carries it

`results/copernicus_b1` (measurement) + `results/copernicus_b1_score` (scoring). L17, gate_proj ×
up_proj row subspaces, 24-fine-tune cloud.

**First, how the run ended.** `copernicus_b1` exited **137** — SIGKILL — one draw from the end of
the descriptive subsample block. Not the OOM killer and not the EventBridge reaper: `run_job.sh`
wraps the job in `timeout --signal=KILL ${BUDGET}s`, and it hit its own 420-minute in-instance
budget. **Extending the reaper does not extend that timeout** — the reaper is the outer backstop,
`timeout` is the inner limit, and I extended the wrong one. Recorded because the mistake is easy to
repeat and cost nothing here only because the job saves incrementally.

Everything the frozen gate reads was already banked, so §6.5.8's design paid off exactly as
intended: the rule was re-applied from the artifact by a separate scorer rather than by burning
four more CPU-hours of 16384-wide eigendecompositions to recompute numbers already on disk.

### The three instruments, scored separately

**(i) jackknife influence — VOID-INSTRUMENT.** 24 folds, mean 0.19121, sd 0.00676, floor 0.16417;
observed folds span [0.18167, 0.21613], so no carrier fires. That reading is worth nothing, because
the arm's own positive control failed:

| | |
|---|---|
| planted carrier moves the LOO statistic by | **0.001005** |
| detection requires (4 jackknife SDs) | **0.027048** |
| **shortfall** | **26.9×** |

§6.3 says the planted carrier "must be caught by (i)". It was not, and not marginally — a carrier
planted *at the observed effect size* moves the statistic 27× less than the rule needs to see it.
So "no carriers" here is not evidence of no contamination; it is a detector reporting on something
it cannot detect. §6.3 anticipated this in its own parenthesis — *"three instruments, LOO alone is
underpowered at 1/24 mass"* — and this run puts a number on the anticipation.

**(iii) disjoint half-split — STRUCTURAL.** Two disjoint 12-repo consensuses at **0.08857** and
**0.09088** against a Haar upper edge of **0.002004** — clearing it by **44×**, from a 12-draw band
whose width is 1.6e-4. This instrument is independent of (i) by construction, and the independence
is what rescues the arm: **a single-repo carrier can sit in only one half**, so both halves clearing
the band rules out single-repo contamination without the jackknife's help.

**(ii) subsample-stability curve — NOT BANKED.** The budget kill landed inside it. It is a
descriptive row by §6.3's own label, so no verdict depends on it, and no partial curve is recovered
from the job log.

### Verdict: REFUTER-DID-NOT-FIRE-ON-(iii)-ALONE

The L17 agreement (full-24 mean cos² 0.19582, 98× the Haar upper edge) is **structural, not
single-repo contamination** — but that conclusion rests on the half-split alone, with the jackknife
recorded as void rather than as agreeing.

### The defect this scoring caught

`copernicus_b1.py` composes its verdict as

```python
rep["verdict"] = (REFUTER_FIRED if carriers else
                  (REFUTER_DID_NOT_FIRE if structural else AMBIGUOUS))
```

— which **never consults the positive control**. It records that control as its own gate row and
then ignores it. Had the job survived its budget by five more minutes it would have banked a clean
`REFUTER-DID-NOT-FIRE` while `b1_positive_control_catches_planted_carrier` read `False` in the same
artifact. This is the **CO-M4 defect class**: an implementation that does not match the frozen
letter, caught by re-applying the rule from the quantities rather than reading the verdict field.

The budget kill is therefore the second piece of luck in this arm's favour, and neither piece
should be needed. The generalisable rule: **a verdict that has a validity gate must consume it in
the same expression, not beside it.**

### D103 — CO-X2's stream met a fine-tune that did not write, and a guard inherited from PG1

The stream stage failed at model 7 of 24:

```
AssertionError: zero delta at ('down_proj', 0) in DevQuasar/llama3.2_3b_chat_brainstorm-v3.3.2
```

That repo leaves `down_proj` at layer 0 **bit-identical to the base**. This is a real property of
community fine-tunes — partial fine-tunes, frozen blocks, merges — and the guard that tripped was
inherited from the PG1 streaming loop, where it has never once been exercised, because all 24
official PaliGemma fine-tunes move every matrix. A cloud assembled from 24 independent owners does
not behave like one lab's release set, and this is the first place that difference bit.

**A zero delta is a datum, not a corrupt input.** Such a fine-tune has no direction to contribute in
that cell and cannot be unit-Frobenius normalised there, so it now leaves **that cell only**.
`n_terms` is counted **per cell** rather than globally — a single global divisor would normalise
some Grams by more deltas than actually wrote them — and every drop is recorded in a ledger, because
"how many of the 24 actually wrote here" is a fact about this cloud worth reporting rather than an
exception to swallow. The score stage re-checks each cell's term count against the spectra it
carries, so a stage whose ledger disagrees with its own contents fails loud.

Relaunched into a fresh prefix, `results/copernicus_x2stream2`.

### Two process notes from this session's failures, recorded because both are easy to repeat

1. **Extending an EventBridge reaper does not extend the in-instance timeout.** `run_job.sh` wraps
   the job in `timeout --signal=KILL ${BUDGET}s`; the reaper is the OUTER backstop. CO-B1 was
   killed by the inner limit at 420 minutes while I had extended only the outer one. Size
   `--budget-min` correctly at launch; there is no way to extend it afterwards.
2. **Do not run `scripts/copernicus_report.py` by hand after a session end.** It rewrites the
   completion report, which makes it newer than `HANDOFF.md` and trips the §A3 freshness gate at
   the next launch. I did this inside a routine roster check and the gate refused the next launch —
   correctly. The gate is doing its job; the habit was the defect.

## 2026-08-18 — CO-X2 measured ρ on Llama-3.2-3B and adjudicated nothing

Stream `results/copernicus_x2stream2` (24/24 deltas, 49 cells, 0 degenerate), score
`results/copernicus_x2score2`. Statistic and its legacy 0.8 label read at run time from
`mercator_b1_types.json`, sha256 `b661f47df3d4de88…`.

### The cloud wrote unevenly, and one member barely wrote at all

28 of 1176 (repo × cell) slots were **bit-identical to the base**, and every one of them belongs to
a single repo — `DevQuasar/llama3.2_3b_chat_brainstorm-v3.3.2` — across exactly
`{down_proj, gate_proj, o_proj, up_proj} × 7 layers`. That fine-tune modified **Q, K and V only**.
It is a real recipe, not a corrupt checkpoint, and it is the kind of member an official release set
never contains (journal D103). Those cells carry 23 contributors instead of 24, counted per cell.

### The numbers

| type | ρ (Llama) | N1 median | N2 median | N2 band | PG1 ρ |
|---|---|---|---|---|---|
| down_proj | +0.964 | +1.000 | +0.964 | [0.964, 0.964] | +0.977 |
| v_proj | +0.893 | +1.000 | +0.750 | [0.750, 0.750] | +0.948 |
| q_proj | +0.857 | +1.000 | +1.000 | [1.000, 1.000] | +0.441 |
| o_proj | +0.786 | +0.982 | +0.714 | [0.714, 0.750] | +0.577 |
| k_proj | +0.750 | +0.964 | +0.964 | [0.893, 0.964] | −0.162 |
| up_proj | +0.679 | +0.964 | +0.393 | [0.393, 0.393] | +0.457 |
| gate_proj | +0.321 | +1.000 | +0.429 | [0.429, 0.429] | −0.005 |

### VOID-INSTRUMENT, all seven types — and the reason is the statistic, not the cloud

**N1 is the finding.** With BOTH bases Haar-randomised per delta and only the spectra kept, ρ comes
back at **0.96–1.00 for every type**. The rank correlation between input-side and row-side avoidance
is therefore produced *in full* by shared spectra, with no basis relationship whatever. A raw ρ of
0.96 does not mean "the row side is the input spectrum re-read" — that value is what independent
random bases give. **Every observed ρ sits BELOW its own N1 median.**

**And N2 cannot adjudicate.** ρ is a Spearman over one point per layer, and this run sampled 7
layers. The avoidance ratio is fixed almost entirely by the spectrum, which every null draw holds
constant, so the null barely varies: **5 of 7 types returned the identical ρ in all 50 N2 draws**,
giving a 2.5–97.5 band of **zero width**; the other two took 2 distinct values. Against a zero-width
band a single rank swap flips the verdict between "escapes" and "follows".

The first scored run duly emitted seven directional tokens off those bands — *escapes the pull*,
*follows the pull*, *inside the null band*. They are not measurements and are **retracted before
banking**. Under the corrected rule, in which the verdict consumes band spread as a validity gate,
**all seven types are VOID-INSTRUMENT** and the arm ships descriptive only. This is DARWIN's
`twin_band_degenerate` arriving in a new arm, and the same lesson as CO-B1 one arm later: *a
validity condition must be consumed by the verdict expression, not recorded beside it.*

**More draws cannot fix this.** The null has no variance to sample — its ρ is deterministic given
the spectra. Only more POINTS can, by making Spearman's granularity fine enough for the small
basis-induced jitter to register.

**UNLOCK, costed.** Re-stream at all 28 Llama layers instead of 7, giving a 28-point Spearman per
type. Cost: one CPU stream (~10 h wall on r7i, download-bound) plus a ~1.5 h GPU score. **Memory is
the binding constraint, not time:** 28 layers × 7 types of Grams is ≈ 56 GB in fp64, so the stream
needs r7i.4xlarge (128 GB) — 16 vCPU, the whole Standard quota — rather than the 2xlarge used here.

**What survives without adjudication:** the ρ table above, N1's demonstration that the construction
pull is total, and the observation that every Llama type sits above its PG1 counterpart on raw ρ
while sitting below its own null. The §11 row for CO-X2 predicted "v_proj and down_proj are the only
types ≥ the same-object cut, gate_proj lowest in magnitude". At the legacy 0.8 cut **three** types
clear it (down_proj, v_proj, q_proj), so the first clause misses; gate_proj is indeed lowest, so the
second lands. Neither clause is adjudicated, and the prediction is recorded as **untested**, not as
half-right.

## 2026-08-19 — CO-X2 ADJUDICATED at 28 layers: the row side splits 3–4 against the construction pull

`results/copernicus_x2s28b` (stream, 24/24 deltas, 196 cells, 112 zero cells) +
`results/copernicus_x2score28c` (score). This supersedes the 7-layer pair, whose adjudication was
VOID on all seven types.

**The instrument fix worked, and it was the diagnosed cause.** At 7 layers the N2 nulls returned a
single value across all 50 draws. At 28 layers they take **7–39 distinct values** per type:

| type | ρ | N1 median | N2 median | N2 band | distinct | verdict |
|---|---|---|---|---|---|---|
| down_proj | +0.972 | +0.996 | +0.969 | [0.967, 0.971] | 9 | **follows the pull** |
| o_proj | +0.860 | +0.998 | +0.840 | [0.831, 0.850] | 25 | **follows the pull** |
| v_proj | +0.824 | +0.991 | +0.604 | [0.580, 0.618] | 39 | **follows the pull** |
| gate_proj | +0.821 | +0.999 | +0.857 | [0.854, 0.859] | 7 | **escapes the pull** |
| up_proj | +0.768 | +0.995 | +0.798 | [0.797, 0.804] | 12 | **escapes the pull** |
| k_proj | +0.686 | +0.992 | +0.944 | [0.940, 0.951] | 22 | **escapes the pull** |
| q_proj | +0.505 | +0.999 | +0.859 | [0.841, 0.869] | 20 | **escapes the pull** |

**Arm verdict: ADJUDICATED**, 7 of 7 types with a usable band, types never pooled (§6.3).
Re-derived by `scripts/copernicus_rederive.py --arm X2`, which recomputes each band's spread from
the raw draws rather than reading the recorded lo/hi: **agrees, 0 disagreements.**

**N1 remains the finding that reframes the statistic.** With both bases Haar-randomised and only the
spectra kept, ρ returns at **0.99–1.00 for every type**. The rank correlation between input-side and
row-side avoidance is produced almost entirely by shared spectra, with no basis relationship at all.
A raw ρ of 0.97 therefore does not mean "the row side is the input spectrum re-read" — that is what
independent random bases give. **Every observed ρ sits below its own N1 median**, so on the
both-bases null the real cloud shows *less* input↔row agreement than chance, in all seven types.

**N2 is what separates them, and it splits 3–4.** Keeping each delta's real right-singular basis and
randomising only the left, three types sit ABOVE their band — `down_proj`, `o_proj`, `v_proj` — and
four sit BELOW — `q_proj`, `k_proj`, `gate_proj`, `up_proj`. The margins are not symmetric:
`q_proj` escapes by −0.354 from its N2 median and `k_proj` by −0.258, while `down_proj` follows by
only +0.003. So the strongest statements this arm makes are the ESCAPES, not the follows.

**The legacy 0.8 label is unusable for 6 of 7 types**, which is why §6.3 demoted it: their N2 band
upper edge is itself ≥ 0.8, so the cut cannot discriminate against the null. Only `v_proj`'s band
([0.580, 0.618]) lies below it, and only that cell's legacy label is reportable.

### §11 prediction: MISS, on both readings

The frozen row (DISCOVERY, low-mid): *"v_proj and down_proj are the only types ≥ the same-object
cut, gate_proj lowest in magnitude."*

- **On the legacy cut (raw ρ ≥ 0.8):** four types clear it — down_proj, o_proj, v_proj, gate_proj —
  not two; and gate_proj (0.821) is not lowest, q_proj (0.505) is. Both clauses miss.
- **On the null-relative adjudication §6.3 actually mandates:** three types follow the pull —
  down_proj, o_proj, **and o_proj is the one the prediction did not name** — not two; and gate_proj
  is not the most extreme escaper either (q_proj is, by an order of magnitude in margin).

Recorded as a MISS rather than a partial hit. The interesting residue is `o_proj`: an attention
WRITER joining the two the prediction did name, while every reader type escapes. That is a
reader/writer split, and it was not predicted.

**Provenance note:** `results/copernicus_x2s28b`'s launch stamp reads `dirty=true` from a stray
untracked shell script left by a failed `sed -i`; the shipped `infra/` tree was clean. Recorded
rather than re-stamped away.

### CO-X2 addendum — four of the seven verdicts are hair-thin, and the tokens hide it

A verdict token says only "outside the band". It does not say by how much, and here the margins span
two orders of magnitude:

| type | ρ − N2 median | N2 band width | margin / width | verdict |
|---|---|---|---|---|
| q_proj | **−0.354** | 0.028 | ~13× | escapes |
| k_proj | **−0.259** | 0.011 | ~24× | escapes |
| v_proj | **+0.220** | 0.038 | ~6× | follows |
| gate_proj | −0.036 | 0.005 | ~7× | escapes |
| up_proj | −0.030 | 0.007 | ~4× | escapes |
| o_proj | +0.020 | 0.019 | ~1× | follows |
| down_proj | **+0.003** | 0.004 | **<1×** | follows |

`down_proj` clears its band by less than the band's own width, and `o_proj` by about one width —
from 50 draws of a null whose spread is itself small. Both are *technically* outside and both are
too thin to carry an interpretation. The robust statements are the three at the top:
**q_proj and k_proj escape the construction pull decisively, and v_proj follows it decisively.**

This matters for the reader/writer reading floated above. That reading leaned on `o_proj` joining
`down_proj` and `v_proj` as writers that follow — and `o_proj` and `down_proj` are exactly the two
thinnest cells in the table. **The reader/writer split is not supported at the resolution this arm
has**; what survives is that the two clearest *readers* (q_proj, k_proj) escape and the clearest
*writer* (v_proj) follows. Whether that generalises needs more draws on the marginal cells, not more
layers — the bands are non-degenerate now, they are simply narrow.

Recorded because the seven tokens read as seven equal findings, and three of them are not.

## 2026-08-19 — Director relay applied: items 96 / 97 / 101 / 102 + the X2 rider

Received via the user relay from the W-0 + W-F review
(`2026-08-18_copernicus_wf_review.md`, main worktree — **not** in this worktree's research dir,
which is why an earlier search here found nothing; the programs memory says "its research dir" and
that pointer is wrong). Two items are applied here; three are carried into the queue.

### APPLIED — item 101 (blocking): X1b must not run on 331 undeduped survivors

**Verified from the artifact before acting, not taken on relay.** `results/copernicus_x1a2`:
331 survivors, **126 distinct owners**, matching the review's figure exactly. The concentration is
severe:

| owner | repos |
|---|---|
| observabot | 41 |
| un1c0rnio | 25 |
| jccj | 19 |
| calvinh99 | 11 |
| satvikahuja | 9 |

The top three hold 85 of 331 (26%); the median owner holds 1. A census over that roster weights one
lab's sweep 41× against a typical contributor.

**This is my error, and it is the same one I had already found and fixed one arm earlier.** When
building the Llama cloud for CO-X2 I caught exactly this — 14 of 24 members were within-sweep
siblings from three owners — and imposed a one-repo-per-owner cap, journaling that "sweep members
share initialisation, data and hyperparameters, so their deltas are near-duplicates". I never went
back and applied the same reasoning to X1a's smolVLA census, which had already banked. Worse, my
handoff told the next session *"X1b is UNLOCKED — 331 shape-validated survivors"*, which is an
instruction to walk into the trap. The review flags that it has now been raised twice.

Ledger corrected: **X1b is BLOCKED**, not UNLOCKED, pending owner-dedup; X1a's row now carries the
owner count beside the survivor count, because 331 without 126 is the misleading half.

### APPLIED — item 96: the A2 ledger row carried a bare token it is not entitled to

The review's gravest finding, reconstructed from S3 and git at one thresholds hash:
`a2_score2` → **COVERAGE-IMPOSSIBLE**; commit `c6bfe7c2` two minutes later changes the
admissibility band construction (quantile-over-3-draws → range-widened-by-width, 3.16× wider);
`a2_score3` → **MECHANISM-CLEAN**; score4 banked. Under the frozen band `lr:8e-5` misses
admissibility by 0.26%, no ladder brackets, and the spec's own precedence returns
COVERAGE-IMPOSSIBLE. The commit message names the unrotated-arm rescue and never mentions the arm
that flipped the branch; no journal, result doc or report records a flip. **A post-unblind
scoring-rule change on the confirmatory primary.**

The ledger row said `MECHANISM-CLEAN` and nothing else. It now records **both readings** —
COVERAGE-IMPOSSIBLE under the frozen band, MECHANISM-CLEAN under the repaired band with the repair
disclosed post-hoc — which is what the no-rule-swap contract makes the verdict of record. The A2n
row is marked for promotion: `noise:1.7e-1`'s three seeds straddle hadamard's ppl at **zero
release**, an independent-dose refutation of the degradation confound currently sitting in rows
labelled "context that cannot be scored".

Recorded plainly: the band was repaired post-hoc where repair rescued the primary, and held rigid
at a 0.0013 miss where relaxing would have completed the noise ladder. Neither is wrong alone;
together they are the pattern the rule exists to prevent.

### CARRIED — items 97, 102, and the X2 rider

- **97** — profile-matched-null CPU job over B2 / B4 / B1(iii) / F10. Machinery is in-tree:
  `conserved_core_probes.energy_matched_subspace`, verified two-directional. Bears directly on
  CO-X2's N1 result: a spectrum-matched null reproduced ρ ≈ 1.0 with no basis relationship, so
  every bottom-band claim in those four arms needs its magnitude-matched null beside Haar.
- **102** — the process pack: report discovery by convention; re-derive from raw; auto-superseded
  artifacts; frozen-token enforcement; `stamp.py` fix; expectations + gates + register mandatory per
  verdict-bearing job; scoring-construction changes auto-bank BOTH readings. That last clause would
  have caught item 96 mechanically.
- **X2 rider (cheap, score-stage only)** — more N2 draws on the four marginal cells
  (`down_proj`, `o_proj`, `gate_proj`, `up_proj`), whose margins are ~1× their band width. The
  28-layer stage at `results/copernicus_x2s28b` is banked, so this needs no re-stream: raise the
  draw count and re-run `--stage score`. Independently reached in this journal's own margin
  addendum — the bands are non-degenerate now, just narrow.
