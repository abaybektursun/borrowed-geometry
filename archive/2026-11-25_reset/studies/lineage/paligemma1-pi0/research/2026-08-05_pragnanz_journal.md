# PRAGNANZ — execution journal (live; append-only)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Spec: `2026-08-05_pragnanz_program_spec.md` (executor authoritative copy, this directory).
Executor: Claude (Fable 5), autonomous per §0.1. `claimed-by: pragnanz-executor-fable-2026-08-05`
for every question in this program.

---

## 2026-08-05 · FREEZE BLOCK

### Mechanics
- Worktree `../ntm-frozen-gemma-pragnanz`, branch `science/pragnanz`.
- **FR-1 (branch base):** the spec says "from current `main`", but the reuse ledger requires the
  GESTALT code (`gestalt_{splat,corr,field}.py`, atlases hooks), which lives only on
  `science/gestalt`. Resolution: branch from `science/gestalt` (`4017f6a9`) + merge current
  `main` (`c1acca6d`, the ERLANGEN PR#108 merge) — the branch contains BOTH programs. Mechanical,
  disclosed.
- **Spec sha-compare (governance): PASS** — executor ≡ director copy, sha256
  `2b0ef3e5db2872be6b03e14d6c30acc11d0a70e37793d18f19f82c9a79c53948`.
- `.pgvenv` symlinked. S3 access verified this session (`AWS_PROFILE=fuelos`, GESTALT closeout).

### Consume-at-freeze verdicts (from artifacts, not memory)
- **(a) The §0.2 BRANCH IS RESOLVED IN WRITING, pre-compute:** per
  `2026-08-04_erlangen_result.md` (lines 112–141, merged from main): the repelled signal lives
  in the healthy **q_proj** half — gradient ratio **16.25** [0.001, 25.56] in, displacement
  **0.201** [0.080, 0.280] out; `k_proj` is an MQA numerical kernel (0.906 [0.395, 3.12],
  "contributed no signal"; the pooled 9.01× retired as a mixture statistic).
  → **Wing M proceeds IN FULL, q_proj-scoped throughout. M4/M5 are LIVE.**
  Honest tail carried: q_proj's gradient ratio has a wide lower tail (p5 ≈ 0.001) — per-matrix
  heterogeneity is real and M1's per-matrix seeds must respect it.
- **(b) CORE-PROVENANCE:** its §5 record governs; verdict (core INHERITED; C6b gemma-2b
  ablation +4.509 ppl vs +0.086 random, 52.6×) consumed as interpretation context; no
  CORE-PROVENANCE leg re-run.
- **(c) DOME claim-level read (M2 comparator):** REQUIRED at freeze — performed next and
  appended below before any M2 code is written; P6 reproduction gates it.

### Inherited execution lessons (GESTALT ops, binding here)
D7 `os._exit(0)` after final bank in every GPU job · lean GPU memory paths (CPU-resident banks,
subsample-only on device) · pipeline disk budget ~25 GB/unit or interleaved cleanup (D22) ·
`--args="--flag"` equals-form for lone flags · Monitor-tool watches (bash watchers get reaped) ·
bounded capacity-retry loops incl. g6e.{2,4,8}xlarge pools · per-point (never |LL|-relative) EM
gates, PCA-space Lloyd init (D10–D16) · N1: print every null's width before use (five-program
lesson, now a spec-named preflight).

### Coverage enumeration (every probe family × unit)
| wing | cell | status at freeze |
|---|---|---|
| R-ladder | PG1 × site(s per GESTALT validity) × rungs r0–r3 × K_D + half-K sensitivity | pending (MDE = PG1, one site) |
| R-ladder | ft-max × same | pending |
| R-ladder | π0 rung cells | **impossible** (no behavior to kill) — enumerated |
| R-corroboration | crosscoder co-occurrence shuffle, sign agreement | pending |
| R-restore | π0-reshell transport vs {none, matched-random} × battery + Δ_perception | pending (registered prediction: NULL; P7 treble-check any revival) |
| M1 | mean²/variance in-core vs matched-random, q_proj scope | pending (banked grads; else one 500-step instrumented run/destination) |
| M2 | DOME centered-cov top-eigenspace vs core, principal angles vs rotation null | pending (post claim-level read + P6) |
| M3 | deadlocked fraction of total gradient energy (census) | pending |
| M4 | 4 arms × 2 seeds steps-to-criterion (baseline / core-proj / rank-matched random / DOME-online) | pending (LIVE per branch; P4 anchor first) |
| M5 | LoRA {⊥, random, ∈} × 2 seeds | pending (cut order ahead of M4 density) |
| rider | deadlock-boundary probe | conditional (budget); census |

### Site-validity note binding the R-ladder (from the GESTALT post-critic result)
L14 has NO range under splat-family replacement (the whole family floors) — the R-ladder there
would be uninterpretable; L9 is the range-valid site for PG1 behavioral readouts. The MDE runs
at **L9, K_D=32, r=2** (GESTALT's frozen winners) + the half-K sensitivity rung (K=16).
ft-max's atlases exist at both sites (GESTALT Arm D banks).

### Registered priors (pre-unblind)
- Wing R: **weak lean H_arrangement-read** (from GESTALT's correlation; stated as weak).
- R-restore: **registered NULL** (walls moved too).
- Wing M: abstained on H_mean-cancel and H_same-object; H_filter-pays gated on the random arm.

### DOME claim-level read (consume-at-freeze item (c); arXiv 2507.03545 v2, read 2026-08-05)
"DOME: Improving Signal-to-Noise in Stochastic Gradient Descent via Sharp-Direction Subspace
Filtering" (Nicolas, Maouche, Ben Mokhtar, Coates). Claim-level extraction for M2/M4:
- **Estimator (Eq. 5)**: Σ_t = E[(∇ℓ−∇L)(∇ℓ−∇L)ᵀ] — centered vs the population gradient;
  practically H_t = [g_{t,j} − μ_t]_j (per-sample minus BATCH MEAN). Note: for cross-entropy the
  UNcentered covariance coincides with the Gauss-Newton component (their Eq. 7) — centering is
  the load-bearing choice.
- **Online eigenspace (Alg. 1–2)**: streaming randomized power method — Y′ = (1/B)H(HᵀU_{t−1});
  Y = ((t−1)/t)U_{t−1}Λ_{t−1} + (1/t)(1/B)Y′; QR(Y) → U_t; Λ_t from column norms; every-iter.
- **Rank guidance**: k = C² (class count squared); spectrum shows ~C large outliers + a C²-order
  tail (their Fig. 5).
- **Filter (Eq. 11)**: g̃_t = (I − U_tU_tᵀ)g_t applied to the batch-mean gradient BEFORE the
  optimizer state update.
- **P6 anchor (small synthetic realization of their Fig. 1/5 behavior)**: the estimator recovers
  a planted C-class covariance structure (outlier count ≈ C), the nuisance-fraction metric
  ‖UUᵀg_i‖/‖g_i‖ is high in-plant and ≈ rotation-null out-of-plant, and filtering preserves the
  planted mean-gradient direction. Tagged **predicted-by** for the estimator mechanics quoted
  above; everything about OUR core vs their subspace is a measurement, not a citation claim.

Open: reuse-surface recon (gradient logs, sav_cell, crosscoder banks) → NEW modules → offline
gate → MDE.

## 2026-08-05 · core implemented; gate run 1 → PZ-D1; M1 population settled

Recon: `sav_cell.py` present ✓; ERLANGEN core basis banked per destination
(`erlangen_core_basis.npz` on S3 — the M1/M2/M4 projector source) ✓; the banked erlangen_m JSONs
carry cell summaries, NOT per-batch gradient vectors → **M1 uses the spec's priced fallback:
one instrumented 500-step run per destination**.

`pragnanz_core.py` + offline gate committed. Gate run 1: ladder PASS (P2 bit-exact; the r2−r1
known event: r0 1.00 / r1 1.00 / r2 0.50 / r3 0.48), transport PASS, projector PASS — DOME
check failed with the estimate INSIDE the Haar null.
| id | defect | caught by | class | fix |
|---|---|---|---|---|
| PZ-D1 | the P6 plant demanded recovery of a C-dim scatter that is rank **C−1** (centered balanced-class scatter zeroes the within-span mean direction — eigenvalues 9/4×3 + 0) | gate run 1 + local numpy mirror (paper-form update recovers 0.99996 vs null 0.128 under the corrected criterion) | known-event mis-plant (GESTALT D2/D6 class) | criterion targets the true C−1 eigenspace; estimator keeps k=C |
Gate v2 (`results/pragnanz_offline2`) in flight.

---

## 2026-08-05 · gate v3 GREEN; ladder smoke GREEN (instrument has RANGE); full MDE dispatched

Gate v3 (`pragnanz_offline3`) exit=0 — all five families (ladder/transport/projector/DOME/
mean-cancel). PZ-D2 folded (filter test vector drawn in the removable space; threshold 0.90
with the junk-dim rationale, mirror 0.954). Ladder smoke (`pragnanz_ladder_smoke`) exit=0:
**P2-live bit-exact on real weights**; ppl 6.2e-08; **P1 NOT void on either unit** — r1 0.458
(pg1) / 0.583 (ft-max) vs r3 floor 0.375 / 0.333 at chance 0.25, 0 unscorable — the
forced-choice primary has the range GESTALT's generation readout lacked at swap-scale.
Full MDE `results/pragnanz_ladder` in flight (800 confirmation-half items, K∈{32,16}, 2 ladder
seeds, both units). Pre-unblind reminder: the frozen contrast is Δ(r2−r1) per unit,
item-paired; weak lean H_arrangement-read registered at freeze.

## 2026-08-05 · R-ladder COMPLETE; pre-p micro-rule frozen BEFORE any bootstrap

Full ladder banked (`results/pragnanz_ladder`, items sha 4d4ba5b5, 0 unscorable anywhere;
P2-live bit-exact; all four P1 gates NOT-void — thin at K=32: pg1 0.398 vs 0.376, ft-max 0.391
vs 0.369, margins ≈0.022 just above the 0.02 gate; healthier at K=16).
**Micro-rule frozen NOW, before any p is computed:** the F-read member per unit =
one-sided item-paired bootstrap p for (r1 − r2) > 0 (the registered H_arrangement-read
direction), at the PRIMARY K=32, taken as the MAX over the 4 ladder-seed pairings (worst
pairing — the GESTALT seed-stability rule); K=16 is the sensitivity rung, reported beside,
never pooled. r0−r1 (the resample family's cost) reported as a descriptive beside the member.

## 2026-08-05 · WING R UNBLIND (Q1) — the frozen rule applied once

Computed from `results/pragnanz_ladder/out/ladder_banks.json` under the pre-frozen micro-rule
(one-sided item-paired bootstrap, r1−r2>0, worst of 4 seed pairings, K=32 primary):
- **PG1 @K32: member p = 0.4218** (diffs +0.005..+0.018, all CIs straddle 0) — FAIL.
- **ft-max @K32: member p = 0.5004** (one pairing 0.042; worst pairing d = 0.0000) — FAIL.
- → the registered kill condition for H_arrangement-read fires verbatim on BOTH units:
  **H_directions-suffice at the fitted K=32**. The registered weak lean loses; reported plainly.
- **Sensitivity K=16**: ft-max ALL FOUR pairings significant (d +0.059..+0.076, worst p 0.0022);
  pg1 mixed (one pairing 0.0004, worst 0.58 — seed-unstable). A real K-DEPENDENCE: coarse-grain
  arrangement carries readable content on the behavior-preserving fine-tune; never pooled into
  the primary member.
- **Scope binding every reading**: r1 ≈ 0.39–0.45 vs r0 0.75–0.82 — the resample family
  destroys most behavior before the contrast (P1 margins ≈0.022 at K=32); Δ is measured on the
  above-floor sliver and claims are scoped there.
Remaining: crosscoder corroboration + R-restore ∥ M1–M5 → aggregate (formal p's recomputed
in-job from banks) → critic.

## 2026-08-05 · M1 smoke GREEN; instrument previews (smoke-scale, NOT interpreted)

M1/M2/M3 smoke (`pragnanz_m1_smoke`, 20 steps) exit=0: r_core=32, 18 q_proj matrices, 3 DOME
estimators, losses training normally. Smoke-scale previews banked for the record ONLY (no
verdict weight): M3 deadlocked fraction ≈ 0.0075 (a tiny-ceiling regime if it holds — the spec
pre-registers that M4/M5 proceed anyway and the result doc leads with the ceiling); layer-0
ratio-of-ratios ≈ 1.0 (no deadlock signature at THAT matrix); M2 DOME-vs-core fractions
0.44–0.52 vs rotation null ≈0.125 (a same-object-flavored overlap — full-run confirmatory test
pending). Full 500-step runs (textvqa + cococap) launching via bounded retry.

**PZ-FR (corroboration instrument pivot, disclosed):** TESSERA banked crosscoder METRICS only —
no dictionaries. The registered crosscoder corroborant is unavailable; realization pivots to
the house single-stream BSF featurizer (`grain_bsf`, offline-gated in GRAIN) trained on the
same banked PG1 L9 discovery harvest. The corroboration cell's own H-table already prices
instrument-dependence ("disagreement → instrument-dependence reported, no pooled claim").
**R-restore realization:** runs at L9 with the GESTALT correspondence map DISCLOSED as
void-banded (the only band-valid site has no behavioral range); registered NULL unchanged;
any revival still hits P7 treble-check + the void-band caveat.

## 2026-08-05 — PZ-D3: diff bank lacks the assignment; recomputed in-job (R2 smoke crash)

R2 smoke (`results/pragnanz_r2_smoke`, exit=1): Phase A (corroboration) ran — P-live
identity-shuf ≡ rt bit-exact, evals executed (800-step smoke SAE is expectedly poor,
FVU 0.978; not interpreted). Phase B crashed: `assert rows_map is not None` — the GESTALT
diff banked `labels`/`matched_costs` per seed-pair but **not** `assign_rows`/`assign_cols`.

**Fix (PZ-D3):** the correspondence is recomputed in-job from the banked site-9 atlases under
the frozen FR-6 sequence copied verbatim from `gestalt_diff.py:88-128` (split-half band →
raw-Hungarian chance exclusion → tau_chance percentile → CAPPED assignment), then inverted to
σ: pi0-comp → pg1-comp. Deterministic, artifact-derived — no new rule.

**Mirror (laptop, real banked npz, `pzd3_mirror.py`):** band width 3.23e6 (non-zero),
tau_move 922417.1, tau_chance 3190.7 → `void_banded=True` — **reproduces GESTALT's site-9
disclosure exactly** (chance below the self-match band; band ordering fails). σ is a valid
permutation, bit-identical across passes. Restore proceeds with the map DISCLOSED as
void-banded; registered NULL prediction unchanged; revival would hit P7 + the caveat.
Re-smoking (`pragnanz_r2_smoke2`) — the TransportHook GPU forward is still unexercised.

## 2026-08-05 — M4 freeze block (BEFORE dispatch; no M4 data exists)

**Instrument.** `pragnanz_m4.py`: the SAV PG1 r512 confirmation cell reproduced verbatim
(`sav_cell.py` path: PG1 decoder → Gemma-1 swap-back shell, adapters r=512 α=r on all decoder
linears, MMLU aux-train n=16000, frozen recipe from `sav_controls_a2` lr=1e-5/ep=3/b=8/w=0.03
→ 6000 steps), plus a gradient-space intervention on the **18 q_proj adapter B-factors only**
(IN axis; B init = 0 ⇒ every projected step keeps rowspace(B) — the adapter's effective
read-directions — exactly out of the subspace). `relearn.train_adapter_qa` gains two optional
hooks (`grad_hook` pre-step, `step_hook` post-step), default None — all prior callers unchanged.

**Arms** (× seeds 1337, 1338 — banked anchors exist for both): baseline · core (ERLANGEN
consensus basis, r_core=32/matrix) · random (rank-matched Haar, per-matrix seeds, seed0
20260806 — the FULCRUM control) · dome (online filter, k=16=C² for 4-choice, update-then-filter,
samples = the 4 micro-batch grad deltas per step, same 18 B-factors).
**Basis provenance:** `results/erlangen_m_textvqa/out/erlangen_core_basis.npz` — verified
destination-independent (ETag `eb1f78a697215caa8f2ea4796dbd8c1f-2` identical across
erlangen_m_textvqa and erlangen_m_cococap; one consensus artifact).

**Trajectory readout:** S_text on the deterministic 1/8 confirmation sub-bucket
(`int(h,16) % 16 == 1`, ~932 items) every 250 steps; masks from the frozen controls by the
same hash rule. Endpoint: FULL confirmation split (7453 items) + wikitext ppl (collateral).

**Frozen criterion + decision rules (pre-registered here):**
- S*_lo (PRIMARY) = 0.9 × min over the three banked seeds' final S_recover; S*_hi
  (sensitivity) = 0.9 × mean. Numbers recomputed in the aggregate job from the banked cell
  JSONs (`sav_cellsE_PG1/out/PG1_n16000_s{1337,1338,1339}_confirmation/`), never transcribed.
- steps-to-criterion = first eval step with S_traj ≥ S*; savings = steps(baseline) −
  steps(arm), per seed. **Claim rule (spec §6): core savings must exceed the random arm's**,
  at endpoint S not worse than baseline beyond the item-paired bootstrap CI, and ppl within
  the banked three-seed spread.
- VOID branches (two-sided, per the one-sided-thresholds lesson): (a) baseline fails to cross
  S*_lo at either seed → M4 VOID (harness drift; P4 adjudicates); (b) ALL arms cross at the
  first eval (step ≤ 250) → resolution-VOID (floor saturated; curves reported, no verdict);
  (c) an arm never crossing at 6000 steps → censored at 6000, reported (intercurrent, spec §2).
- P4 anchor: baseline endpoint S within the banked same-seed boot CI (in-job, mechanical).
- P5 projector sanity in-job pre-training: in-span synthetic update removed to ≤1e-4 rel;
  out-of-span update altered ≤1e-4 rel; runs for core AND random bases.

Order (spec: "M4 (P4 first)"): smokes (core + dome arms — max hook coverage) → baseline both
seeds (P4 adjudicates) → remaining 6 runs. DOME_K=16 vs M2's 32 disclosed (C differs).

## 2026-08-05 — M5 freeze block (BEFORE dispatch; no M5 data exists)

Same scaffold, recipe, trajectory readout, criterion, and VOID branches as the M4 freeze
block. Arms (× seeds 1337, 1338), all rank-matched at 32 dims on the q_proj B-factors,
`mode='into'` (B init = 0 ⇒ B lives exactly inside the placed subspace):
- `m5_incore` — span(consensus core); `m5_rand` — Haar 32-dim (per-matrix seeds, seed0
  20260807); `m5_perp` — Haar 32-dim drawn inside the core's complement (seed0 20260808;
  in-job assert max |core^T Q_perp| ≤ 1e-5 per matrix).
**Registered prediction (H_deadlock/placement):** steps-to-criterion ordering
m5_perp ≤ m5_rand < m5_incore; NULL = no ordering beyond seed noise. Estimand caution folded
from the spec: STENCIL/GATE3 found no *capability* advantage for subspace-placed adapters —
the claim here is *efficiency* (steps-to-criterion), a different estimand.
Note: a rank-32 constraint on q_proj may slow ALL M5 arms vs the M4 arms — M5 is ordered
WITHIN itself only; no cross-wing comparison (different effective rank).
`GradProjector` gains `mode='into'` (`project_into_grad`); default 'out' unchanged.

## 2026-08-05 — Wing-R completion UNBLIND (results/pragnanz_r2, exit=0, 27 min)

Instrument health: full 8000-step BSF is GOOD — FVU 0.0291, mean_block_l0 95.7 (k_blk 96),
dead fracs ~1e-4 (the smoke's FVU 0.978 was the 800-step artifact, as expected). P-live
identity-shuf ≡ rt bit-exact. Per-item banks in `out/r2_banks.json` (800 corroboration /
400 restore items, 0 NaN); metrics.json holds cell aggregates.

**Corroboration (BSF, pg1, 800 conf items):** rt = 0.7375 (≈ the ladder's r0 0.749 — the
codec is near-transparent); per-feature shuffle s0 = 0.3975, s1 = 0.4188 (Δ ≈ −0.33).
Under the BSF instrument, destroying per-token feature co-occurrence collapses forced-choice
toward the ladder's r1 level. The splat ladder's Δ(r2−r1) at K=32 was NULL for pg1.
**Frozen branch applies mechanically: the two instruments DISAGREE → instrument-dependence
is the reported outcome; NO pooled arrangement claim.** (The two "arrangement" objects
differ: component-assignment permutation vs feature-coactivation shuffle — stated, not
reconciled post-hoc. Formal sign test + BH lands in the aggregate.)

**Restore (pi0-reshell, 400 conf items):** none = 0.3150, transport = 0.2275,
randtrans = {0.2450, 0.2400}. No revival — transport sits BELOW baseline and at-or-below
the random-direction arm. **The registered NULL stands; P7 not triggered.** Consistent with
the disclosed void-banded site-9 map (chance below the self-match band): the correspondence
carries no usable structure to transport. Wing R is COMPLETE (ladder + corroboration +
restore all banked).

## 2026-08-05 — Wing-M M1–M3 UNBLIND (pragnanz_m1_{textvqa,cococap}, both exit=0)

Census numbers from the frozen instrumented run (500 steps, r512 recipe, 18 q_proj matrices,
3 matched-random bases/matrix, 5 segments; formal family tests land in the aggregate).

**M1 — H_mean-cancel: the prediction LANDED ELSEWHERE.** Registered: in-core
mean-cancellation ratio ≪ matched-random (ratio-of-ratios ≪ 1). Observed: RoR median 1.161
(textvqa; IQR [1.115, 1.245]) and 1.320 (cococap; IQR [1.256, 1.405]); 0/18 matrices below
0.5 on either destination; minima 0.877/1.003. The in-core component's step-mean is slightly
MORE persistent than matched-random, not less. Mean-cancellation does not explain the
deadlock. (Absolute ratios are small everywhere — core median 5.5e-3/1.1e-2, random
4.2e-3/7.5e-3: per-step gradients are noise-dominated in every 32-dim subspace probed;
the discriminative statistic is the RoR.)

**M2 — H_same-object: strongly same-object-flavored.** DOME top-32 nuisance eigenvectors'
in-core fractions: λ-weighted 0.513/0.530/0.684 (textvqa L5/L14/L9) and 0.535/0.562/0.721
(cococap), every single eigenvector at every layer on both destinations above 3× the
sampled-null band [0.1244, 0.1258] (n=24; matches r_core/d = 32/2048 = 0.125). The DOME
nuisance subspace and the inherited core substantially overlap, strongest at L9.

**M3 — the ceiling census that prices everything: TINY.** In-core q_proj gradient energy /
total all-matrix gradient energy ≈ 0.0078 (textvqa) / 0.0080 (cococap), stable across all 5
segments. **The M4 savings ceiling is ~0.8%** — the §0.2 "1% → method-paper" branch is live;
M4/M5 proceed per spec, and the result doc leads with the ceiling.

## 2026-08-05 — Pre-aggregate micro-rule amendments (frozen BEFORE any member p is computed)

Disclosure: cell-level AGGREGATES (accs, census ratios) for R2 and M1–M3 have been seen;
no member p, bootstrap, or family decision has been computed. The rules below are chosen
mechanically parallel to the already-frozen conventions (registered directions, worst-of-seeds,
no pooling without sign agreement) and bind the aggregate job verbatim.

**F-read (m disclosed below):**
1. Δ(r2−r1) PG1 @K32 — the frozen ladder micro-rule; the aggregate REPRODUCES the journaled
   0.4218 (gate: |Δp| ≤ 0.02 bootstrap-MC tolerance; mismatch → halt-investigate).
2. Δ(r2−r1) ft-max @K32 — same; journaled 0.5004.
3. BSF corroboration — one-sided item-paired bootstrap p for (rt − shuf) > 0 on the 800
   confirmation items; member p = MAX over the 2 shuffle seeds.
4. restore-vs-random — one-sided item-paired bootstrap p for (transport − randtrans) > 0 on
   the 400 items; member p = MAX over the 2 rand seeds. Registered-NULL member.

**F-deadlock:**
1. H_mean-cancel — per destination, one-sided exact binomial sign test over the 18 matrices
   for #{core_ratio < mean(rand ratios)} vs 0.5 (registered direction RoR < 1); member
   p = MAX over the two destinations.
2. H_same-object — at the pre-registered program site L9: λ-weighted mean in-core fraction vs
   the 24 banked null draws, p = (1 + #{null ≥ obs}) / 25 (min attainable 0.04 < q — has
   range); member p = MAX over the two destinations.
3. M4 savings-beyond-random and 4. M5 ordering — CATEGORICAL claim rules as frozen in their
   blocks (2 seeds; steps-to-criterion has no item pairing, no p exists). Reported beside the
   family; **BH runs over the p-valued members only, m = 2 per family, disclosed.**
   Collateral reading fixed: "ppl within the banked spread" binds one-sided — arm ppl ≤ max of
   the three banked seeds' ppl (a lower ppl passes; not-worse is the estimand).

Bootstrap everywhere: n_boot = 10000, seed 20260805, item-paired resampling,
p = (1 + #{boot_mean ≤ 0}) / (n_boot + 1). BH q = 0.05 within family.

**Amendment clarification (still pre-p):** "m = 2 per family" above was imprecise — the rule
is *BH over the p-valued members of each family*: F-read m = 4 (all four members are
p-valued), F-deadlock m = 2 (the two categorical rules sit beside). Also noted mechanically
BEFORE computation: the same-object member's banked null has 24 draws, flooring its p at
1/25 = 0.04, which cannot clear the m=2 BH k=1 threshold (0.025) — the confirmatory member
is instrument-resolution-limited whatever the effect size; the census stands beside it.

## 2026-08-05 — P4 anchor GREEN both seeds; M4/M5 fan-out dispatched

Baselines reproduce the banked SAV cells to FULL precision (s1337: S 0.8681972789…,
ppl 101.97; s1338: S 0.9166666667…, ppl 87.94 — identical to the banked values digit-for-
digit; the train+eval path is deterministic on this hardware, so same-seed arm contrasts are
pure treatment effects). Criterion range verified: S*_lo crossings at step 750 (s1337) /
1500 (s1338), S*_hi at 1250/1500 — both VOID branches clear. Dome2 smoke green at parity
cost (532s vs core 550s) after the device-resident estimator fix. Dispatching 4 server-side
pipelines (NEVER-MISS pattern): m4arms_s{1337,1338} = {core, random, dome},
m5arms_s{1337,1338} = {incore, perp, rand}; ~1.4 h/run.

## 2026-08-06 — AGGREGATE (results/pragnanz_aggregate, exit=0): the frozen SAP applied once

**F-read (m=4, BH q=0.05):** ladder PG1 p=0.4237 / ft-max p=0.5118 (both REPRODUCE the
journaled unblind within the 0.02 MC gate) — H_directions-suffice at K=32 stands ·
**bsf_corroboration p=0.0001 → BH-significant** · restore_vs_random p=0.7426 (registered
NULL stands). Grid row 2 verdict: **instrument-DEPENDENT** — the BSF co-occurrence effect is
large and real while the splat-ladder contrast is null; the frozen no-pooling branch holds.

**F-deadlock (m=2):** mean_cancel_sign p=1.0 (registered direction ABSENT — H_mean-cancel
dead; mechanism-open) · same_object_L9 p=0.04 at the 24-draw resolution floor, cannot clear
the BH k=1 threshold 0.025 (disclosed pre-computation); the census (every eigenvector 3–6×
null, both destinations) stands beside as descriptive.

**M4 (categorical, frozen rule):** no VOID fired. Savings at S*_lo: core {0, +250} steps,
random {0, 0}, dome {0, 0}. core-beats-random on both seeds = FALSE → **CLAIM: False — the
core filter does not pay beyond the FULCRUM random arm** (the 0.8% M3 ceiling priced this).
Notable asymmetry banked for the result doc: the core arm kept clean collateral (endpoint
not-worse + ppl within spread on BOTH seeds) while the rank-matched random arm violated ppl
on both seeds and endpoint on one — core-projection is SAFE but not FASTER.

**M5 (categorical):** s1337 ordering incore 750 < rand 1000 < perp 1250 (OPPOSITE of
registered); s1338 perp 1000 < rand 1500 = incore 1500 (partial). Seed-unstable both ways →
**CLAIM: False — no placement ordering beyond seed noise.**

## 2026-08-06 — CRITIC FOLD (different-model audit: 28 findings, 2 FATAL; all folded)

The critic reproduced every number from the artifacts. Dispositions (verdict-changing first):

**#1 FATAL (folded — row 2 FLIPS).** The frozen corroboration criterion was SIGN AGREEMENT;
every matched pairing is ≥ 0 (ladder: all 8 K32 pairings +, all matched-seed K16 pairings +;
BSF: +0.34/+0.32). The disagreement branch NEVER FIRED. My Wing-R entry ("the two instruments
DISAGREE") substituted non-significance for sign disagreement AFTER unblinding — a
post-unblind rule reinterpretation, the exact house failure mode. **SUPERSEDED, labeled:** the
Wing-R completion entry's "instrument-DEPENDENT / no pooled claim" reading is retracted; the
frozen output is "signs agree on both instruments and every matched pairing."
**#2 FATAL (folded — row 1 → VOID).** The K=32 primary member has ≤26%/29% max one-sided
power (above-floor range 0.022 ≈ 1 paired SE): a null without range, the §0.1 disqualifier.
Row 1 verdict becomes **VOID at K=32 (no range)**; the only ranged rung is K=16 (ft-max all-4
significant).
**#3 MAJOR (disclosed).** P1 passes by 3–4 item flips under mean-of-seeds and VOIDS under
worst-of-seeds — convention inconsistency disclosed in the result doc; not re-adjudicated
post-hoc.
**#4 MAJOR (remediated).** P3 was never implemented → **PZ-D4**; the shuffle-operator plant
test now runs in `pragnanz_r2 --followup` (in flight).
**#5 MAJOR (remediated).** The shuf arm confounds co-occurrence destruction with
cross-candidate mixing; the joint-permutation control (co-occurrence-preserving) is in the
same follow-up job.
**#6 MAJOR (folded — row 7 → no-resolution).** All 14 crossings sit in {750..1500} at
250-step granularity; baseline's own seed spread is 750; S*_hi REVERSES the core-vs-random
sign (frozen sensitivity, now reported). "of 6000" normalization dropped.
**#7 MAJOR (folded → PZ-D5).** The random arms have ONE basis realization each (seed0
constants, not seed-dependent) with index-shifted collisions across arms — the collateral
asymmetry is a single-draw observation, relabeled.
**#8 MAJOR (folded).** Result 7 now prints all arms' ppl (dome s1338 fails by 0.08) and the
core arm's negative endpoint point estimates (−0.0091/−0.0060, CIs straddling 0).
**#9 MAJOR (folded).** The banked M5 endpoint result is now reported as exploratory: in-core
placement endpoint S 0.939/0.918 vs perp 0.803/0.798 and rand 0.803/0.810 on both seeds —
+0.11..0.14, beating the r512 baseline once. f7 gains the baseline curve + CI band.
**#10 MAJOR (remediated + relabeled).** The M2 null is isotropic-only; row 5 relabels to
"anisotropic alignment"; the structured comparator (core vs activation-PCA top-32 from banked
shards) is in flight (`pragnanz_actpca`).
**#11 MAJOR (folded).** M3's 0.8% is a VLM/multimodal census; M4/M5 ran the swap-back shell
on MMLU — the "priced" language is scoped; no in-core share was measured on the SAV recipe.
**#12–20 MINOR (all folded).** 1/18 not 0/18 below 1 (textvqa); null-branch recording; K16
p's marked off-aggregate (ft-max 0.0019 recomputed); compute restated as 22.5 GPU-h summed
elapsed (45 was billed-hours guesswork); f4 x-label "basis column index" (QR order, unsorted);
f1 r3 seed band; transport significantly WORSE than none (d +0.0875, p 0.0027 — strengthens
the void-band reading); M5 "opposite" → "no stable ordering" (criterion-dependent, tie at
granularity); n=760 not ~932; M3 textvqa drifts −38% across segments.
**#21–28 NOTE (disclosed in doc).** Repro-gate tolerance = MC spread and the unblind
computation was uncommitted; shared bootstrap index matrix (worst-of-4 less conservative);
cross-seed pairings break the P2 matched-noise contract (only matched-seed pairings are the
designed contrast); F-deadlock m relaxed 4→2 by amendment (direction disclosed); restore σ
uses all 32 pairs including 3 cap-failures; f3/f5 gain comparator lines (isotropic share
≈ 4e-4 → 0.8% is ~20× isotropic); byte-identical S_end coincidence noted (S_end is a count
statistic); FR-2..4 docstring refs point at GESTALT's journal (naming collision noted).

Ledger adds: **PZ-D4** (P3 control never realized — caught by critic) · **PZ-D5** (random
arms single-basis — caught by critic). Post-critic regeneration: figures f1/f3/f4/f5/f7
updated + re-run; result doc rewritten POST-CRITIC; grid rows 1/2/5/7/9/10 changed.

## 2026-08-06 — Post-critic follow-ups UNBLIND (both exit=0)

**P3 (PZ-D4 remediated, `pragnanz_r2_followup`):** plant φ = 1.0 → shuffle −0.019 with
per-feature marginals EXACT; joint permutation preserves φ to 1e-7. The shuffle operator does
what the spec claimed; the corroboration instrument is now gated.

**Joint-permutation control (critic #5) — the confound was real and dominant:** pg1|rt 0.7375
vs jointperm 0.4288/0.4437 vs shuf 0.3975/0.4188. Destroying ONLY position/candidate-row
binding (co-occurrence intact) accounts for ≈0.30 of the 0.33 BSF contrast; the
co-occurrence-SPECIFIC cost is Δ(jointperm − shuf) ≈ +0.02–0.03 — the same magnitude and sign
as the ladder's r2−r1 deltas (+0.005..+0.035). **The two instruments tell ONE story: signs
agree everywhere; the arrangement/co-occurrence-specific effect is small-positive at both;
the BSF member's p=1e-4 was carried by cross-row mixing.** Row 2's post-critic verdict
(signs agree) stands with the magnitude now bounded.

**actPCA comparator (critic #10, `pragnanz_actpca`):** top-32 activation PCs hold 90.1% of
site-9 variance, yet the L9 core's overlap with them is only 0.0725 (isotropic null
0.013–0.018, p≈0.005). The core is anisotropically placed but NOT the top-activation
subspace — so the M2 DOME-core overlap (0.51–0.72) is not explained by shared top-activation
structure. Scope: L9 only; adjacent-stream offset; the backward-signal channel untested.

## 2026-08-06 — Rider census (exploratory, budget-funded per spec §3) + PROGRAM CLOSE

Rider (`results/pragnanz_rider`, 256 textvqa items, L9): in-core gradient sign does NOT
segregate by splat component — Cramér's V 0.101, permutation p 0.735 (null p95 0.170: the
null has range). Leverage caveats disclosed: 199/256 items share one modal component and
PC1 holds 11.1% of in-core coefficient variance — the census is flat AND weakly leveraged;
between-component cancellation is neither supported nor excluded. Exploratory, no family
membership, banked with per-item arrays (`rider_bank.npz`).

**PRAGNANZ is CLOSED.** All spec obligations discharged: MDE + Wing R (ladder, corroboration
+ jointperm control, restore) + M1–M5 + rider + aggregate (v1 + post-critic v2) + 7-figure
suite (regenerated post-critic) + different-model critic (28 findings folded, 2 FATAL owned
+ retracted with labels) + post-critic follow-ups (P3 green, jointperm bound, actPCA
comparator) + registries (RESEARCH_INDEX + README ledger) + memory (verdict + instruments).
Defect ledger final: PZ-D1..D5 + PZ-FR. Realized compute ≈ 23 GPU-h of the 200 cap.
