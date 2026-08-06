# TENANT — research journal (live)

## 2026-08-06 — setup + governance (pre-freeze)

**FR-1 (branch base, resolved IN WRITING):** `science/tenant` branched from `science/pragnanz`
tip `5b5b3a94` (PRAGNANZ close). The spec says "from current `main`"; `main` is an ANCESTOR of
`science/pragnanz` (verified `git merge-base --is-ancestor`), and the §11 reuse ledger requires
PRAGNANZ's placement code, cores, and banks which live on that branch — branching from bare
`main` would force an immediate merge of the same content. Documented, not silent.

**Spec copies:** director `…/ntm-frozen-gemma/studies/…/2026-08-06_tenant_program_spec.md` and
executor copy sha256 both `574b1ea3538a6259…` — MATCH at setup; re-compare at freeze (HALT on
mismatch). `.pgvenv` symlinked (numpy 2.5.0 resolves).

**Priors registered NOW, before any implementation or data (spec §1.1 verbatim):**
- **H_tenant: WEAK lean only** — the anomaly is 2 seeds × 1 task with no structured controls;
  the boring outcomes (H_leverage: coordinate spikiness; H_any-structure; task-specificity)
  are written first and each would be a full win.
- **Wing X: NO favorite** among {H_adam-suppression, H_qk-cancel, H_take-revert};
  "mechanism open" is a legal terminal verdict.
- **Collateral: genuinely two-sided** (H_low vs H_high), no favorite — invcore-FUNC
  (load-bearing, +49 ppl on ablation) pulls one way; ERLANGEN's avoidance pulls the other.

**N2-power plan (the new standing clause; floors printed BEFORE freeze):** variance sources =
PRAGNANZ banked per-item endpoint arrays (`pragnanz_m5arms_*/out/*/metrics.json` endpoint
per_item, 7453 items → item-paired SE of endpoint contrasts) + the banked seed spreads (M4/M5
arm pairs). Registered effect size for H_tenant = the anomaly's +0.11 (the smaller of the two
banked seeds' in-core-vs-⊥ endpoint gaps). Every §1 kill-condition gets a printed max-power
row; any primary below 50% is redesigned before freeze — the PRAGNANZ K=32 lesson is the
reason this clause exists.

**Known data-resolution fact bound early (spec §2 X-orbit fallback):** PRAGNANZ M1 banked
STREAMING aggregates (fp64 sums + 5 per-segment fp32 sums), NOT raw per-step vectors — the
banked logs cannot support lag-autocorrelation at step resolution. The §2 pre-planned fallback
therefore fires at design time: the X-replay instrumented runs (2 optimizers × 2 seeds,
500 steps) log RAW per-step in-core components and serve X-orbit and X-paired too. No silent
downgrade; this is the spec's own branch, taken in writing before freeze.

Open pre-freeze items: coverage enumeration · consume-at-freeze recomputes (M5 anomaly cells,
core bases sha, anchor-gate re-run, q/k-paired core object binding for X-paired) · literature
gate (web + claim-level) · offline gate (4 NEW instruments, each replaying a planted known
event) · N2-power floors · freeze commit + tag.

## 2026-08-06 — offline gate GREEN (laptop mirror, numpy core)

`tenant_core.py` (numpy-only, all four NEW instruments) + `tenant_offline.py` gate: **4/4
green with planted events** — G1 leverage sampler (profile err ≤ 0.02 on a 57×-spiky target;
draw-vs-standin ≡ draw-vs-draw overlap → Haar-conditional; the PLANTED cheating sampler
(core+noise) IS flagged at +0.10 above the pairwise band); G2 confinement (confined 0 vs
planted leak > 0.05); G3 q/k product algebra (planted exact rank-1 pairing-cancel index
< 0.05 vs random > 0.5; head-sliced convention bound: both factors (head_dim, d_in));
G4 lag-autocorr (planted take-revert lag-1 < −0.9 vs iid ≈ 0). Each check carries its
FAIL_IF sentence in the artifact. Next: consume-at-freeze recomputes + N2-power floors +
literature gate → freeze.

## 2026-08-06 — N2-power floors (the new standing clause, applied pre-freeze)

From banked variance sources (PRAGNANZ m5 endpoint per-item arrays n=7453; banked arm seed
spreads; SAV three-seed ppl):
- **H_tenant per-task item-paired contrast** (S-scale SE 0.0378; denom base−floor 0.1578):
  power at the registered +0.11 effect = **0.896** (α=.05) / **0.676** (BH m=7 worst α=.0071)
  → ABOVE the 50% floor, freezes legally. Detectable-effect floor printed: effects ≤ +0.05
  have power ≤ 0.37/0.13 — wins smaller than ~0.08 are undetectable at BH-corrected α;
  disclosed as the instrument's resolution.
- **Seed-stability clause** (3 seeds, banked σ_seed ≈ 0.021–0.025): power ≈ 1.0 at +0.11.
- **Collateral ppl (seed-level, n=3): power 0.19** at the banked random-arm excursion (+5;
  σ_seed 7.87) — **BELOW 50% → may not freeze as a tested member. REDESIGN (pre-freeze,
  clause-mandated):** the F-placement collateral member becomes the ITEM-PAIRED battery
  contrast (arm vs unconstrained; same power class as the primary); scalar wikitext ppl is
  demoted to a band-check census vs the banked three-seed spread (descriptive, N1
  range-printed, no family membership). The two-sided H_low/H_high verdict adjudicates on
  the battery member. m stays 7.
- MDE power row: provisional at the SAV-scale SE; RE-PRINTED at freeze with the bound task's
  actual eval n (flagged so freeze cannot skip it).

## 2026-08-06 — pre-freeze design bindings (before any Wing-P data)

- **Literature gate PASSED (claim-level):** nearest neighbors are same-model structural inits
  (PiSSA = principal SVD of W — exactly our top-σ CONTROL arm; OLoRA QR; EVA activation-SVD;
  Spectral Adapter), task-gradient alignments (LoRA-GA, LoRA-One, Fisher-subspace-init, GoRA,
  TLoRA), and security-motivated subspace-constrained adaptation (constrain to a "valid"
  subspace against poisoning). None places adapters by the avoidance structure of a FAMILY of
  fine-tunes of the same base. Novelty sentence licensed, scoped: "placement by
  family-consensus avoidance, precomputed once per base model." Bonus disclosed: the top-σ
  arm doubles as the PiSSA-family comparator.
- **Task binding:** candidates = (ET-trainable ∩ fc-bindable) = {textvqa, vqav2, cococap,
  refcoco}; okvqa CANNOT bind (no fc distractor rule) — dropped at binding, recorded.
  Anchor gate re-runs on all four (refcoco expected-invalid: its official checkpoint is the
  segmentation FT — measured, not assumed). Primary = textvqa (richest banked support:
  core-basis provenance, M1 logs, ERLANGEN anchors); MDE task-2 = cococap; task-3 = vqav2 —
  conditional on their gates passing; a failed gate promotes the next passer, journaled.
- **Rank binding (spec §2 vs §12 disambiguated by the budget arithmetic):** primary grid =
  6 arms × 3 seeds at r = 512 global (anomaly-matched; P2 continuity); rank sweep =
  {8, 32, 128} global LoRA rank × {in-core, leverage, random} × 2 seeds, primary task only.
  H_rank-tracks-k reads advantage(in-core − controls) per rank.
- **Collateral battery (post-N2 redesign):** cross-task fc — each primary-task arm evaluated
  on the OTHER two tasks' confirmation items (item-paired, powered like the primary) vs the
  unconstrained arm; wikitext ppl demoted to band-check census. Two-sided H_low/H_high
  adjudicates on the battery member.
- **Random-arm seeds (PZ-D5 lesson):** every random/leverage draw seeded by
  f(run_seed, task, arm, matrix_index) — never a module constant.
- Preflights in flight: anchor gate (4 tasks) + P2 anomaly-cell reproduction (m5_incore +
  m5_rand, seed 1337, digit-level vs banked).

## 2026-08-06 — preflight results (P2, X smoke, anchor wiring; defects folded)

**P2 (M5 anchor, harness continuity): BIT-EXACT both arms** — tenant-worktree reruns of the
banked PRAGNANZ m5_incore and m5_rand (seed 1337) reproduce endpoint S, all 7453 per-item
outcomes, and ppl to every digit. The anomaly cells are exactly reproducible by this tree.

**X smoke2 GREEN** (fp32 full-FT instrumented run, 1.98B trainable): the deadlock is ALIVE in
this instrument at smoke scale — in-core gradient/random ratio 16.20 (ERLANGEN's banked
16.25× scale) vs displacement ratio 0.276. Smoke previews banked, not interpreted: lag-1
autocorr POSITIVE ≈ 0.55 (persistence, not take-revert), head-sliced qk index ≈ 0.76.

**Anchor gate wiring GREEN** (smoke2: 4 tasks × 2 models end-to-end; refcoco's fc gate is
MEASURABLE — smoke hint d=+0.33 at n=24, the spec's "unless it now passes" branch may fire;
full n=400 run in flight decides).

**Defect ledger (execution defects, all caught by smokes, fixed + committed):**
| id | defect | caught by | fix |
|---|---|---|---|
| TN-E1 | refcoco item pool is 1975 < the 4000 requested | anchor smoke crash | per-task n_total |
| TN-E2 | q_proj module map built pre-attach lacked `.B` | P smoke crash | rebuild map post-attach |
| TN-E3 | full-matrix qk product violated the head-sliced contract (MQA k 256 vs q 2048) | X smoke crash | 8-head slice vs shared k; mean+min logged |
| TN-E4 | unscorable fc items crashed instead of the plenum NaN-in-place contract | anchor full crash at n=400 | NaN-in-place + both-scorable pairing, counts banked |

## 2026-08-06 — anchor gate 4/4 PASS; A-TENANT-1 (P3 assert → census, a finding not a bug)

**Anchor gate (full, n=400, item-paired): ALL FOUR tasks PASS** — textvqa d=+0.3075
[+0.2625,+0.3525] · vqav2 +0.0675 [+0.0425,+0.0950] · cococap +0.1266 [+0.0785,+0.1747]
(5 unscorable, NaN-in-place) · **refcoco +0.4775 [+0.4225,+0.5325] — the spec's "unless the
gate now passes it" branch FIRES: on the fc readout the seg checkpoint's anchor is VALID.**
The pre-journaled trio {textvqa, cococap, vqav2} stands (chosen before the gate for banked
support); refcoco is recorded as the anchor-valid alternate/cut-order reserve.

**A-TENANT-1 (pre-freeze amendment; discovered by the new P3 gate, TN-E5-class but a
FINDING):** P smoke2 fired P3 at the first post-training checkpoint — max leakage 0.90 after
10 Adam steps. Cause is structural, not a bug: **Adam's elementwise preconditioner does not
preserve subspaces** (the CLEAVE A-6 lesson verbatim) — a projected GRADIENT is not a
projected UPDATE. Consequence: **PRAGNANZ M5's placement arms were never parameter-confined**
(M5 had no confinement check; TENANT's P2 reproduced its cells bit-exactly, so the banked
anomaly was produced by GRADIENT-confined adapters whose B drifts off-span). The spec's
P3-as-assert was written on a false assumption and would VOID the very recipe under test.
Amendment, decided + documented before freeze: (a) P3 becomes a per-checkpoint confinement
CENSUS (max+median leakage banked, reported, figure-plotted); (b) the estimand relabels every
placement arm "gradient-subspace-confined"; (c) all arms share the construction, so contrasts
remain apples-to-apples; (d) the leakage trajectory itself is a new reported quantity (how
far Adam carries a subspace-seeded adapter off-span — relevant to Wing X's H_adam-suppression
reading). The parent-program scope note (M5 arms were grad-confined) goes in the result doc.

## 2026-08-06 — FREEZE

**Sha-compare:** director and executor spec copies both `574b1ea3…` — MATCH. All validation
green: offline gate 4/4 (planted events) · P2 bit-exact both arms · anchor gate 4/4 PASS at
n=400 · X smoke (deadlock alive: 16.20×/0.276×) · P smoke3 full pipeline (census live: Adam
leak 0.90 banked per A-TENANT-1) · N2 floors printed (item-paired SE ≈ 0.0245 at n=400 →
power ≈ 0.99 (α .05) / 0.95 (BH m=7) at the registered +0.11-scale effect; detectable-effect
floor ≈ +0.06; seed-level saturated). One amendment (A-TENANT-1), four execution defects
(TN-E1..E4), all pre-freeze.

**Coverage enumeration (the frozen run manifest):**
- MDE: cococap × {incore, leverage, random} × seeds {1337, 1338}, r512 (6 runs, 2 pipelines).
- P-grid on MDE-survival: primary textvqa 6 arms × 3 seeds (1337/1338/1339) r512 (18);
  tasks 2–3 {cococap, vqav2} × {incore, leverage, random} × 3 seeds (18; cococap reuses the
  6 MDE cells at matched config, 12 fresh); rank sweep {8, 32, 128} × {incore, leverage,
  random} × 2 seeds on textvqa (18); collateral evals in-cell (battery + ppl census).
- Wing X: pipeline [adamw_s0 → sgd_s0 → adamw_s1 → sgd_s1] (pilot-referenced in-pipeline).
- Aggregate → figures → different-model critic → registries + memory.
**Cut order (spec §12):** rank sweep → otherlayer arm → task 3 → X seed density; the MDE,
the leverage arm, and N2 are never cut.
**MDE pre-registered outcomes (verbatim §3):** in-core wins → full grid · leverage ties →
H_leverage (Wing P closes as a structure finding) · all tie → task-specificity (Wing P
closes). Registered prior remains the WEAK lean; every outcome is a full win.

## 2026-08-06 — wave-1 defects folded (TN-E5..E7); wave-2 dispatched

Post-freeze execution defects, all caught by fail-loud gates on the first full-scale wave,
none touching a frozen rule:
| id | defect | caught by | fix |
|---|---|---|---|
| TN-E5 | cosine warmup gives lr=0 at step 0 → zero dW → empty qk-index reduction (smoke's warmup rounded to 0 steps and masked it) | X full crash at step 0 | None-log zero-dW steps |
| TN-E6 | `leverage_profile` orthonormality atol 1e-8 rejects the BANKED fp32 basis (Q^T Q dev ~1e-7; offline gate used fp64 synthetics — a smoke-coverage gap) | both MDE pipelines at the leverage step | atol 1e-5 + reorthonormalize; sampler verified on the REAL core profile (spike 0.773, err 0.017) |
| TN-E7 | SGD pilot path relative but pipeline steps run with absolute --out | X v2 sgd step | absolute /work path in the manifest |
Banked and intact from wave 1: MDE in-core cells BOTH seeds (results/tenant_mde_s{1337,1338}/
out/incore — full 3000-step trajectories + endpoints) and X adamw_s0 (500 steps, P4 band
implicitly green at rc=0). Wave 2 = {leverage, random} × both seeds + the X pipeline v3;
aggregate reads the split prefixes (bound here, not silently).

## 2026-08-06 — MDE UNBLIND (frozen rule applied once) + WING-X UNBLIND

**MDE (cococap, r512, endpoint fc n=400, item-paired, both seeds): ALL TIE — the
pre-registered branch 3 fires: TASK-SPECIFICITY; Wing P CLOSES.** incore 0.8405/0.8405 vs
leverage 0.8532/0.8456 and random 0.8557/0.8506; all four in-core contrasts have NEGATIVE
point estimates with CIs straddling 0 (worst d(in−random) s1337 −0.0152 [−0.0354, +0.0025]).
The registered weak lean loses; the anomaly is scoped to its original task (MMLU/SAV-shell).
Census that sharpens it: the Q5 rider shows the core captures 16× a random subspace's
gradient share in adapter-B space (0.263/0.268 vs 0.016 — the ERLANGEN ratio again) and
leverage-matched captures even more (0.401) — none of it converts on cococap. Per the frozen
coverage: the P-grid (primary, tasks 2–3, rank sweep) does NOT run; leverage-sampler
provenance healthy (err ≤ 0.019, overlap-with-core 0.30 ≈ its leverage-only share).

**Wing X (4 instrumented runs, frozen discriminators):**
- **H_adam-suppression SUPPORTED (mechanical):** AdamW in-core grad/disp = 16.13×/0.191 (s0)
  and 16.50×/0.201 (s1) — ERLANGEN's banked 16.25×/0.201× reproduced at both seeds. SGD at
  loss-matched lr (pilots picked 1e-2/3e-3): disp ratio 13.05/13.98 — the core moves ~65×
  faster relative to random the moment the preconditioner is removed. SGD does NOT replicate
  the freeze → the kill condition does not fire.
- **H_take-revert KILLED:** lag-1 autocorr +0.90..+0.96 at L5/L9/L14, both optimizers, both
  seeds — persistence, the opposite of the registered signature.
- **H_qk-cancel NOT SUPPORTED:** head-sliced product index 0.746/0.751 (Adam), 0.911/0.923
  (SGD) — no pairing-cancel (≈0) signature.
- Mechanism synthesis (one sentence, scoped): the core deadlock is Adam's elementwise
  preconditioner suppressing PERSISTENT in-core gradient coordinates (persistent ⇒ large
  second-moment ⇒ tiny effective steps), which SGD+momentum instead amplifies
  coherently — consistent with A-TENANT-1's leak census and with the anomaly's
  non-generalization (capture ≠ conversion out of task).

## 2026-08-06 — CRITIC FOLD (different-model audit: 4 FATAL, 14 MAJOR, 10 MINOR, 4 NOTE)

The critic recomputed every load-bearing number. Dispositions:

**F1 (folded — row 6 → VOID pending re-run).** The SGD arm DIVERGED: final loss 9.74/8.74 vs
Adam 1.18/0.79; NO pilot lr came within 6–16× of the reference (the picker had no failure
branch — TN-E9); gradients vanished post-blowup and the 13–14× disp ratio is a measurement of
the first ~25–50 steps of a dying run. "Loss-matched" is refuted by my own banked pilots.
Result 3 retracted to VOID(control-failed); re-run dispatched (`tenant_x4`) with a converging
pilot grid (3e-5..1e-3), a no-match assert, and a vanishing-gradient gate — both gates frozen
BEFORE the re-run.
**F2 (folded — rows 1/10 corrected).** The at-freeze N2 re-print committed a UNITS error
(+0.11 S-scale effect ≈ +0.017 raw acc, tested against an UNPAIRED binomial SE mislabeled
item-paired). Correct power from the banked paired arrays: 0.605 (α .05) / 0.296 (BH m=7) —
**the MDE was underpowered at the family threshold; Result 1 restates as an underpowered
non-replication**, not a clean task-specificity null. (The pre-freeze S-scale row was
internally consistent; the freeze-day re-print introduced the error — TN-E10.)
**F3 (folded — row 8 → VOID; re-run in flight).** The frozen take-revert kill is a
matched-RANDOM lag contrast that was never measured (N1 ⇒ VOID, not KILLED); the critic's
own recompute shows between-layer lag spread of 0.004 — the statistic is optimizer-process-
dominated and cannot discriminate without the reference. `tenant_x4` banks `dW @ Qr` lag
components.
**F4 (folded).** All three mechanism thresholds (>10×, >0.5, >0.5) were authored post-unblind
— labeled as such in the doc; each mechanism is re-reported against the FROZEN wording
(overshoot disclosed for SGD: 13–14× vs its own grad ratio 1.3–2.4 is NOT "rises toward the
gradient ratio"; qk 0.7477 does NOT satisfy "near 1").
**M5–M18 (all folded into the post-critic doc):** live-item fraction 9.4% + attainable
ceiling 0.891 printed beside every MDE contrast (M5) · operating point 0.15 ABOVE the
anchor-validated range disclosed (M6) · qk numbers requoted from the aggregate artifact; the
last-100-step window named; SGD qk dropped with the diverged arm (M7) · qk no-interaction
value is 0.707-at-balanced-norms, norms now banked, f5 reference redrawn, cos-angle reported
(M8) · the MDE is task×recipe×readout-changed, not the anomaly's recipe — the branch renames
"does not transfer to {new task × new recipe × new readout}" (M9) · 18/126 constrained
modules (~14% of capacity) stated wherever the contrast is (M10) · leverage∩core overlap
0.2535/0.2521 [0.156, 0.342] vs Haar 0.0156 reported with every leverage claim (M11) ·
**Result 2 restated: the LEVERAGE arm captures 1.5× the core (0.401 vs 0.263) — capture is
coordinate-leverage, not core-specific; grid row 9 records the structured control EXCEEDING
the core** (M12) · the banked battery contrasts reported (in-core lower on 8/8; one CI
excludes 0) (M13) · **branches 2 and 3 BOTH fire; overlap disclosed; the Q5 census favors
the H_leverage reading** (M14) · F-mechanism reported with run ranges + marked untested
under the frozen SAP (M15) · SGD grad-ratio collapse (16→1.3 after step 25) promoted to the
result text (M16) · the SGD discriminator's near-tautology named; the adamfrozen (frozen-v)
arm added as the two-sided test (M17) · Result 3 scope shrunk to the replay recipe (M18).
**m19–m28 (all folded):** momentum sentence deleted · detectable floor re-printed from
achieved paired SE (+0.018–0.025 at 80%) · n=395 everywhere · f1/f2 get PAIRED contrast CIs ·
compute restated as artifact-summed 8.3 GPU-h + wall-time note · wave-split disclosed in the
doc · BH implementation corrected (max-index, m=m_planned) · P1–P6+N1 fully enumerated ·
f7 trajectory panel added (surfaces M6) · journal overlap number corrected to mean[min,max].
**n29–n32 (recorded):** P2 bit-exactness INDEPENDENTLY CONFIRMED · lag-1 survives
normalization (0.892 normalized; not a magnitude artifact) · seeds are genuine replicates
(per-item disagreement 12–24/395) but data ORDER is fixed across seeds (stated) ·
tenant_x never calls model.train() (inert at dropout 0, stated).
New ledger: **TN-E9** (pilot picker had no failure branch) · **TN-E10** (N2 re-print units
error) · **TN-E11** (lag reference not banked — supersedes TN-E8's "sign-based" defense,
which the critic showed insufficient).

## 2026-08-06 — X4 re-run UNBLIND (the critic's re-runs land)

- **SGD converged both seeds** (gates passed: final 1.08 vs ref 1.018 at lr 1e-4; 0.777 vs
  1.594 at 3e-5): grad ratio 16.21/17.28 (M16's collapse WAS the divergence artifact) and
  **disp ratio 16.28/22.32 — rises to/past the gradient ratio, satisfying the FROZEN wording
  verbatim.** H_adam-suppression stands on converged controls.
- **The matched-random lag reference (F3's missing null) is IDENTICAL to in-core** — lag-1
  0.902/0.899/0.903 both. The +0.9 persistence is optimizer-process-global, not core-
  specific; the frozen kill ("autocorr ≈ matched-random") FIRES as a measurement →
  **H_take-revert KILLED under the frozen rule** (row 8 VOID→KILLED, now properly).
- **adamfrozen_s0 DIVERGED** (final 61.5; frozen-v destabilizes at lr 2e-5) — the M17
  necessity probe is **VOID(arm-diverged)**; my sanity gates covered only SGD (**TN-E12**).
  Necessity/sufficiency of v-inflation stays OPEN, disclosed.
