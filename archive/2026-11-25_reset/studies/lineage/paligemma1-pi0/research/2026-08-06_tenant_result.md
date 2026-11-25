# TENANT — result (POST-CRITIC)

Status: POST-CRITIC. A different-model adversarial audit returned 32 findings (4 FATAL,
14 MAJOR); all are folded, two decisive re-runs were executed (`tenant_x4`), and five grid
rows changed from the pre-critic draft. Superseded pre-critic readings are kept visible and
labeled — never silently rewritten. Prereg: `2026-08-06_tenant_program_spec.md` (frozen sha
574b1ea3, tag `tenant-freeze-2026-08-06`); journal `2026-08-06_tenant_journal.md`; formal
numbers `results/tenant_aggregate2/out/metrics.json` (v1 kept as the pre-critic snapshot);
figures `results/tenant_figures2/out/` (f1–f7).

## Question

Does the PRAGNANZ in-core placement anomaly survive its boring explanations out of task
(Wing P), and which registered mechanism freezes the inherited core under fine-tuning
(Wing X)?

## Setup (one paragraph)

Wing P: r512 adapters on the PG1 VLM, cococap, with the 18 q_proj B-factors (~14% of
trainable capacity; the other 108 modules unconstrained and identical across arms — critic
M10) gradient-confined (A-TENANT-1: Adam's preconditioner leaves any subspace; parameter
leakage 0.87–0.90 banked as a census) to {inherited core, leverage-matched random, Haar
random} at k=32, 2 seeds, endpoint forced-choice on 395 scorable sealed confirmation items.
The leverage control overlaps the core at 0.254 [0.156, 0.342] vs Haar 0.016 (partially
overlapping by construction — critic M11). P2 reproduced PRAGNANZ's banked anomaly cells
bit-exactly, but the MDE changed task, recipe (lr 2e-5/3000 steps vs 1e-5/6000), and readout
simultaneously (critic M9). Wing X: fp32 full-FT instrumented replays (1.98B trainable,
500 steps, textvqa), AdamW vs SGD+momentum with in-job convergence gates (v4 re-runs after
the v1 SGD arm diverged — critic F1), matched-random lag references banked, head-sliced q/k
product index with norms.

## Results

**Result 1 (MDE).** In-core placement shows no advantage on cococap — endpoint 0.8405/0.8405
vs leverage 0.8532/0.8456 and random 0.8557/0.8506; all four paired contrasts negative with
CIs straddling zero (member p 0.9412/0.9616, worst-of-seeds). **Post-critic verdict:
UNDERPOWERED NON-REPLICATION, not a clean null** — the freeze-day N2 re-print committed a
units error (critic F2): at the achieved item-paired SE the power against the registered
effect (+0.11 S ≈ +0.017 raw) is 0.605 (α .05) / 0.296 (BH m=7), and only 9.4% of items are
live (79.7% correct in all six cells; attainable ceiling 0.891 — critic M5). All arms also
operate ~0.15 ABOVE the anchor-validated range (critic M6). What survives: in-core shows no
detectable advantage at the instrument's real resolution (80%-power floor +0.018–0.025 raw),
and both frozen §3 branches 2 AND 3 fire (leverage ties in-core; all tie — overlap disclosed,
critic M14). *Superseded pre-critic reading (labeled): "task-specificity, clean" —
overclaimed; the instrument could not have detected the registered effect at the family
threshold.*

**Result 2 (capture is leverage-borne, not core-specific).** The Q5 census: the LEVERAGE arm
captures the most adapter-B gradient share (0.401/0.406), the core 0.263/0.268, random
0.0162 ≈ Haar 0.0156. **The structured control exceeds the core by 1.5× — gradient capture
is a coordinate-leverage phenomenon, and none of it converts to endpoint advantage on
cococap** (critic M12; this is affirmative evidence for the H_leverage reading of the
anomaly's structure). Collateral battery (banked, item-paired — critic M13): in-core is
lower on 8/8 cross-task contrasts; one CI excludes zero (vqav2, in−random s1338, −0.035
[−0.065, −0.005]).

**Result 3 (mechanism: Adam-suppression, on converged controls).** Under AdamW the in-core
gradient/displacement ratios are 16.13×/0.191 and 16.50×/0.201 (ERLANGEN's banked
16.25×/0.201 reproduced). In the v4 re-runs, SGD+momentum **converged at both seeds** (final
loss 1.08 vs ref 1.018 at lr 1e-4; 0.777 vs 1.594 at 3e-5; in-job gates frozen pre-re-run)
with grad ratio 16.21/17.28 intact and **displacement ratio 16.28/22.32 — rising to the
gradient ratio, the frozen wording verbatim.** The kill condition ("SGD replicates the
freeze") does not fire. Scope (critic M18): under this 500-step fp32 full-FT replay on one
task; 2 runs per optimizer, ranges reported, no CIs; thresholds in the v1 aggregate were
authored post-unblind (critic F4) and the verdict here rests on the frozen wording with the
v4 measurements. The frozen-v Adam arm (the necessity probe, critic M17) DIVERGED (final
61.5) — **VOID(arm-diverged); necessity of second-moment inflation remains open** (TN-E12:
sanity gates had covered only SGD). *Superseded pre-critic reading (labeled): "loss-matched
SGD moves the core 13–14×" — the v1 SGD arm had diverged (critic F1); those numbers measured
the first ~25–50 steps of a dying run.*

**Result 4 (take-revert: killed by the measured frozen contrast).** The v4 matched-random
lag reference (the null the v1 bank lacked — critic F3) is IDENTICAL to in-core: lag-1
0.902/0.899/0.903 in both subspaces at L14/L5/L9. The +0.9 persistence is a property of the
optimizer's step process, not of the core, and the frozen kill ("autocorrelation ≈
matched-random directions'") fires as a measurement: **H_take-revert KILLED.** (The critic's
n30 check stands: the persistence survives per-step L2 normalization — not a magnitude
artifact.) *Superseded: the pre-critic "KILLED" rested on an unmeasured null and a
post-unblind threshold; row 8 passed through VOID before landing here.*

**Result 5 (q/k pairing-cancel: no interaction to cancel).** With norms banked (critic M8),
the head-sliced index 0.7477/0.7488 (Adam, formal aggregate values — the pre-critic doc's
0.746/0.751 were an unbanked last-100 window, critic M7) sits essentially AT the measured
no-interaction value (√(nq²+nk²)/(nq+nk) at the banked norm ratio) — the q and k product
terms are nearly orthogonal: **neither cancellation nor reinforcement; H_qk-cancel not
supported, and the product interaction itself is ≈ zero.** SGD qk numbers from the diverged
v1 arm are dropped.

**Result 6 (instrument findings that outlive the program).** (a) A-TENANT-1: Adam's
elementwise preconditioner carries subspace-seeded adapters off their span (leak 0.87–0.90;
random arm 0.17) — PRAGNANZ M5's placement arms were gradient-confined, not
parameter-confined (its cells reproduce bit-exactly; the scope note binds every successor
using that construction, and PRAGNANZ's own M5 claims are unaffected in value but re-scoped
in object). (b) The leverage-matched sampler is validated on the real 0.77-spike profile
(err ≤ 0.019, Haar-conditional by construction and test). (c) The anchor gate re-run passed
4/4 including refcoco's seg checkpoint on the fc readout (d +0.478 [+0.423, +0.533]).
(d) The lag-persistence equality (in-core ≡ random at 3 decimals) is itself a clean census:
full-FT Adam steps are ~0.9-autocorrelated in ANY 32-dim projection at these sites.

## Prediction grid (spec §10, POST-CRITIC; pre-critic cells struck where changed)

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | MDE in-core vs {leverage, random} | all negative, p 0.94/0.96; power 0.30 at BH; 9.4% live items; 0.15 above anchor range | **underpowered non-replication** ~~task-specific (clean)~~ |
| 2 | full grid H_tenant | not run (frozen branch at the MDE; branches 2 AND 3 both fired, disclosed) | **dies at the MDE**; H_leverage reading favored by the Q5 census |
| 3 | top-σ / other-layer arms | not run (Wing-P closure) | not adjudicated |
| 4 | collateral | battery: in-core lower 8/8, one CI excludes 0; ppl census band | reported (census) |
| 5 | rank sweep | not run | not adjudicated |
| 6 | SGD-vs-Adam displacement | v4 converged: 0.19/0.20 → 16.3/22.3 (to the gradient ratio) | **suppression (frozen wording)**; necessity probe VOID ~~13–14× (diverged arm)~~ |
| 7 | q/k product cancellation | 0.7477/0.7488 ≈ the measured no-interaction value | **no interaction** ~~"far from 0"~~ |
| 8 | lag-autocorrelation | in-core ≡ matched-random (0.902 vs 0.902) | **take-revert KILLED by the measured frozen contrast** ~~killed w/o the null~~ |
| 9 | Q5 association | leverage 0.40 > core 0.26 >> random 0.016; zero conversion | **capture is leverage-borne; no association** ~~core holds 16×~~ |
| 10 | power floors + gates + VOIDs | N2 corrected post-critic (F2); P1–P5 green; P6 vacuous with Wing-P closure (unconstrained arm never run); N1 violated in v1 (F3) then satisfied in v4; VOIDs: adamfrozen arm | enumerated |
| 11 | defect ledger | TN-E1..E12 + A-TENANT-1 | reported below |

## Defect ledger

| id | defect | caught by | fix |
|---|---|---|---|
| TN-E1 | refcoco pool 1975 < 4000 | anchor smoke | per-task n_total |
| TN-E2 | module map pre-attach lacked `.B` | P smoke | rebuild post-attach |
| TN-E3 | full-matrix qk vs the head-sliced contract | X smoke | 8-head slice |
| TN-E4 | unscorable items crashed vs the plenum None contract | anchor n=400 | NaN-in-place |
| TN-E5 | warmup lr=0 → zero-dW crash (smoke-masked) | X full | None-log |
| TN-E6 | sampler atol rejected banked fp32 bases | MDE pipelines | atol 1e-5 + reorthonormalize |
| TN-E7 | relative pilot path vs absolute --out | X v2 | /work path |
| TN-E8→E11 | lag null not banked; "sign-based" defense insufficient | **critic** | v4 banks the reference; verdict from the measured contrast |
| TN-E9 | SGD pilot picker had no failure branch → silent divergence | **critic (F1)** | match-assert + vanishing-grad gate, frozen pre-re-run |
| TN-E10 | N2 freeze-day re-print units error (S vs raw; unpaired SE) | **critic (F2)** | recomputed one-unit from achieved paired SEs |
| TN-E12 | sanity gates covered only SGD; adamfrozen diverged ungated | X4 | arm VOID disclosed; gates to cover every non-standard arm |
| A-TENANT-1 | spec's P3-as-assert assumed parameter confinement | P smoke2 (pre-freeze) | P3 → census; arms relabeled gradient-confined |

Post-unblind process defects, owned: the v1 mechanism thresholds were authored after
unblinding (critic F4) and the pre-critic doc quoted an unbanked qk window (M7) — both
retracted above with superseded text labeled.

## What we don't know

- Whether the PRAGNANZ anomaly replicates under its EXACT recipe on a second task — the MDE
  changed task, recipe, and readout together (M9); the identifying control (recipe-matched
  arm) is the named successor experiment, and the corrected power analysis says it needs
  either more items or a larger registered effect.
- Necessity of second-moment inflation (the frozen-v probe diverged): an Adam variant that
  spares persistent coordinates, run stably, would close the mechanism.
- Why coordinate-leverage rows capture the most gradient (0.40) — the leverage structure of
  the core is doing the capturing, and nothing yet says what those rows mean.

## Compute

≈ 8.3 GPU-h summed from banked `elapsed_s` (artifact-summed, critic m23); ~14 instance-h
wall including failed waves and reruns. Under the 150 GPU-h cap; the P-grid budget was never
spent.

## Artifact registry

`results/tenant_{anchor2,p2_incore,p2_rand,mde_s*,mde2_s*,x_full3,x4,aggregate,aggregate2,
figures,figures2}/…`; freeze tag `tenant-freeze-2026-08-06`; lag banks (in-core + the v4
matched-random reference) at `tenant_x4/out/adamw_s0/lag_bank{,_rand}.npz`.
