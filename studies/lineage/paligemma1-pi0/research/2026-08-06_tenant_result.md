# TENANT — result (PRE-CRITIC DRAFT)

Status: draft awaiting the different-model critic. Prereg:
`2026-08-06_tenant_program_spec.md` (frozen sha 574b1ea3, tag `tenant-freeze-2026-08-06`);
journal: `2026-08-06_tenant_journal.md`; formal numbers:
`results/tenant_aggregate/out/metrics.json`; figures `results/tenant_figures/out/` (f1–f6).

## Question

Does the PRAGNANZ in-core placement anomaly survive its boring explanations out of task
(Wing P), and which registered mechanism freezes the inherited core under fine-tuning
(Wing X)?

## Setup (one paragraph)

Wing P: the anomaly's exact recipe (P2: bit-exact reruns of the banked cells) on the PG1 VLM,
cococap, r512 adapters with the 18 q_proj B-factors gradient-confined (A-TENANT-1: Adam's
elementwise preconditioner leaves any subspace, so confinement is of the GRADIENT; the leak
census is banked) to {inherited core, leverage-matched random (the confound-killer sampler,
P1-validated on the real 0.77-spike profile), Haar random} at k=32, 2 seeds, endpoint
forced-choice on 400 sealed confirmation items (anchor gate re-run: 4/4 tasks valid,
including refcoco's seg checkpoint on the fc readout). Wing X: fp32 full-FT instrumented
replays (1.98B trainable, 500 steps, textvqa), AdamW vs loss-progress-matched SGD+momentum
(pilots picked lr 1e-2/3e-3), logging per-step in-core gradient/displacement shares vs
matched-random, raw step components at L5/L9/L14, and the head-sliced q/k product index.

## Results

**Result 1 (MDE).** In-core placement does not transfer to cococap: endpoint accuracy
0.8405/0.8405 (seeds) vs leverage-matched 0.8532/0.8456 and random 0.8557/0.8506 — all four
in-core contrasts have negative point estimates with CIs straddling zero (member p 0.9412 /
0.9616, one-sided worst-of-seeds; detectable-effect floor ≈ +0.06 printed at freeze). **The
pre-registered task-specificity branch fired: the PRAGNANZ anomaly is scoped to its original
task, and Wing P closed at the MDE** (the frozen §3 rule; the full P-grid never ran, m=2 of
7 disclosed in the family).

**Result 2 (capture ≠ conversion).** The Q5 rider makes the non-transfer sharp: the core
subspace captures 0.263/0.268 of the adapter-B gradient share — 16× the random arm's
0.016, ERLANGEN's gradient ratio reappearing in adapter space — and the leverage arm
captures even more (0.401). None of the captured signal converts to endpoint advantage on
cococap. Gradient occupancy of the core is not task value.

**Result 3 (mechanism: Adam-suppression).** The core freeze is the optimizer's work. Under
AdamW, the in-core gradient/displacement ratios reproduce ERLANGEN at both seeds
(16.13×/0.191 and 16.50×/0.201 vs the banked 16.25×/0.201). Under loss-matched SGD+momentum
the same core moves at **13.05/13.98× matched-random** — the kill condition ("SGD replicates
the freeze") does not fire. **H_adam-suppression is SUPPORTED: persistent in-core gradient
inflates Adam's second moment, shrinking effective steps exactly where the gradient
concentrates.**

**Result 4 (mechanism: take-revert killed).** In-core step lag-1 autocorrelation is +0.90 to
+0.96 at every probed layer, both optimizers, both seeds — the registered take-and-revert
signature (strongly negative lag-1) is absent; steps into the core are persistent.
(Disclosure TN-E8: the matched-random lag reference was not banked; the verdict is
sign-based and does not require it.) The persistence also explains SGD's super-gradient
displacement share: momentum accumulates coherent directions quadratically, while Adam's
per-coordinate normalization suppresses exactly those coordinates.

**Result 5 (mechanism: q/k pairing-cancel unsupported).** The head-sliced product-space
cancellation index is 0.746/0.751 (Adam) and 0.911/0.923 (SGD) — far from the ≈0
pairing-cancel signature. Steps are not functionally cancelling in W_qᵀW_k.

**Result 6 (instrument findings that outlive the program).** (a) **A-TENANT-1:** Adam's
elementwise preconditioner carries subspace-seeded adapters off their span (leak 0.87–0.90
by mid-training; the random arm leaks least, 0.17) — **PRAGNANZ M5's placement arms were
gradient-confined, not parameter-confined** (its cells reproduce bit-exactly; the scope note
applies to any successor using that construction). (b) The leverage-matched sampler is a
validated instrument (profile err ≤ 0.019 on the real 0.77-spike core profile,
Haar-conditional by construction and by test). (c) The anchor gate found refcoco's fc
criterion VALID (d = +0.4775 [+0.4225, +0.5325]) — the seg checkpoint transfers
box-selection on the forced-choice readout.

## Prediction grid (spec §10, filled 1:1)

| # | quantity | observed | verdict |
|---|---|---|---|
| 1 | MDE in-core vs {leverage, random}, task 2 | all tie (p 0.94/0.96; negative point estimates) | **task-specific** |
| 2 | full grid H_tenant | not run (frozen branch 3 at the MDE) | **dies at the MDE, disclosed** |
| 3 | top-σ / other-layer arms | not run (Wing-P closure) | not adjudicated |
| 4 | collateral | census only: arm ppl 32.7–37.0 (band, no test) | not adjudicated (Wing-P closure) |
| 5 | rank sweep | not run | not adjudicated |
| 6 | SGD-vs-Adam in-core displacement | 0.19/0.20 → 13.0/14.0 | **suppression (mechanical)** |
| 7 | q/k product cancellation | index 0.75–0.92 | **not pairing-cancel** |
| 8 | lag-autocorrelation | +0.90..+0.96 | **not take-revert (persistent)** |
| 9 | Q5 association | capture 16× with zero conversion (census) | **no association out-of-task** |
| 10 | power floors + gates + VOIDs | N2 printed pre-freeze (0.99/0.95 at +0.11; floor +0.06); anchor 4/4; P1/P2/P4/P5 green; no VOIDs fired | enumerated |
| 11 | defect ledger | TN-E1..E8 + A-TENANT-1 (below) | reported |

## Defect ledger

| id | defect | caught by | fix |
|---|---|---|---|
| TN-E1 | refcoco pool 1975 < 4000 requested | anchor smoke | per-task n_total |
| TN-E2 | module map built pre-attach lacked `.B` | P smoke | rebuild post-attach |
| TN-E3 | full-matrix qk product vs the head-sliced contract (MQA) | X smoke | 8-head slice vs shared k |
| TN-E4 | unscorable fc items crashed vs the plenum None contract | anchor full n=400 | NaN-in-place + both-scorable pairing |
| TN-E5 | warmup lr=0 at step 0 → zero-dW reduction crash (smoke's warmup rounded to 0) | X full step 0 | None-log zero-dW steps |
| TN-E6 | sampler orthonormality atol 1e-8 rejects banked fp32 bases (offline gate used fp64 synthetics) | both MDE pipelines | atol 1e-5 + reorthonormalize; re-verified on the real profile |
| TN-E7 | relative pilot path vs the pipeline's absolute --out | X v2 | absolute /work path |
| TN-E8 | matched-random lag reference not banked | aggregate authoring | disclosed; the take-revert verdict is sign-based |
| A-TENANT-1 | spec's P3-as-assert assumed parameter confinement; Adam provably leaks any subspace (CLEAVE A-6) | P smoke2, pre-freeze | P3 → census; estimand relabeled gradient-confined |

## What we don't know

- Why the anomaly holds on the MMLU/SAV-shell task and not on cococap — the original-task
  mechanism (what in-core capture converts INTO there) is unlocalized; the SAV recipe's
  deterministic harness makes a targeted follow-up cheap.
- Whether Adam-suppression is sufficient as well as necessary (an Adam variant that spares
  persistent coordinates — e.g., momentum-only or sign-free preconditioning — would test
  sufficiency directly; not run, priced for a successor).
- The leverage arm's higher capture (0.401) with equal endpoint — the core's leverage rows
  carry even more gradient than the core itself; unexplained, banked.

## Compute

≈ 19 GPU-h summed from banked elapsed (anchor 2 runs 0.9; smokes ~1.5; P2 pair 2.7; MDE 6
cells ≈ 7.5; X 4+1 pipelines ≈ 5.5; CPU aggregate/figures excluded) — well under the
150 GPU-h cap; the P-grid budget was never spent (Wing-P closed at the MDE).

## Artifact registry

`results/tenant_{anchor2,p2_incore,p2_rand,mde_s*,mde2_s*,x_full3,aggregate,figures}/…`;
freeze tag `tenant-freeze-2026-08-06`; every cell's metrics.json carries provenance; the
lag banks at `tenant_x_full3/out/*/lag_bank.npz`.
