# W15 — The Carrier Gate — lab journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> Running log for the W15 carrier-gate study (prereg
> `2026-06-04_w15_carrier_gate_prereg.md`). Append-only **Running log** at the bottom
> (newest entry last); the header sections (Map / Runbook status / Decisions / Launch)
> are kept current. This journal is the single place that says *what we ran, what it
> said, and what is still open* — updated every work session (the
> `project_pi_trajectory_journal` / lineage-journal convention).

---

## 1. One-line thesis

At the cliff rank r*=512 the **energy**-ordered no-retrain graft installs RefCOCO `<loc>`
at `R_cap = 0` (recomputed, `BASELINES_W15.md`). W15 asks, training-free on cached
weights, **(INSTALL)** whether a *function*-ordered selection of r* directions installs
where energy installs 0 — and what the oracle ceiling is — and **(RETENTION)** whether the
forgetting-carrier subspace is *separable* from the install-carrier subspace. The 2×2 of
those two verdicts decides which (if any) cheap gate-3 method is worth funding, at ≈4.3
GPU-h, before spending 30–70 GPU-h training one blind. Most-likely prior: RANK-TAIL ×
COINCIDENT — a sharp, citable negative.

---

## 2. Map — where every W15 artifact lives (and will live)

**Code (committed into this worktree):**

| path | role |
|---|---|
| `infra/pg/w15_carrier.py` | pure-logic science core (laptop-unit-tested): selection grafts, the shared SVD-basis instrument, overlap/null/f_perp, the §6 verdict predicates |
| `infra/pg/tests/test_w15_carrier.py` | the §9.1 offline dry-run gate (21 tests, `pytest`, <1 s) |
| `infra/aws_pg/jobs/_w15_shared.py` | the NEW GPU backward instrument (∂loss/∂W_before) + selection-graft builder + eval; the e4/eq1 spine reused |
| `infra/aws_pg/jobs/w15_preflight.py` | §9.2 fail-fast preflight (5 gates) |
| `infra/aws_pg/jobs/w15_install.py` | §9.4 Stage-0 INSTALL arm |
| `infra/aws_pg/jobs/w15_retention.py` | §9.5 Stage-0 RETENTION arm |

**Research docs (`studies/lineage/paligemma2/research/`):**

| path | role | status |
|---|---|---|
| `2026-06-04_w15_carrier_gate_prereg.md` | the frozen pre-registration | drafted; freeze at §9.3 |
| `BASELINES_W15.md` | §9.0 recomputed comparators (run-id + S3 + SHA) | **PASS** (this session) |
| `2026-06-04_w15_carrier_gate_journal.md` | this journal | iterative |
| `2026-06-XX_w15_result.md` | the result doc (the 2×2 fork + the greenlit/▢-none track) | after §9.6 unblind |
| `2026-06-XX_w15_critic.json` | adversarial critic verdict | after §9.7 |

**Results (`studies/lineage/paligemma2/results/w15/`):** S3 → local pulls, committed at
unblind. Manifest + the `pull_results.sh` command live in that dir's `README.md`. Expected
files: `preflight.json`, `install_pt_metrics.json`, `install_pt_controls.json`,
`retention_pt_metrics.json`, `retention_pt_controls.json`, the `_mix` generality pair, and
each run's `split_audit.json`.

**Figures (`studies/lineage/paligemma2/figures/w15_figures/`):** F1–F6 (prereg §10),
PNG+PDF, generated weight-free from the result JSONs at §9.6/§9.7. Generator:
`infra/pg/w15_figures.py` — ✅ written + validated (F1/F3/F5 test-rendered against the
install smoke metrics; runs on the laptop, no model/GPU). Run at §9.7:
`python -m infra.pg.w15_figures --provenance w15-carrier-gate@ae158c4`.

**Blog tutorial (`studies/lineage/paligemma2/blog/w15_carrier_gate.html`):** a visual
tutorial drafted in a PRIOR session (not by the execution agent). Verified
**illustrative-only** — values are explicitly labeled "Illustrative; values recomputed at
freeze", the verdict chip is an interactive JS demo, and no result numbers are asserted. It
is **kept OUT of the §9.3 freeze commit** (not a prereg artifact, and it carries placeholder
values). **Obligation at §9.7:** swap the illustrative values for the real Stage-0 numbers +
the actual 2×2 verdict before it is published, and commit it then.

**Canonical comparators (remote, read-only via `--profile fuelos`):** the source S3 runs
are listed in `BASELINES_W15.md`'s registry (`e4_capreadout_sweep`, `eq1_r512_topk_s*`,
`w14_arm1_q2_topk_r512_s0`, `w11_legA_controls`, `w11_legA_diagnostic_v3`).

---

## 3. Runbook status (prereg §9)

| step | what | status |
|---|---|---|
| 9.0 | PROVENANCE GATE — recompute `BASELINES_W15.md` | ✅ **PASS** — energy@r*=512 = 0.0 reproduced in two artifacts; comparators a–e pinned |
| 9.1 | OFFLINE DRY-RUN — unit-test the pure logic | ✅ **PASS** — 21/21 on laptop (torch 2.11) |
| 9.1b | pipeline-minus-forward on real data+tokenizers | ⏳ folded into `w15_preflight` first stage (laptop lacks transformers) |
| 9.2 | FAIL-FAST PREFLIGHT (~0.3 GPU-h) | ✅ **PASS** — all 5 gates green (Entry 2); energy@512 R_cap=0, blank-MMLU 0.48→0.29, backward harness 182/182 |
| 9.3 | FREEZE (commit prereg + BASELINES; record SHA) | ✅ **FROZEN at `ae158c4`** (2026-06-04 16:33Z-05) — §6 immutable |
| 9.4 | STAGE-0 INSTALL arm (~2 GPU-h) | 🟢 ready (`w15_install.py`); launch post-freeze |
| 9.5 | STAGE-0 RETENTION arm (~2 GPU-h + ~1 CPU-h) | 🟢 ready (`w15_retention.py`); launch post-freeze |
| 9.6 | UNBLIND-ONCE → the 2×2 fork | — |
| 9.7 | CRITIC-BEFORE-BELIEF + regenerate figures | — |
| 9.8 | STAGE-1 (only if §7 greenlights) | — |

---

## 4. Pre-freeze decisions to confirm (§9.3)

These are grounded design choices baked into the code; ratify (or change) before the freeze
commit, since §6 is immutable after. Recorded here + in `BASELINES_W15.md`.

1. **δ_install = 0.05 R_cap** `[PROPOSED]`. Energy anchor + all matched nulls sit at 0.0, so
   any margin is a pure SESOI on RefCOCO `R_cap`; 0.05 ≈ 0.0175 abs acc ≈ smallest install
   resolvable above 0 at n=1975. Applied on top of the live random-rotation null p95.
2. **Oracle estimator = first-order attribution at the full graft**: `oracle_d = σ_d · u_dᵀ
   G_full v_d`, G_full = ∂(GT-`<loc>` CE)/∂W at the full-graft point (pg_after). This is the
   only budget-feasible faithful "realized marginal contribution" (greedy/LOO over 512 dirs
   × eval set would blow ~2 GPU-h). Only its KILL direction (oracle low) is load-bearing
   (§8-T5: it is an *upper bound*; a low upper bound is conclusive).
3. **k (RETENTION) = #edges for 50% of ‖M‖²_F per matrix** (headline; 25/75% robustness).
   A frozen definition (`energy_topk_count`), no recompute needed.
4. **Prereg §2 wording nit (non-blocking):** the INSTALL estimand line says "W_before's
   right/left singular directions", but §3/§6 and the energy=σ ordering use **ΔW's own** SVD
   directions; the code follows §3/§6 (ΔW-SVD for INSTALL; W_before-SVD for the RETENTION
   M=UᵀΔWV). Worth a one-word prereg fix before freeze for cleanliness.
5. **Cite-verify (§12)** prior-art claims are still `[ASSERTED → VERIFY]`; not load-bearing
   for any kill-threshold, but must be claim-verified before the *result doc*.

---

## 5. Launch commands (paste-ready; all post their JSONs to `s3://…/results/w15_*`)

```bash
# §9.2 preflight (~0.3 GPU-h). Wiring-only check first: append  --args "--smoke"
./infra/aws_pg/pg run infra.aws_pg.jobs.w15_preflight \
    --type g6e.8xlarge,p5.4xlarge --s3-prefix results/w15_preflight --budget-min 45

# --- FREEZE here (§9.3) once preflight is green: commit prereg + BASELINES_W15, record SHA ---

# §9.4 INSTALL arm (pt + mix generality)
./infra/aws_pg/pg run infra.aws_pg.jobs.w15_install \
    --args "--pg-variant base-pt --rstar 512 --seeds 0,1,2 --eval-n 1975 --n-rot 8" \
    --type g6e.8xlarge,p5.4xlarge --s3-prefix results/w15_install_pt --budget-min 200
./infra/aws_pg/pg run infra.aws_pg.jobs.w15_install \
    --args "--pg-variant base-mix --rstar 512 --seeds 0,1,2 --eval-n 1975 --n-rot 8" \
    --type g6e.8xlarge,p5.4xlarge --s3-prefix results/w15_install_mix --budget-min 200

# §9.5 RETENTION arm (pt + mix generality)
./infra/aws_pg/pg run infra.aws_pg.jobs.w15_retention \
    --args "--pg-variant base-pt --seeds 0,1,2 --grad-n 256 --mmlu-per-subject 4" \
    --type g6e.8xlarge,p5.4xlarge --s3-prefix results/w15_retention_pt --budget-min 200
./infra/aws_pg/pg run infra.aws_pg.jobs.w15_retention \
    --args "--pg-variant base-mix --seeds 0,1,2 --grad-n 256 --mmlu-per-subject 4" \
    --type g6e.8xlarge,p5.4xlarge --s3-prefix results/w15_retention_mix --budget-min 200

# pull results → worktree for commit (see results/w15/README.md)
bash studies/lineage/paligemma2/results/w15/pull_results.sh
```

---

## 6. Running log (append newest entry at the bottom)

### 2026-06-04 — Entry 1: prep phase (provenance gate, science core, jobs, review)

**Goal of session:** understand the prereg, stand up the worktree, get the tests /
validations / preflight ready to run.

**Infra map (6 parallel readers).** Confirmed W15 reuses, with near-zero new surface:
`w14_localize.{decoder_keys(182), effective_rank_energy, subspace_AB(inspan=matched-norm
random rotation), _orthonormal}`; `gain_routing.{_svd_fp64, decompose, plant_*}`;
`diff_harvest.build_pair("base-pt"/"base-mix")`; `e4_capability.{_build_edit_family
(already does rank-k SVD grafts; K_SWEEP=(8,32,128,512,1024)), _set_decoder, _generate,
_score_task, _split_audit}`; `text_eval.mmlu_blankimg`; `diff_metrics.bootstrap_ci`;
`lm_feature_drift.bh_fdr`. The one genuinely-new thing W15 needs is a **backward** pass —
e4/eq1/mmlu all forward in `inference_mode`; nothing computes ∂loss/∂W. Built that in
`_w15_shared.decoder_weight_grad`.

**§9.0 provenance — PASS.** Recomputed all five comparators from canonical S3 artifacts
(`--profile fuelos`; the laptop's default creds are a different AWS account → use fuelos):
- energy-order R_cap @ r*=512 = **0.0** (`e4_capreadout_sweep` rank512; corroborated by
  `eq1_r512_topk_s0` init_eval `no_retrain_rank_k`). Premise holds — the cliff reproduces.
- full-rank install ceiling = **0.797** (rank1024 no-retrain; CEILING acc 0.350).
- cliff rank r* = **512** (R_cap=0 at 8/32/128/512; 0.797 at 1024). RefCOCO-`<loc>`-specific:
  TextVQA energy-order installs fine (rank512 R_cap=1.42).
- W14 R_eff over the 182 matrices = **[713, 2214]** → all ≥ r*=512, so the matched-norm
  random-rotation null (inspan) is constructible on every matrix.
- W11-A MMLU FLOOR **24.68%** / BEFORE **51.67%** (text-only); blank-image BEFORE 48.83 /
  AFTER 23.86 (forgetting genuine in-distribution).
Written to `BASELINES_W15.md` with run-ids + S3 paths + SHA 1badf85.

**§9.1 offline dry-run — PASS.** Wrote `w15_carrier.py` (mirrors `w14_localize.py` house
style: fp64, heavy-imports-in-fn, fail-loud) and `test_w15_carrier.py`. **21/21 green** on
laptop: planted O≈0/1; permuted-null ≈ k/N (and the at-scale hypergeometric pooled null);
M=UᵀΔWV round-trip <1e-10; direction_scores recovers a planted carrier; selection graft ≡
e4 rank-k on the energy ordering; the §6 verdict predicates.

**Jobs — written, compile, import-resolve.** `_w15_shared.py`, `w15_preflight.py` (5 gates:
swap / fp64-instrument / energy-cliff-reproduction / forgetting-direction / backward-harness
smoke), `w15_install.py`, `w15_retention.py`.

**Adversarial review — 0 defects.** 3 reviewers (116 tool-uses) verified the jobs against
the *real* infra signatures + prereg §6, each finding independently refuted-or-confirmed.
Zero blockers/majors/minors. My own manual checks agreed on the high-risk points:
`lm.get_parameter("layers.…")` is valid (LM submodule exposes `.layers`); `_set_decoder`
arg roles; `build_pair` unpack order; `mmlu_blank_ce` reads `logits[:,-1,:]` = −logP(letter);
`direction_scores` = diag(UᵀGV); numpy `hypergeometric(ngood,nbad,nsample)` order.

**Open / next:**
- (a) Ratify the §4 pre-freeze decisions; apply the §2 wording fix to the prereg.
- (b) Launch §9.2 preflight; confirm all 5 gates green (esp. G3 energy R_cap≈0 reproduces
  end-to-end, and the per-SVD timing that sizes the INSTALL rotation-null budget).
- (c) FREEZE (§9.3): commit prereg + BASELINES + this journal + code; record the freeze SHA
  into `BASELINES_W15.md` and the prereg.
- (d) Stage-0 INSTALL + RETENTION (pt, then mix).

### 2026-06-04 — Entry 2: §9.2 preflight GREEN (two bugs found + fixed)

**Outcome: PREFLIGHT_OK=True, all 5 gates pass at full n** (instance i-0a6845ab26de0356a,
g6e.8xlarge L40S, torch 2.12, eval_n=300, mmlu n_per_subject=2):

| gate | result |
|---|---|
| G1 swap | ok (decoder Δ>0, embed/vision/proj PG-identical, forward finite) |
| G2 fp64 instrument | ok — recon=**4.02e-15**, graft≡rankk=**0** (exact), plant gain/route/oos=1.0, O(id=1.0,disj=0.0) |
| G3 energy cliff | ok — FLOOR=0.0, CEILING=**0.330**, **energy@512 R_cap=0.0, emit=0.0** (premise reproduced; CEILING≈canonical 0.350) |
| G4 forgetting | ok — blank-MMLU BEFORE=**0.4825** > AFTER=**0.2895**, gap +0.193 (BEFORE≈W11-A cached 0.4883) |
| G5 backward harness | ok — refcoco_ce=32.73, **182/182 matrices get gradient**, direction_scores finite |

The two reproductions that matter: **energy@r*=512 installs exactly 0** (the design premise,
now confirmed on our own pipeline, not just the cached artifact) and the **blank-image MMLU
forgetting direction** (0.48→0.29). The **new backward instrument** (the only genuinely-new
code) produces finite per-matrix gradients across all 182 decoder matrices.

**Two bugs found + fixed during preflight (the point of a fail-fast gate):**
1. **Device mismatch in `selection_graft`** (cuda base_sd + cpu SVD factors). Crashed G3 twice.
   Fixed at the call site (graft on CPU) AND hardened `w15_carrier.graft_from_indices` to unify
   every factor onto `W_before`'s device (device-agnostic). Offline tests still 21/21.
2. **G4 threshold too tight for small n** — the absolute floor `BEFORE>0.35` failed at the smoke's
   57-item MMLU (0.316) even though the forgetting *direction* was correct. Replaced with a
   **directional-margin** gate (`BEFORE > AFTER + 0.05`), the actual W11-A reproduction; passes
   cleanly at full n (gap 0.193).

Process notes: a phantom "v2 crash" was the monitor reading a *stale* job.log on a reused
s3-prefix during the new instance's boot — fixed by using fresh prefixes per attempt. A launch
hit `VcpuLimitExceeded` because the prior smoke instance was still draining (holds the 32-vCPU
G quota 3–7 min, gotcha 13); a drain-wait + retry loop handled it. Total preflight spend ≈ 3
short g6e.8xlarge runs, each self-terminated.

→ §9.2 GREEN. Proceeding to §9.3 FREEZE.

### 2026-06-04 — Entry 3: Stage-0 INSTALL arm (pt) — I-RANK-TAIL (seed-stable)

**INSTALL base-pt, full scale (eval_n=1975, grad_n=256, n_rot=8, 3 seeds) → `I-RANK-TAIL`,
seed_stable=True.** (`results/w15/install_pt_metrics.json`; run `w15_install_pt`.)

| selection | R_cap @ r*=512 |
|---|---|
| energy | 0.0 |
| **oracle** (privileged ceiling) | **0.0** (emit 0.0) |
| leverage (×3 seeds) | 0.0 |
| whole-loss / LoRA-GA (×3 seeds) | 0.0 |
| random-rotation null (8 draws) | mean/p5/p50/p95 all 0.0 |

Anchors reproduce canonical exactly: FLOOR 0.0, **CEILING 0.3499** (= e4_capreadout_sweep),
ceiling_emit 0.936. Full-rank install ceiling = 0.797 (BASELINES comparator b). base↔after
leverage rank-corr = **0.125** across seeds (low → the base leverage map is non-resolving, §8-T2,
as expected since FLOOR emits no `<loc>`). `oracle_full_ce=9.11` — the oracle gradient came from
a real, non-degenerate GT-`<loc>` signal at the full graft, yet its top-512 directions install 0.

**Reading.** At r*=512, *no* selection of ΔW directions installs the RefCOCO `<loc>` capability —
not energy, not leverage, not whole-loss, and crucially **not the oracle** (the best-possible
r*=512 selection, privileged info). The capability is **rank-tail-irreducible**: full-rank
(1024) installs 0.797, but any 512 directions install 0. This *sharpens* the graft-cliff finding
(GraftLM): the cliff is rank-tail, not order-dependent. **→ the cheap install-method track
(function-graft ladder) is dead; INSTALL Stage-1 is NOT greenlit.** (Disclosed bound, §8-T4: this
is a first-order-attribution oracle; "best *first-order* r*=512 selection is dead.")

**Generality (base-mix) — REPRODUCES.** `I-RANK-TAIL`, seed_stable, despite a much larger
ceiling (PG2-mix RefCOCO **0.610** vs pt 0.350). energy R_cap=0.015 (≈floor, within δ=0.05),
**oracle R_cap=0.0**, leverage/whole-loss=0, null=0, base↔after rank-corr 0.127. So the cliff is
rank-tail-irreducible on **both** ΔW axes. (`results/w15/install_mix_metrics.json`.)

Nuance for the writeup: on mix, energy (0.015) > oracle (0.0). The "oracle" is a *first-order
attribution* selection (σ·uᵀG_full v at the full graft), not a strict exhaustive upper bound, so
it can underperform energy when the attribution is uninformative (the §8-T4 caveat, concrete). Both
sit within δ_install of the zero null, so the conclusion holds; the honest claim is **"no first-
order r*=512 selection installs"** — a true exhaustive oracle is intractable (disclosed).

**INSTALL arm verdict (both axes): I-RANK-TAIL.** RETENTION arm next.

### 2026-06-05 — Entry 4: Stage-0 RETENTION + the 2×2 unblind → RANK-TAIL × ANTI

**RETENTION (pt + mix), full scale → R-ANTI, seed-stable.** O(forget,install) @ k=50% =
0.339 (pt) / 0.342 (mix), ≫ permuted-null p5 0.119, BELOW magnitude controls 0.382/0.384
(function beyond magnitude). f_perp(install) = 0.81 (install carrier ~81% out-of-span).
k-robustness: R-ANTI at k=50%/75%, R-INSTRUMENT-NULL at k=25% (top edges magnitude-dominated).
(`results/w15/retention_{pt,mix}_metrics.json`.)

**The 2×2 fork: RANK-TAIL × ANTI** — both cheap gate-3 backbone methods dead (the prereg's
predicted most-likely outcome). Result doc: `2026-06-05_w15_result.md`. Figures: F1–F5 rendered
weight-free both axes. Stage-1 NOT greenlit → stop at the principled negative.

**Process milestone:** the retention arms ran as a **2-step server-side pipeline**
(`jobs/pipeline.py`), and the completion was detected + handled **autonomously** by the new
launchd reconciler (16:00:07Z reconcile rc=2 → headless `claude -p` pulled+ack'd+reported,
16:00:36Z done) — with no interactive session watching. The 11h-silent-idle failure mode that
bracketed this study is now closed (see `aws-pg` SKILL.md "NEVER-MISS orchestration"). Two CUDA
OOMs were fixed mid-run (pg_after on GPU; MMLU 5-shot long-seq backward at batch>1).

### 2026-06-05 — Entry 5: §9.7 critic fold → result final; §9.8 STOP

Adversarial critic (15 agents, 3 attack dims × verify; `2026-06-05_w15_critic.json`): **0
confirmed fatal/major** (raised 16, verified 12). 4 precision/framing minors folded into the
result doc: (1) rescope the headline from "rank-tail-irreducible" → **"irreducible by first-order
in-span r* selection"** (the oracle is first-order + in-span; f_perp=0.81 ⇒ it can't see the
out-of-span carrier; exhaustive/second-order oracle not run); (2) same first-order scoping for the
generality claim; (3) note the forget-gradient seed-invariance + the Stage-1 strengthening (3
disjoint MMLU hold-outs); (4) sharpen IFF framing — preventive (a saved loss), not a measured win.
Verdict **RANK-TAIL × ANTI unchanged**; figure verdict-labels unchanged → no figure regen.

**§9.8: STOP at the principled negative** — no Stage-1 track greenlit. W15 runbook §9.0–9.8
executed end-to-end. Deliverable: the cheap gate-3 backbone methods are dead (cheap-install by
first-order reordering AND insulation by separable subspace), at ≈4 GPU-h, redirecting gate-3.
**Gate sealed (formal documentation):** the blog companion `blog/w15_carrier_gate.html` finalized
with the measured numbers + the rank-tail×entangled verdict + the STOP decision (teaching figures
stay illustrative; the Result section is the real Stage-0 values, all matched vs the metrics). And
**BH-FDR tabulated** (`results/w15/w15_fdr.json`): the §6 gate was invoked `fdr_ok=True`; the
post-hoc family-wise correction confirms 6/6 R-ANTI tests survive q=0.05 (O≈0.34 vs a near-zero-
variance pooled null) and INSTALL has no positive effect to reject — no verdict changes.

**Orchestration epilogue:** the ~4h post-completion idle (jobs ended 16:00, agent re-engaged
19:56 only on user prompt) was a SECOND, distinct failure from the overnight one: the launchd
reconciler handled the *job* (separate headless agent) but nothing re-invoked *this* session,
which had ended its turn with no armed trigger. Fix: a session-side heartbeat (re-armed each turn
while work is outstanding) re-invokes this session every ~4 min; the durable version is a
harness-managed `/loop`/ScheduleWakeup. Two layers now: session heartbeat (live-session idle) +
launchd reconciler (no-session). Rule recorded.
