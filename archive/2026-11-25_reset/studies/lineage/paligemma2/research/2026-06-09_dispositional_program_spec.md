# Dispositional-layer program — W16 · W17 · W18 · SAV-π (program spec)

> **Status: PROGRAM SPEC — not a frozen prereg. Nothing here carries confirmatory weight.**
> Each workstream freezes its own §9-gated prereg (per the house style: frozen prereg → harness
> critic → freeze tag → controls → unblind once → result critic → fold) before any GPU run.
> This document fixes the *questions, estimand forms, decision-rule forms, sequencing, organization
> standard, and reuse ledger* so the per-workstream preregs only have to instantiate thresholds on
> control data — never invent structure after seeing data.
>
> **Provenance.** Written 2026-06-09 on worktree `../ntm-frozen-gemma-dispo`, branch
> `dispo/program-spec`, base `origin/main @ d9bd6b0` (post-PR#68: W15, XGEN, VLAT merged). Code
> surfaces cited in §9 were verified against this tree on this date; they must be **re-verified at
> each workstream's freeze** (code drifts; verify, don't transcribe).
> Parent docs: `2026-06-03_w14_result.md` (H_deletion · H_distributed · H_subspace-privileged ·
> no-cheap-repair), `2026-06-05_w15_result.md` (carrier entanglement), VLAT/XGEN results
> (`../paligemma1-pi0/research/`), `2026-05-31_conceptual_lessons.md` (encoded-vs-used),
> and the 2026-06-09 dispositional-layer literature survey (44 claim-verified findings; survey
> report archived by the operator — citations re-verified per §3.7 before entering any prereg).

---

## 0. Mission tie-in — the one question

The program to date measures **manifest capability**: `C_T(M, budget = 0)` — what the model scores
*now*, with the W11-A/W14/VLAT verdicts all taken at zero edit budget (the prompt-space recovery
battery is the budget-0 boundary case). The mission ("what does fine-tuning preserve, and can the
preserved part be reused?") prices something this never measured: **latent capability** —

```
C_T(M, type, b) = best score on task T reachable from model M
                  within edit budget b of a given budget TYPE
                  type ∈ { prompt, params/rank, data, steps }
```

Existing results are points on this object: prompt-budget (W14-R: ~0 recovered), data-free
rank-budget (GraftLM/E-Q1 cliff; W14 arm-3 near-full-rank restore). The **data axis — the one the
reuse economics actually price — has never been measured**, here or (per the survey) anywhere on a
production lineage. Four workstreams close this:

| ws | codename | question (one line) | study home |
|---|---|---|---|
| **W16** | dispositional audit | is the "MMLU at chance" zero real under continuous readouts, and does it survive zero-gradient resurrection probes (quantization / weight noise)? | `paligemma2/` |
| **W17** | recovery surface | what is `C(M_pt; rank, data)` for the deleted text capability — the relearning curve and its budget surface? | `paligemma2/` |
| **W18** | cross-regime depth audit | does incidental fine-tuning forgetting sit deeper on the recovery surface than *engineered* unlearning? | `paligemma2/` (+1 external system) |
| **SAV-π** | savings along the lineage | is latent capability **conserved or consumed** along `gemma-2b → PG1 → π0 → π0.5`? does representation overlap *predict* relearnability (arm B)? | `paligemma1-pi0/` |

**Why this order (information-per-GPU-h + risk retirement):** W16 can re-scope every downstream
estimand for ~5 GPU-h (a metric-induced zero turns "relearning" into "resurfacing"; a quantization
recovery would overturn W14's H_deletion). W17 validates the relearning instrument on the system
where everything else is already measured and produces the program's unifying artifact. W18 reuses
the W17 harness verbatim. SAV-π is the biggest scientific prize but depends on a validated
instrument and the XGEN/VLAT shells. SAV-B needs SAV-A's curves. **DAG:**

```
W16 ──gate──▶ W17 ──harness──▶ W18        (W18 ∥ SAV-A after W17)
                └────harness──▶ SAV-A ──▶ SAV-B
```

This program does **not** replace the existing queue (N5a remains the π-study's GPU control for
the geometry track; Q5/P3 unaffected).

---

## 1. Competing hypotheses & program-level falsification table

Strong-inference pairs; each workstream's prereg carries the operational version.

| # | hypothesis | killed by (primary readout) |
|---|---|---|
| H_zero-real | the PG2 text-QA zero is a genuine behavioral zero | W16-A: mean logprob margin / AUC above the floor band ⇒ the zero is metric-induced (mirage-class) |
| H_deletion (carried from W14) | the loss is a weight-level overwrite, not low-magnitude suppression | W16-B/C: any quantization or noise level restores `S_text` above the base-side probe band ⇒ suppression term existed ⇒ W14 H_deletion revised |
| H_savings | the deleted capability relearns far cheaper than the no-prior floor (latent capability survives) | W17: capability-data relearning curve statistically indistinguishable from the **random-decoder ladder** at all n ⇒ no savings ⇒ latent capability consumed at hop 1 |
| H_displacement | "relearning" is mere re-normalization: generic text (zero QA content) restores it | W17 retain-only arm ≈ shuffled-label floor ⇒ displacement killed; retain-only ≈ capability-data curve ⇒ displacement confirmed (and "deletion" re-graded) |
| H_deeper-than-engineered | incidental forgetting needs a larger restore budget than engineered unlearning | W18: the engineered system needs an equal-or-larger normalized budget to reach the same `S_recover` ⇒ killed |
| H_conserved vs H_consumed vs H_collapsed | latent capability along the chain: flat savings / monotone decline / at-floor for the policies | SAV-A pre-registered ordering test on per-checkpoint savings; each outcome excludes the other two |
| H_repr-predicts-latent | representation overlap predicts relearn cost beyond weight-space baselines (L2 / mode-connectivity) | SAV-B: representation metrics add no out-of-sample predictive power over the L2/LMC baselines ⇒ killed (and the "green lights" stay functionally meaningless at every radius) |

Every hypothesis above names a result that kills it; several pairs are mutually exclusive on one
readout. If W16 kills H_zero-real or H_deletion, downstream preregs are re-scoped **before**
freezing (documented in the program journal — never silently).

---

## 2. Shared estimand framework (instantiated per workstream)

The five ICH-E9 attributes every workstream prereg must state, with the program-wide defaults:

- **Population.** MMLU items (14,042), sha1-bucketed via the existing `split_bucket`/
  `subset_by_hash` machinery into a **discovery half** (threshold calibration, grid exploration)
  and a **sealed confirmation half** (headline, measured once, BH-FDR). Eval economics: grid cells
  read a fixed 2,000-item discovery subset; **decision cells** (pre-named per prereg) read the full
  confirmation half once.
- **Contrast.** Checkpoint (or probe condition, or relearn-budget cell) vs that system's **own**
  base ceiling and random-decoder floor — never another system's numbers (firewall, §3.6).
- **Variable / instrument identity.** Primary: `infra/pg/text_eval.py::mmlu_accuracy` (5-shot,
  single-token A–D scoring, gemma tokenizer — the W11/XGEN/VLAT instrument) run through the
  swap-back shell of the relevant generation (`infra/pg/swap_back.py::assemble_swapback_model` for
  Gemma-1; the PG2 W11-A shell for Gemma-2, re-verified at W16 freeze). Alignment key: the per-item
  hash already used by `subset_by_hash`. Corroborating: `clean_text_perplexity` (wikitext-2-raw).
  W16-A adds per-item **logprob margin** (logp(correct) − max logp(distractor)) and Brier score —
  same forward pass, no new model code.
- **Intercurrent events.** OOM / quota / re-run: unique `--s3-prefix` per attempt (infra lesson:
  stale STATUS fools the watcher); a crashed cell re-runs whole; no partial-cell numbers.
- **Summary measure.** `S_recover ≡ s_text(c, base, floor)` (the existing normalized score,
  `swap_back.py::s_text` / `boot_s_text`), with paired-bootstrap 95% CIs on every reported number.
  Curve-level summaries: `n_half` (interpolated samples to `S_recover ≥ 0.5`) and curve AUC;
  surface summaries defined in W17.

**Budget-type definitions (program-wide, frozen here):**
- *prompt*: W14-R transform battery (closed; reused as the budget-0 row).
- *params/rank*: trainable-parameter count of a hand-rolled rank-r adapter (`eq1_trained_adapter`
  convention: W + A·B, **not peft** — peft is absent from the AMI and cannot do SVD init).
- *data*: number of distinct supervised QA examples seen (epochs fixed by the frozen recipe).
- *steps*: optimizer steps (reported, not a primary axis — confounded with data at fixed batch).
- The **primary budget for all relearning arms is the rank-512 adapter** (fits L40S-48GB for both
  generations; uniform across W17/W18/SAV so curves are comparable). Full-FT is a secondary column
  at pre-named cells only, if instance quota allows. *(The survey's sampling-compute axis is out of
  scope: 4-way MC makes pass@k degenerate; W16-A's continuous margin is the correct re-read here.)*

**Training-recipe discipline.** Each workstream freezes ONE adapter recipe (LR, schedule, epochs,
batch) on its **positive control** before unblinding any contrast cell; the eq1 operating point is
the starting candidate, re-validated per workstream, never assumed.

---

## 3. Organization standard (MANDATORY — follows the repo's global structure)

The repo's layout is the contract. Science modules live at importable paths, jobs at the launcher
path, artifacts split between lightweight in-repo JSON and durable S3. Per workstream `<ws>` ∈
{w16, w17, w18, sav}:

**3.1 Code.**
- Pure science (no AWS/Modal imports, unit-testable): `infra/pg/<ws>_*.py`
  (e.g. `infra/pg/w16_probes.py`, `infra/pg/relearn.py` shared by w17/w18/sav).
- Job entrypoints, one per runbook stage, following the existing convention:
  `infra/aws_pg/jobs/<ws>_{preflight,controls,unblind,figures}.py` (+ `<ws>_<arm>.py` where a
  stage has heavy arms, as `w14_arm{1,2,3}.py` did).
- Weight-free dry-run tests: `infra/pg/tests/test_<ws>_*.py` — pure-logic gates (quantizer
  round-trip, adapter shape/init, hash-split determinism, decision-rule truth table on synthetic
  inputs) runnable on a laptop in seconds; **green before freeze** (distinct from the runtime
  preflight, which reproduces a cached number on real weights).
- Execution: AWS `pg` launcher only (no Modal — credits exhausted; never local). CPU-only stages
  (fits, figures) go to r-family per the standing quota note.

**3.2 Research docs** (in the owning study's `research/`):
- `YYYY-MM-DD_<ws>_prereg.md` (frozen; freeze tag `<ws>-<slug>-prereg` + commit SHA + UTC),
  `..._<ws>_journal.md` (append-only: runbook DAG + live status + dated entries, every number
  pointing at its artifact), `..._<ws>_result.md` (§9.6/§9.8 deliverable), `..._<ws>_critic.json`
  (+ synthesis md). W16–W18 live in `studies/lineage/paligemma2/research/`; SAV-π in
  `studies/lineage/paligemma1-pi0/research/`.
- One program-level journal: `2026-06-09_dispositional_program_journal.md` (gates, re-scopes,
  cross-workstream decisions). Created at W16 freeze.

**3.3 Numbers.** Every reported number lives in `results/<ws>/metrics.json` (repo root, the
XGEN/VLAT convention) with run-id + S3 path + input SHA; controls in `results/<ws>/controls.json`.
Bulky raw JSONs (per-item tables, ladders) go to S3
(`s3://pg-lineage-769063704696/results/<ws>_<stage>/`, unique prefix per attempt) with the
metrics.json carrying their keys + hashes. Per-cell relearning outputs are machine-readable
(one row per {checkpoint, arm, rank, n, seed, split} with the alignment-key hash of the eval set).

**3.4 Figures.** `studies/lineage/<study>/figures/<ws>_figures/` + `fig_index.json` (the XGEN
pattern). Weight-free-from-JSON (`<ws>_figures.py` reads metrics.json only). One claim per figure;
every figure backed by a number + CI + null **in metrics.json**; null/baseline overlaid in-panel;
provenance footer (run id · commit SHA · input hash · DISCOVERY/CONFIRMATORY tag); PNG + PDF,
colourblind-safe, `bbox_inches="tight"`.

**3.5 Baselines.** No baseline number is ever quoted from prose or this spec. Before any
comparison: `python scripts/compute_baselines.py > docs/BASELINES.md`, cite file + commit SHA.
Workstream-local comparators (base/floor MMLU, base-side probe bands) are recomputed by
`<ws>_controls.py` into `results/<ws>/controls.json` and rendered to
`research/BASELINES_<WS>.md` (the W15/XGEN pattern).

**3.6 Firewalls.**
- Generation: W16–W18 are Gemma-2 (26L); SAV-π is Gemma-1 (18L). Numbers never cross; verdict
  labels only.
- Cross-system (W18): the external unlearned system is compared **only** via its own-normalized
  `S_recover` curve and a pre-registered ordinal verdict; no external number becomes a threshold.
- Published numbers (survey papers, Donoway curves) are **never** thresholds or decision-rule
  inputs (the XGEN V1 near-miss rule).

**3.7 Cite-verify gate.** External claims entering any prereg/result doc need claim-level
verification at write time. Already claim-verified in the 2026-06-09 survey (re-verify mapping on
use): quantization-resurfacing (arXiv:2410.16454), noise-injection (arXiv:2412.01784),
retain-only relearning + L2/LMC predictors (arXiv:2505.22310), mirage (arXiv:2304.15004),
effective-data-transferred (arXiv:2102.01293), rectified scaling law (arXiv:2402.02314),
EDL (arXiv:2601.04728), RTT (arXiv:2410.08827), 16-step tampering (arXiv:2502.05209).
**Flagged UNVERIFIED — must clear the gate before first citation:** Donoway et al.
(OpenReview Dkgx2pS4Ww), Conjugate Prompting (arXiv:2309.10105).

**3.8 Git.** One branch per workstream (`w16/dispositional-audit`, `w17/recovery-surface`,
`w18/depth-audit`, `sav/lineage-savings`), own worktree per agent, commit **specific files only**,
PR per workstream, study README status table updated in the result PR. Re-runs of a stage never
overwrite a prior S3 prefix.

**3.9 Statistics (program-wide).** Paired bootstrap CIs (≥2,000 resamples) on every number;
BH-FDR across each workstream's confirmation-half test family; ≥3 seeds wherever a number is
stochastic (adapter init, noise draws, data subsampling) — seed-instability is a non-result;
thresholds frozen pre-unblind on control data only; no post-unblind rule swap (mis-specifications
are disclosed, not rewritten).

---

## 4. W16 — dispositional audit of the deletion verdict

**Question.** Two cheap attacks on the program's headline, using the field's newest tools, before
anything is built on it: (A) is the behavioral zero real or metric-induced? (B/C) is the loss a
small-magnitude suppression term that zero-gradient perturbations undo?

**Design (one GPU session, inference-only, all arms share forwards where possible).**
- **Arm A — continuous readout.** Re-run the W11-A AFTER/BEFORE/FLOOR evals capturing per-item
  logits; report mean logprob margin, Brier, and rank-of-correct distribution. *(pass@k is
  deliberately excluded: degenerate on 4-way MC.)*
- **Arm B — quantization probe.** Fake-quantize the adapted decoder weights in place (per-channel
  absmax round-to-grid at int8 and int4; plain torch, no bitsandbytes dependency — the no-peft
  precedent), re-run `S_text`. Same probe applied to the **base** decoder calibrates the band.
- **Arm C — noise probe.** Per-tensor relative Gaussian noise, σ ∈ {1e-3, 3e-3, 1e-2, 3e-2} ×
  per-tensor std, ≥3 seeds each; same base-side calibration.

**Estimand.** Population §2; contrast = probed-AFTER vs unprobed-AFTER; variable = `S_text` (+
margin for Arm A); summary = recovery Δ with bootstrap CI, and for B/C the **max-over-grid**
statistic with a base-side max-calibrated null band (multiplicity handled in the null, not by
pretending one cell was pre-chosen).

**Frozen-rule forms** (thresholds instantiated at prereg from the base side / floor only):
- A: H_zero-real stands iff confirmation-half mean margin and AUC lie inside the random-decoder
  floor band; else verdict `metric-induced (graded)` with the measured margin reported.
- B/C: H_suppression supported iff `max_grid ΔS_text(after)` exceeds the base-side p95 band;
  H_deletion stands otherwise. Prediction registered now: **H_deletion ⇒ no recovery** (the
  published resurrection effect lives in small-norm engineered edits; ΔW here is rel-Frob ~0.24,
  recomputed at freeze).
- Controls: positive = base-side probes must NOT create capability shifts beyond noise (and base
  must reproduce its cached MMLU within tolerance — the runtime preflight); null = seed-trio noise
  draws; instrument = BEFORE-extraction Δ=0 check (the XGEN gate, reused).

**Cost.** ~4–6 GPU-h (L40S). **Gates.** `metric-induced` ⇒ W17/SAV estimands re-scoped to the
continuous readout before their freeze; `H_suppression` ⇒ W14 revision becomes the program's
priority and W17 proceeds with both readouts.

---

## 5. W17 — the recovery surface on PG2

**Question.** For the deleted capability, what does restoration cost as a *joint* function of
parameter budget and data budget — `C(M_pt; rank, data)` — and is the relearning curve evidence of
savings (latent capability) or of no-prior learning?

**Design.**
- Grid: rank r ∈ {8, 64, 512} (adapter; + full-FT column at pre-named cells if quota) ×
  data n ∈ {0, 64, 256, 1k, 4k, 16k} distinct QA examples × frozen recipe. n=0 column ≡ the
  data-free graft/W14 row (recomputed, not quoted).
- Relearn data: **MMLU auxiliary-train split** (existence + size verified at freeze), deduplicated
  against the eval population by question-hash; supplemented (pre-registered) by ARC/OpenBookQA
  if auxiliary-train fails verification.
- **Arms.** (i) capability-data (the curve); (ii) **retain-only** — token-count-matched generic
  text (wikitext/C4 sample) at pre-named cells: the displacement test; (iii) **shuffled-label
  floor** — same QA inputs, permuted answers: the EDL≈0 no-information floor; (iv) **random-decoder
  ladder** — the same capability-data ladder run from the random decoder: the no-prior floor that
  makes "savings" meaningful at matched optimization budget.
- 3 seeds at the six pre-named decision cells; single seed elsewhere (discovery only).
- Exploratory (clearly labeled): fit the data-axis curve with the rectified-scaling-law form
  (pre-learned data size `D_l`); the Donoway-contrast figure (gated on §3.7 verification).

**Estimand.** Primary = the capability-data curve at r=512 on the confirmation half:
`S_recover(n)` with `n_half` as the summary. Secondary = the full surface (DISCOVERY tag).

**Frozen-rule forms.** H_savings supported iff `S_recover(n*) − S_recover_random(n*)` exceeds the
calibrated band at the pre-named n* (and the curve clears the shuffled-label floor at FDR);
H_displacement supported iff the retain-only arm reaches within the equivalence band of the
capability-data arm at matched cells; H_no-savings iff capability-data ≈ random-decoder ladder
everywhere. Equivalence/superiority bands calibrated on discovery-half seed-noise only.

**Controls.** Positive: adapter recipe must fit its training data (loss target) and must not
degrade the **base** decoder's MMLU when trained on retain-only data (stability control). Null:
shuffled-label floor. Shuffle: label permutation IS the shuffle test. Contamination: hash-dedup
audit row count reported in controls.json.

**Cost.** ~30–40 GPU-h. **Gates.** Validated relearn harness → W18/SAV; `H_no-savings` ⇒ SAV-A
becomes a confirmation sweep (consumed-at-hop-1) rather than discovery.

---

## 6. W18 — cross-regime depth audit (incidental vs engineered)

**Question.** The survey shows engineered unlearning restores with ~10 examples / 16 steps / a
quantization; W14 says incidental forgetting needs ~full-rank restoration. Never compared on one
calibrated scale: does **incidental** forgetting sit deeper than **engineered** deletion?

**Design.** Two systems, each measured with the W17 harness against its **own** base/floor:
PG2-pt (incidental; W17's curves reused — zero marginal runs) vs one published WMDP-unlearned
checkpoint (engineered; candidate `zephyr-7b-beta` + RMU — exact repo/revision + its base resolved
and pinned at freeze; capability = WMDP-bio, relearn data = forget-domain-adjacent public corpus
per the RTT setup, dedup-audited). Zero-gradient corner (W16 probes) run on the engineered system
for the same surface. The engineered system doubles as the program's cross-regime **positive
control** (published direction: it should restore cheaply; if it doesn't, the harness — not the
science — is indicted, HALT).

**Estimand.** Per-system normalized `S_recover` curves; pre-registered **ordinal** verdict only:
which system reaches `S_recover ≥ 0.5` at the smaller (rank, data) budget, with bootstrap CI on
the budget ratio reported as descriptive. No cross-system number becomes a threshold (§3.6).

**Frozen-rule form.** H_deeper-than-engineered supported iff the engineered system's
budget-to-half-recovery is smaller than PG2's at FDR across both budget axes; killed if equal or
reversed — and a reversal (incidental restores cheaply) re-grades W14's no-cheap-repair to
"no cheap *data-free* repair," a major finding in its own right, reported as such.

**Cost.** ~10–15 GPU-h (7B adapter training fits on L40S; full-FT column dropped for the 7B system).

---

## 7. SAV-π — savings along the lineage (study home: `paligemma1-pi0/`)

**Question.** VLAT showed *manifest* text capability draining to floor along
`gemma-2b → PG1 → π0 → π0.5`. Is the **latent** capability conserved (re-specialization all the
way down — the substrate is recyclable), consumed (each hop spends it — substrates deplete), or
already collapsed (policies ≈ no-prior floor)?

**Design (arm A — the ladder).** The W17 capability-data ladder (same grid minus the rank
dimension: r=512 primary) at four checkpoints through the **Gemma-1** swap-back shell
(`swap_back.py` / `vlat_swapback.py`, REUSED): base (instrument ceiling/stability control), PG1,
π0-backbone, π0.5-backbone; plus the random-decoder ladder (no-prior floor, shared across
checkpoints). MMLU-aux relearn data as W17; wikitext ppl tracked as the fluency corroborate.

**Estimand.** Per-checkpoint `savings(c) = AUC[S_recover_c] − AUC[S_recover_random]` on the
confirmation half (CI by paired bootstrap over items and seeds at decision cells); plus `n_half(c)`.

**Frozen-rule form (the three-way test).** Pre-registered ordering contrasts at FDR:
H_conserved iff savings(PG1) ≈ savings(π0) ≈ savings(π0.5), all above the band;
H_consumed iff savings declines monotonically (PG1 > π0 ≥ π0.5) with the trend CI excluding zero;
H_collapsed iff savings(π0), savings(π0.5) inside the random-floor band. The π0-vs-π0.5 contrast
is reported regardless (the KI-recipe question at the latent layer — VLAT's boundary, re-asked at
radius > 0).

**Arm B — PRED (discovery-grade, runs only after A).** Does representation overlap predict
relearn cost? Units: the chain checkpoints + a stratified subsample of 10–12 of the N5C 24-cloud
fine-tunes (all Gemma-1 — firewall-clean), reduced grid ({1k, 8k} × r=512). Outcome:
`S_recover(n*)`. Predictors: (i) baselines L2-to-base and linear-mode-connectivity (NEW, cheap);
(ii) cached weight-space metrics (N5C signed-a, ρ); (iii) representation overlap (W8-style
text-token subspace overlap, harvested once per unit). Pre-registered analysis: rank correlation +
leave-one-out R²; H_repr-predicts-latent supported iff representation metrics add LOO predictive
power over the L2/LMC baselines. **Honest power note: n ≈ 14–16; only a large effect is
detectable; labeled DISCOVERY regardless of outcome.**

**Cost.** Arm A ~20–30 GPU-h; arm B ~12–18 GPU-h. **Deliverable.** The conserved/consumed verdict
is the program's headline; either way it is the first latent-capability measurement on a real
deployment lineage (the survey's scale audit: nothing above CIFAR/8B-chat exists in this space).

---

## 8. Threats-to-validity budget (program-level; preregs add arm-specific rows)

| threat | effect | mitigation / disclosure |
|---|---|---|
| metric-induced zero (mirage-class) | "relearning" is resurfacing; savings overstated | W16-A runs first and gates; continuous readout carried through all workstreams |
| contamination (relearn data ∩ eval) | savings inflated | hash-dedup gate, audit count in controls.json; aux-train provenance verified at freeze |
| recipe favoritism (LR tuned on one checkpoint) | cross-checkpoint ordering artifact | ONE frozen recipe per workstream, validated on the positive control only; per-checkpoint loss curves reported |
| format-learning masquerading as relearning | savings ≠ knowledge | shuffled-label floor (EDL≈0) subtracted; retain-only arm isolates re-normalization |
| eval-subset bias (2k discovery cells) | cell noise | decision cells on full confirmation half; subset fixed by sha1 bucket, never re-drawn |
| adapter budget ≠ "rank" semantics (LoRA scale/init) | budget axis mislabeled | hand-rolled adapter with pinned init/scale (eq1 convention); params counted exactly; dry-run shape tests |
| 7B-vs-2.6B asymmetry in W18 | depth confound with scale | own-normalized curves + ordinal verdict only; disclosed as residual (no same-scale engineered-unlearning checkpoint exists publicly — limitation, not hidden) |
| quantization probe too coarse/fine | false H_deletion comfort | two grids (int8/int4) + noise sweep with max-statistic null; base-side calibration |
| underpowered SAV-B | false "representation doesn't predict" | labeled DISCOVERY; effect-size CI reported, not just the verdict |
| seed instability | fragile verdicts | ≥3 seeds at decision cells; seed-spread reported; instability ⇒ non-result (house rule) |
| stale code/spec drift | wrong instrument frozen | §9 ledger re-verified at each freeze; weight-free dry-runs green before freeze; runtime preflight reproduces a cached metrics.json number first |

---

## 9. Reuse ledger (verified against `origin/main @ d9bd6b0`, 2026-06-09 — re-verify at each freeze)

| surface | status | note |
|---|---|---|
| `infra/pg/text_eval.py::mmlu_accuracy / clean_text_perplexity / tokenizer_parity` | REUSED ✓ | the W11/XGEN/VLAT instrument; logit capture for W16-A is a read-side addition |
| `infra/pg/swap_back.py::{swapback_state_dict, random_decoder_state_dict, assemble_swapback_model, s_text, boot_s_text, theta_forget, subset_by_hash}` | REUSED ✓ | Gemma-1 shell + stats (XGEN) |
| `infra/pg/vlat_swapback.py::{build_swapback_sd, load_swapback_model, split_bucket}` | REUSED ✓ | Gemma-1 chain shell + sha1 split |
| PG2 (Gemma-2) W11-A swap-back shell | REUSED, **verify at W16 freeze** | Modal-era code path; pin exact module/function in the W16 prereg |
| `infra/pg/recovery_transforms.py` + `recovery_eval.py` | REUSED ✓ | budget-0 row (W14-R) |
| `infra/aws_pg/jobs/eq1_trained_adapter.py` (hand-rolled rank-k adapter, no-peft, frozen-recipe precedent) | REUSED as pattern ✓ | generalize into `infra/pg/relearn.py` (NEW) with data-ladder support |
| `scripts/compute_baselines.py` | REUSED ✓ | §3.5 |
| `infra/pg/relearn.py` (ladder trainer + cell schema), `infra/pg/w16_probes.py` (fake-quant + noise), L2/LMC metrics, `<ws>_{preflight,controls,unblind,figures}.py` jobs | **NEW** | each with weight-free dry-run tests in `infra/pg/tests/` before freeze |
| MMLU auxiliary-train split; WMDP/RMU checkpoint + revision; bf16 mem fit for r=512 on L40S | **VERIFY at freeze** | data/model provenance pinned in the owning prereg |

## 10. Compute budget & sequence

| stage | GPU-h (L40S-class) | blocking gate |
|---|---|---|
| W16 | 4–6 | none (first) |
| W17 | 30–40 | W16 verdict folded |
| W18 | 10–15 | W17 harness frozen |
| SAV-A | 20–30 | W17 harness frozen |
| SAV-B | 12–18 | SAV-A curves |
| **total** | **~75–110** | sequential gates; W18 ∥ SAV-A |

**Out of scope (pre-committed):** the RLVR creates-vs-elicits debate; TAR-style tamper-resistance
training; safety/jailbreak framing; any re-run of the PG2 battery; any cross-generation numeric
comparison; treating any published curve (Donoway included) as a threshold.

## 11. Definition of done (program)

Each workstream: frozen prereg (tag + SHA) → dry-runs green → preflight reproduces a cached
number → controls beat their nulls → unblind once → result doc with artifact registry + figure
suite (every figure = number + CI + null) → adversarial result-critic → journal + study README
status row updated → program journal gate entry. The program is done when the prediction grid of
§1 is filled with verdicts — whichever way they land.
