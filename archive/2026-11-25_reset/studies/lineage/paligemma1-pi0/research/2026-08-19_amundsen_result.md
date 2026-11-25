# AMUNDSEN — result

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Closeout of `2026-08-18_amundsen_program_spec.md`. **Reviewed:**
`2026-08-19_amundsen_review.md` re-derived all 11 load-bearing numbers from artifacts by a second
code path (11/11 agree), ran the cannot-fail battery over every gate, and mined 384 previously
unopened atlas rows. That review is a SELF-audit; **the different-model critic pass required
before these claims propagate is OPEN**. Journal (append-only, predictions before
unblinding): `2026-08-18_amundsen_journal.md`. Board: `amundsen_board.md`. Arm ledger:
`amundsen_arms.tsv`. Spend: `amundsen_spend.json`, reconciled to vast invoices.

**Every number below is recomputed by the scripts and artifacts it names. Do not quote from this
prose** — `infra/vast/analysis_amundsen.py <arm> --dir <collected>` regenerates every verdict, and
`infra/vast/collect_amundsen.py` pulls the inputs from the S3 prefix of record.

---

## Ledger — run / unrun / parked over the full roster

**Seven chartered arms: seven run.** Plus three riders — AM-6's $0 pre-gate (NO-FIT), AM-5b (the
§6.5 pre-authorised continuation), and AM-1b (the exploratory spectrum-matched control that AM-1's
own limitation named) — and two free curiosity analyses on banked artifacts. Nothing parked,
nothing silently dropped. Machine-readable: `amundsen_arms.tsv`.

Every arm's frozen token is reported as the token, and where the frozen rule could not express what
the data show, both readings are banked and the substantive one is named as such.

## The one-sentence result

**At matched removed energy — and at matched spectral placement — the gradient sink is the cheapest
32-dimensional subspace in the residual stream to delete or disturb, because every reader of that
tensor attenuates it; it is nonetheless read, it re-forms within ~3600 steps of being rotated away,
its delivery moves opposite to the noise account, its first-token signature is not a Qwen quirk,
and de-sinking buys a training-task loss at a perplexity cost that converts into no benchmark
capability at all.**

---

## Per-arm verdicts

### AM-1 — is "band LIVE at 14B" a core statement or an activation-energy statement?

**Frozen token: VOID-INSTRUMENT** (the §6.1 planted-control clause fired). **Substance: neither
registered hypothesis survived.** At matched removed activation energy (verified by measurement:
core32 0.0904 vs energy-matched 0.0902 median share; +0.5–0.6% total excess across 48 layers),
deleting core32 costs **+0.1525** wikitext ppl [0.1318, 0.1736] against the energy-matched twin's
**+0.7570** [0.6310, 0.8878] — **E/C = 4.96× [4.11, 5.94]**, with core cheaper in 91 of 98 paired
windows. The magnitude-matched planted arm costs +2.3102, which is what fired the validity clause.
Positive control reproduced its banked cost (+103.58 vs +103.62 banked).

Artifacts: `amundsen_am1_verdict.json` · `amundsen_am1_arm_shares.json` ·
`amundsen_am1_exploratory.json` · `figures/amundsen/am1_per_window_contrast.png` ·
`results/amundsen_am1_abl14b/`.

### AM-3 — does the model READ the sink coordinates at inference?

**Frozen token: AMBIGUOUS** (signed Spearman ρ = 0.000 on a symmetric U-shaped response — a test
the arm's own positive control also fails, ρ = −0.50 while moving ppl four orders of magnitude).
**Pre-registered magnitude reading: the model reads them** (Spearman against |log s|: ρ = 0.937,
exact p = 0.0048). At matched realized ‖Δh‖ (verified to ~3% per rung) core32 sits **below** the
twin band at all six non-identity rungs. Identity control exact.

Artifacts: `amundsen_am3_verdict.json` (+ `_nominal`) · `amundsen_am3_config.json` ·
`figures/amundsen/am3_dose_ladder.png` · `results/amundsen_am3_softread/`.

### AM-4 — does the 72B first-token relocation replicate off the Qwen family?

**Frozen token: AMBIGUOUS** (7.61× uniform in the rule's L ≤ 2 window against a 20× bar).
**In kind it replicates**: Llama-3.1-70B puts a single **43.4×** first-token spike at **L3** of 80
at `gate_proj_in`, where Qwen2.5-72B puts a single **108×** spike at **L1** of 80 at the same site;
both decay to ≈1× by the last three layers (1.47 vs 1.41) with layer-medians 0.28 vs 0.18. The
frozen early window misses the Llama spike by one layer. Magnitudes do not cross families; the
verdict does. Scorer positive-controlled on the banked Qwen npz before use.

Artifacts: `amundsen_am4_verdict.json` · `amundsen_am4_depth_profiles.json` ·
`amundsen_am4_scorer_validation.json` · `figures/amundsen/am4_depth_profile.png` ·
`results/amundsen_am4_llama70b/`.

### AM-1b — the spectrum-matched control (EXPLORATORY, registered before it ran)

**The AM-1 finding survives the control its own limitations named.** `specmatched32` sign-randomises
core32 **in the activation Gram's eigenbasis**, preserving the removed energy and the
per-eigendirection profile (median L1 relative change 0.177) while destroying the directions.
It costs **+0.7668** [+0.6406, +0.9044] against core32's +0.1525 — **S/C = 5.03× [4.21, 5.98]** —
while removing **6.5% LESS** energy (share 0.0846 vs 0.0904), with core cheaper in 94 of 98 paired
windows. The rental also reproduced every AM-1 arm mean to the digit on a fresh instance.

Artifacts: `amundsen_am1b_verdict.json` · `results/amundsen_am1b_spectral/`.

### AM-5 — scar or slow re-formation at ≥3000 steps?

**Frozen token: AMBIGUOUS-EXTEND.** Ratio (hadamard ÷ unrotated fresh-bottom-32 motion share) fell
8.963 → 1.341 over 120 → 3000 steps and is still falling (|log-log slope| 0.219 > the 0.15 plateau
bar), so neither RE-FORMATION (≤1.25) nor SCAR (≥2.0 at a plateau) applies. Both instrument fixes
verified at the artifact; the fresh run reproduces the banked V2b trajectory to 0.00e+00 at every
matched checkpoint. The §6.5 pre-authorised 5000-step continuation ran as AM-5b.

Artifacts: `amundsen_am5_verdict.json` · `figures/amundsen/am5_trajectory.png` ·
`results/amundsen_am5_cont3000/`.

### AM-5b — the pre-authorised continuation to 5000 steps

**Frozen token: AMBIGUOUS-EXTEND, extension consumed. Substantively: RE-FORMATION.** The cumulative
tracker plateaus at **1.323** (slope −0.068 over the last three checkpoints, +0.10 over the last
five — flat), never reaching the 1.25 bar. The horizon-matched windowed tracker reads
0.999 / 1.112 / 1.124 / 1.005 / **0.951** over the last five checkpoints: the rotated arm has been
delivering the same fraction of its motion into the fresh bottom-32 subspace as the control since
~step 3600. The cumulative statistic keeps a permanent offset because it integrates the step-120
transient (9× the control) — a property of the statistic, not a scar in the model. First 3000 steps
reproduce AM-5 to 0.00e+00.

Artifacts: `amundsen_am5b_verdict.json` · `amundsen_am5b_trajectory.json` ·
`figures/amundsen/am5b_trajectory_5000.png` · `results/amundsen_am5b_cont5000/`.

### AM-6 — is V3's wrong-signed noise trend real?

**REAL.** 7 of 8 (structured bank × new seed) cells keep the banked slope's sign (bar: ⌈5/6·8⌉ = 7)
with the haar band flat. delivery(core32) across the batch ladder: −17.1% (banked seed), −15.6%
(3001), −20.4% (3002), monotone in all three, while σ²/μ² falls ~8.5×. Its $0 pre-gate had already
returned NO-FIT for the SINKFORM retrodiction, with the reason banked.

Artifacts: `amundsen_am6_verdict.json` · `amundsen_am6_pregate.json` ·
`figures/amundsen/am6_batch_dial.png` · `results/amundsen_am6_v3seeds/`.

### AM-2 — is the rotated arm's wikitext-ppl cost intrinsic or untuned hyperparameters?

**INTRINSIC-COST.** Both sides swept over the same four learning rates spanning 33× (the coverage
clause needs ≥4 spanning ≥8×), three seeds each, at 120 and 1200 steps; **all 48 (gauge, seed) rows
present and no cell diverged**. At 1200 steps the best rotated ppl is **25.424** (lr 3e-6) against
the best unrotated **23.039** (lr 3e-6) — **R/U = 1.1035** with the per-seed sign test 3/3
(1.1232, 1.0936, 1.0937).

Two honesties: the margin over the 1.10 bar is 0.0035 and two of three per-seed ratios sit below
1.10 individually (the frozen rule tests the ratio of means plus per-seed SIGNS, and passes); and
the rotated arm's ppl cost is monotone in lr, so "retune for ppl" means "train less" — the gap
never closes at any rung tested. The complementary half, which a ppl-only rule cannot see: at its
own best lr the rotated arm's held-out training-task loss (**2.4641**) beats the unrotated arm's
best (**2.5085**). The rotation buys training-task loss and pays wikitext perplexity; retuning both
sides undoes neither.

Artifacts: `amundsen_am2_verdict.json` · `amundsen_am2_cells.json` ·
`figures/amundsen/am2_lr_sweep.png` · `results/amundsen_am2_lrsweep/`.

### AM-7 — does de-sinking buy any actual task capability?

**TRANSIENT-ONLY.** Both arms trained at AM-2's task-loss-minimising lrs (unrotated 1e-5, hadamard
3e-6), three seeds, 456 MMLU items scored per point, paired by position and matched seed by seed.
At the matched-step horizon: `mmlu_blankimg` **+0.0124** [−0.0088, +0.0344] (p = 0.314),
`mmlu_cloze` **−0.0124** [−0.0278, +0.0015] (p = 0.098). BH-FDR at q = 0.10 rejects neither, and
neither benchmark puts the rotated arm ahead with a CI excluding zero. The matched-wall-clock row
(hadamard at step 531 against unrotated at 1200 — the whole difference is the rotation's 25.7 s
one-time setup, per-step speed being identical) agrees in sign on the informative benchmark.

**Headroom, declared from the smoke cell before these numbers existed:** `mmlu_blankimg`'s base
accuracy is 0.2719 on 456 items, **1.08σ above chance** — floor-limited on this base VLM, so a
null there is uninformative rather than evidence of no effect. `mmlu_cloze` is **4.54σ above
chance** and carries the arm's power; on it the rotated arm is slightly *worse*.

Two instrument checks fell out of the rows: the rotated arm's **step-0 benchmarks are bit-identical
to the unrotated arm's** on both readouts (the gauge's function preservation, gated on four texts'
logits, holds across 456 five-shot items and two scoring paths); and the wall-clock accounting
reconciles exactly (7.4 s + 46.0 s = 53.3 s reference; 33.1 s + 20.3 s = 53.4 s at step 531).

Artifacts: `amundsen_am7_verdict.json` · `amundsen_am7_config.json` ·
`figures/amundsen/am7_benchmarks.png` · `results/amundsen_am7_evals/`.

---

## §11 prediction grid, filled 1:1

Both rows are filled for every arm — the director's from the spec, the executor's from the journal,
both registered before any arm was scored. Neither row is retro-fitted.

| arm | director (spec §11) | conf | executor (journal) | conf | actual | outcome |
|---|---|---|---|---|---|---|
| AM-1 | ENERGY-ACCOUNT | 0.65 | ENERGY-ACCOUNT, E/C ∈ [0.6, 1.2] | 0.70 | E/C = 4.96 [4.11, 5.94]; frozen token VOID-INSTRUMENT | **both missed** |
| AM-2 | INTRINSIC-COST | 0.55 | PARTIAL | 0.50 | INTRINSIC-COST, R/U = 1.1035, 3/3 signs | **director landed, executor missed** |
| AM-3 | ROUTED-AROUND | 0.50 | AMBIGUOUS on the frozen rule, magnitude reading carries it | 0.45 | AMBIGUOUS; magnitude ρ = 0.937, p = 0.0048; core below the twin band at 6/6 rungs | **director missed, executor landed** |
| AM-4 | REPLICATES in kind | 0.40 | REPLICATES | 0.70 | replicates in kind at L3; frozen token AMBIGUOUS | **both partial** |
| AM-5 | SCAR | 0.55 | RE-FORMATION | 0.60 | AMBIGUOUS-EXTEND at 3000; at 5000 the cumulative tracker plateaus at 1.32 and the windowed tracker reaches 0.95 | **director missed; executor landed on the substance, not the token** |
| AM-6 | REAL | 0.50 | REAL | 0.60 | REAL, 7/8 cells | **both landed** |
| AM-7 | TRANSIENT-ONLY | 0.60 | TRANSIENT-ONLY | 0.75 | TRANSIENT-ONLY; BH rejects neither | **both landed** |
| AM-1b (rider) | — | — | finding SURVIVES, specmatched ≳ 0.5 | 0.60 | +0.7668, S/C = 5.03 | **landed** |
| AM-6 pre-gate | — | — | (no expectation registered) | — | NO-FIT → AM-6 runs | — |

---

## What the program changes about the world-model

**1. The sink subspace is high-energy and function-cheap — the "load-bearing" reading inverts.**
Two independent interventions, two different models, two different sites agree:

| | model | intervention | matched on | core32 vs matched control |
|---|---|---|---|---|
| AM-1 | Qwen2.5-14B | delete the subspace at q_proj_in | removed activation energy (±0.6% over 48 layers) | **5.0× cheaper** [4.11, 5.94] |
| AM-3 | gemma-2b | rescale the effective gain on the subspace | realized ‖Δh‖ per rung (±3%) | **1.28–2.14× cheaper** than the nearer twin, 2.33–5.11× than the farther, at every rung |

Against a Haar null — the comparison the earlier work used — core32 looks live: it costs 6× a Haar
draw's ablation (+0.152 vs +0.024). Against a null matched on the quantity core32 actually has a
lot of (energy), it is the *cheapest* subspace of its size we have measured. The Haar null was
under-powered in the direction that mattered, and that is the single most transferable lesson here.

**1b. And there is a measured mechanism, for free.** The gemma-2b readers were range-read out of
HF (150 MB, no rental) and each bank's mean squared reader gain ‖W U‖²_F/k computed per layer.
core32's gain, as a ratio to a Haar draw at the same site: **0.131× at q_proj**, **0.50× at
k_proj and v_proj**, 0.87× at the off-path `gate_proj`; anti32 is *amplified* 1.5–3× everywhere.
core32 is not the weight's null space (2.4× chance overlap with the bottom-32 right-singular
subspace; `bottomsigma32`, which is that null space, has gain exactly 0 and ablation cost ≈0).
**High activation energy × low reader gain** is one measurable quantity that accounts for all three
observations above. Exploratory, one model, and the q_proj figure is partly selection (the bank is
defined there) — the non-definitional evidence is the 2× attenuation at k_proj and v_proj against
none off-path. Artifact: `amundsen_reader_gain.json`.

**2. But it is read.** AM-3's pre-registered magnitude statistic is unambiguous (ρ = 0.937,
exact p = 0.0048): the readout responds monotonically to how far the core component is moved, in
either direction. This is not an unused subspace; it is a robustly used one. "Routed around"
(the director's registered expectation) is too strong; "reads it, and tolerates being wrong about
it" is what the ladder shows.

**3. The gradient-sink phenomenon is real and moves opposite to the noise account.** AM-6 replicated
the wrong-signed batch trend across two fresh minibatch seeds (7 of 8 cells keep the sign, haar
flat): as gradient noise falls, Adam delivers *less* of the sink's gradient share into motion. The
SINKFORM closed form does not retrodict it, and its pre-gate banked the reason — in that model's
own currency the sink coordinates are not distinguishable from the population at all
(ρ_bank/ρ_pop = 0.99–1.01 for every bank).

**4. The sink re-forms after a gauge rotation, fast and then slowly.** AM-5: the hadamard arm's
fresh-bottom-32 motion share fell from 9.0× the unrotated level at step 120 to 1.34× at 3000 and
was still falling. Not a scar; not yet parity.

**5. First-token relocation is not a Qwen quirk.** AM-4: a single early first-token spike at
`gate_proj_in` in both families, at L1 of 80 (Qwen) and L3 of 80 (Llama).

## Limitations, stated not smoothed

- **Energy-matched is not spectrum-matched (AM-1).** The energy-matched control draws its subspace
  from the leading eigenspace of the activation Gram, so it removes its energy from the top
  principal directions while core32 spreads the same energy differently. "Matched energy, different
  spectral placement" remains a live alternative account of the 5×. The control that kills it is
  matched on removed energy AND on the eigen-profile of what is removed.
- **Two of the seven frozen decision rules could not express their own outcome.** §6.3's signed
  Spearman fails on its own positive control; §6.4's L ≤ 2 window misses the Llama spike by one
  layer. Both were scored verbatim anyway and both readings banked — but a rule that its own
  positive control cannot pass should not have shipped, and the offline gate that catches this
  (every verdict token reachable on synthetic inputs) only tests reachability, not whether the
  positive control can reach the right one.
- **AM-1's planted control is magnitude-matched, not energy-matched**: it removes 1.65× core32's
  energy, so its 15× cost is partly an energy effect and cannot be read as a pure direction test.
- **Single substrate per claim.** AM-1 is one model at one site; AM-3 is another model at another
  site. They agree, which is the strength; neither is replicated within itself.
- **ppl-only.** Every AM-1/AM-3 claim is scoped to wikitext-style corpus perplexity. Capability
  language is reserved to AM-7.

## A security finding, reported not buried

Both EC2 launchers exported credentials with shell tracing on and then uploaded the trace to S3.
`code/shackleton/build_logs/*.log` — fourteen logs, all written before this program — therefore
contain the **AWS secret access key** for the `fuelos` profile, and `launch_builder.sh`'s logs also
contain the **HF token**. The bucket is private (an unrelated AWS account gets AccessDenied), so
this is not a public exposure, but the credentials are sitting in artifacts that anyone with bucket
read access can fetch. The code is fixed (tracing is off for those lines in both launchers), the
pre-existing logs are **left in place rather than quietly deleted** — they are SHACKLETON's
provenance — and the decision to rotate the key, scrub the logs, or accept the risk belongs to the
owner. Flagged here so it is on the record rather than in a commit message.

## Spend, reconciled to vast invoices

**$8.29 of the $20.00 ceiling**, 10 rentals, `controller.py ledger` against vast's own
invoices (`amundsen_spend_invoices_raw.json` alongside). Per rental:

| rental | realized |
|---|---|
| `am2_lrsweep` | $2.873 |
| `am5b_cont5000` | $1.518 |
| `am4_llama70b` | $1.203 |
| `am5_cont3000` | $1.076 |
| `am7_evals` | $0.948 |
| `am6_v3seeds` | $0.278 |
| `am1b_spectral` | $0.193 |
| `am1_abl14b` | $0.177 |
| `am3_softread` | $0.024 |

No single rental was projected above $5 (§12's costed-record trigger); the wave-1 projection was
journalled before launch anyway. One rental was killed by the operator for starving the instrument
of host RAM and respawned — its $0.62 is storage during a 48-minute load, and it bought no science.

## Reproduce every number in this document

```bash
cd ../ntm-frozen-gemma-amundsen                  # branch science/amundsen
PYTHONPATH=. python3 infra/vast/dryrun_amundsen.py            # the offline gate, no GPU
for a in am1 am2 am3 am4 am5 am6 am7; do
  PYTHONPATH=. python3 infra/vast/collect_amundsen.py $a --dir /tmp/$a      # pulls from S3
  PYTHONPATH=. python3 infra/vast/analysis_amundsen.py $a --dir /tmp/$a     # the frozen §6 rule
  PYTHONPATH=. python3 infra/vast/figures_amundsen.py  $a --dir /tmp/$a --out figures/amundsen
done
PYTHONPATH=. python3 infra/vast/collect_amundsen.py am5 --dir /tmp/am5b --rental am5b_cont5000
PYTHONPATH=. python3 infra/vast/sinkform_retrodict.py \
  --rows studies/lineage/paligemma1-pi0/research/shackleton_v3_rows.jsonl --steps 60
python3 infra/vast/amundsen_registry.py --out studies/lineage/paligemma1-pi0/research
python3 infra/vast/controller.py ledger        # realized $ from vast invoices
```

Every verdict comes out of `analysis_amundsen.py`, which evaluates the §6 rules verbatim with each
validity gate consumed inside the verdict expression. The collectors download from the S3 prefix of
record every time, so no number here depends on a local file surviving.

## Forward items

1. **Install a high-energy low-gain direction and look for a sink there.** The reader-gain result
   is observational; the constructive test is to plant the anatomy and see whether the gradient
   sink follows. This is the one experiment that would turn the mechanism from a correlate into a
   cause.
2. **Re-audit every "load-bearing" and "×-above-random" sentence in the corpus against an
   energy-matched null.** The Haar null is under-powered in the direction that matters, and AM-1
   shows by how much (a 5× inversion). The queue's item-1 profile-matched null job is exactly this
   and is now more urgent, not less.
3. **AM-4's window.** Re-run the first-token statistic with an early window defined by depth
   FRACTION rather than absolute layer index, on ≥3 families, and pre-register the threshold from
   the pooled dynamic range. The present rule works on Qwen and misses Llama by one layer.
4. **AM-5's tracker.** The cumulative fresh-bottom share cannot return parity at any affordable
   horizon because it integrates the transient; the horizon-matched windowed statistic should
   become the registered one for any successor asking about re-formation.
5. **AM-6's mechanism is open.** The wrong-signed noise trend replicates across seeds and the
   SINKFORM forward model does not retrodict it — and, in that model's own currency, the sink
   coordinates are not distinguishable from the population at all. Either the estimator
   (per-input-coordinate median of σ²/μ²) destroys the signature, or the sink at this scale is not
   consistency-selected. That is a sharp, cheap question for the closed-form track.
6. **A host-RAM floor in the vast offer filter**, expressed per GPU slot. AM-2 lost ~30 minutes and
   a rental to a host that allotted ~12 GB while the instrument needed ~16 GB for a float64 logit
   comparison.
