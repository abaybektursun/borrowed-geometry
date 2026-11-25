# sink-order — does the BOS-sink collapse CAUSE the position-loss, or co-occur with it?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Pre-registration.** Child of `conserved-core` (`2026-06-19_conserved_core_result.md`). conserved-core
established, by an **energy-controlled double-dissociation**, that the universally-conserved q/k input
subspace `U_unt` (invariant_core-FUNC) **preferentially carries position/addressing**: ablating it
(`x' = x − QQᵀx` on q+k, every layer) craters position-decodability (corr **0.93 → ~0.10**) past a
+260-ppl energy-matched null, and **uniquely routes attention onto the BOS sink** (text→BOS mass
**0.19 → ~0.64**) while every other arm — including the more-destructive energy-matched null (→0.02) —
routes it OFF. The result doc flagged the **single open caveat** as a `hypothesis-to-kill`:

> "pos and sink are **co-located not unified** (sided dissociation: sink loads ~2× key-side, position is
> symmetric) … The causal ordering (lost addressing → sink-collapse, vs reverse) is a hypothesis-to-kill,
> testable cheaply on cached weights (clamp BOS mass post-ablation, re-read position)."

This spec is that test, **reframed to be sound** (the naive "clamp post-ablation, re-read position" is
mechanically uninformative — see the pre-mortem §1.4). It is **DIAGNOSTIC** (no transfer arm): it sharpens
*what the conserved primitive is*, named in conserved-core as "the missing identity at the center of the
mission," but does **not** by itself clear the program's `predictive ∧ novel ∧ practical` bar.

**Status: FROZEN 2026-06-24** (this commit). Confirmatory for the *causal-ordering* claim (sufficiency of
the BOS-sink to reproduce the position/ppl damage, past a matched-attention-mass null, with a monotone
dose-response over induced BOS mass), exploratory for the *mediation fraction*. The §6 decision rule + §11
grid are frozen as of this commit. The confirmatory contrast is **NOT yet unblinded**.

**Generation firewall (BINDING).** Gemma-**1** only (`google/paligemma-3b-pt-224`, 18L) — the PG1→π0
lineage, same substrate as conserved-core/FUNC. **Never** transport a number/threshold to/from the
Gemma-2 (PaliGemma-2, 26L) studies. All anchors recomputed in-run.

---

## 0. Status + provenance
- **Type:** confirmatory (causal-ordering sufficiency, §6 rule) + exploratory (mediation fraction).
- **Worktree/branch:** `../ntm-frozen-gemma-sinkorder`, branch `science/sink-position-order`. Substrate is
  `main @ 31333b9` (conserved-core + FUNC merged): reuses `invariant_core_func.py`, `conserved_core.py`,
  `conserved_core_probes.py` verbatim (§13 ledger).
- **Parent docs (recompute every number from these artifacts, never from this prose — CLAUDE.md baseline
  discipline):** conserved-core (`2026-06-19_conserved_core_{prereg,result}.md`,
  `results/conserved_core/conserved_core.json`); invariant_core-FUNC
  (`2026-06-18_invariant_core_func_result.md`, `results/invcore_func/invariant_core_func.json`).
- **Anchors to RECOMPUTE in-run (wiring/positive-control replication, NOT baked as thresholds):**
  base blank-image wikitext ppl ≈ **22.43**; `U_unt` k=128 ablation (q+k, all layers): Δppl ≈ **+49**,
  position-corr ≈ **0.93 → ~0.10** (headline L9), text→BOS sink mass ≈ **0.19 → ~0.64**. The
  `U_unt`-ablation arm in THIS job must reproduce these (the positive control); INSTRUMENT_BROKEN otherwise.
  `scripts/compute_baselines.py` is NTM/Dyck-only and does not apply here.

## 1. Mission tie-in, question, hypotheses

**1.1 Mission tie-in.** The program asks what fine-tuning preserves vs rewrites, toward principled *reuse*.
conserved-core named the conserved primitive `U_unt` as carrying **addressing**, but left **what that
primitive IS** under-determined: position-decodability and BOS-sink routing are *co-located* in `U_unt` but
not shown to be *one function*. Naming the primitive precisely is the missing identity at the center of the
mission. This experiment resolves whether the conserved primitive is **one addressing mechanism whose
failure mode is the attention sink**, or **two co-located functions** (a direct position carrier + a
separate key-side sink router) sharing the subspace.

**1.2 The decision it informs.** If the BOS-sink collapse is the *proximate cause* of the position/ppl
damage (sink-primary), the conserved primitive is cleanly **one addressing mechanism**: removing it breaks
addressing, attention defaults to the sink, and the sink is what propagates the damage — a single,
nameable, literature-connected story (attention sinks form when content-addressing fails). If instead the
position-loss is **direct** (the residual loses its position component when `U_unt` is projected out of
q/k) and the sink is a downstream **epiphenomenon** (addressing-primary), the conserved subspace holds
**two** co-located functions and the "addressing primitive" label must be split. A null and a positive lead
to *different* names for the primitive → the experiment is worth running.

**1.3 Hypothesis tree + falsification table.** Framed as a **sufficiency** test: *is inducing the BOS-sink
collapse, with `U_unt` left intact, sufficient to reproduce the position/ppl damage?* Let
`D_sink` = degradation (vs baseline) under induced BOS-sink, `D_null` = degradation under a
**matched-attention-mass null** (the same diverted mass sent to a random non-BOS, non-image token),
`D_abl` = degradation under `U_unt`-ablation (the positive control = full damage).
**Excess** ≡ `D_sink − D_null` (the sink-specific degradation past generic attention disruption);
**mediation fraction** ≡ `D_sink / D_abl` (what fraction of the full conserved-primitive damage the
sink-collapse alone reproduces).

| ID | hypothesis | killed by |
|---|---|---|
| **H_sink-primary** | the BOS-sink collapse is the proximate cause: inducing it (U_unt intact) reproduces the position/ppl damage, sink is ONE mechanism with addressing | Excess CI brackets/≤0 (sink ≈ matched-mass null) **OR** mediation fraction small (`D_sink ≪ D_abl`) |
| **H_addressing-primary** | position-loss is DIRECT (U_unt removed from q/k → residual loses position); the sink is a downstream epiphenomenon | inducing the sink (at the ablation-matched BOS-mass level) craters position past the matched-mass null with monotone dose-response **AND** reproduces a large fraction of `D_abl` |
| **H_compound** | both: the sink is one causal pathway among others | Excess CI lo>0 with dose-response but mediation fraction intermediate → reported as compound (neither H_sink-primary's "dominant" nor H_addressing-primary's "sink-inert" holds) |
| **H_generic** (CONFOUND) | any equal-magnitude attention diversion craters position; nothing sink-specific | the matched-attention-mass null degrades position as much as sink-induction (Excess ≈ 0) **while both** degrade substantially past baseline → no sink-specific claim |
| **INSTRUMENT_BROKEN** | the clamp doesn't bite / the positive control fails | induced BOS mass does not reach the target band **OR** `U_unt`-ablation does not reproduce the conserved-core anchors (Δppl/position/sink) |

**Discriminator (the crucial experiment).** At the induced-BOS-mass level **matched to the
`U_unt`-ablation level** (≈0.64, recomputed in-run), read position-decodability@L9 under **sink-induction**
vs the **matched-attention-mass null**. H_addressing-primary ⇒ sink-induction ≈ matched-null ≈ baseline
(position is carried directly in q/k, untouched here, so an attention clamp cannot crater it). H_sink-
primary ⇒ sink-induction craters position past the matched-null, monotone in induced BOS mass, reproducing
a large fraction of the ablation crater. These are **opposite predictions on one readout**.

**1.4 Pre-mortem (folded into the design).**
- *The naive readout is uninformative.* Position-decodability is read from the q/k **input** (the residual
  feeding attention). An intervention on the attention **output**/weights (a sink clamp) does **not** change
  that input, so "clamp the sink, re-read position-from-input *at the clamped layer*" is mechanically a
  no-op → uninformative. **Fix:** read position **downstream** of the clamp — at L9's input, which is built
  by the *output* of the clamped attention at layers 0..8 (L9's own clamp does not affect L9's input, so a
  uniform all-layer clamp is identical, for the L9-input readout, to clamping 0..8). And leave `U_unt`
  **intact** in the sufficiency arm, so the position component is present in q/k and any crater is
  attributable to the upstream sink, not to a direct removal.
- *Generic-break confound.* Forcing attention onto BOS is a large intervention that could break the forward
  for reasons unrelated to the sink specifically. **Fix:** the **matched-attention-mass null** (divert the
  same mass to a random non-BOS, non-image token) — the sink-specific analog of conserved-core's
  energy-matched null. Name the sink primary only if it beats this null.
- *Saturation.* Inducing an extreme sink could send ppl off-scale, saturating the readout for every arm.
  **Fix:** a **dose-response grid** of induced BOS mass up to the ablation level (~0.64), not beyond;
  headline at the ablation-matched level; report the achieved BOS mass per arm.
- *Probe-paradigm drift.* A different position-probe paradigm than conserved-core would break comparability
  with the 0.93→0.10 anchor. **Fix:** reuse conserved-core's paradigm **verbatim** (probe trained once on
  baseline discovery tokens; bounded-Pearson `corr_score`); the `U_unt`-ablation positive control must
  reproduce 0.93→~0.10 under the identical readout.

## 2. Estimand (ICH E9 + instrument)

- **Population:** wikitext-2-raw-v1 windows (FUNC/conserved-core eval set) under the PG1 blank-image forward
  (`google/paligemma-3b-pt-224`, bf16, **eager** — sdpa mishandles the prefix-LM mask), 18 decoder layers;
  plus the synthetic copy corpus (`conserved_core_probes.copy_corpus`). Discovery/confirmation = the
  salted-sha1 50/50 window split (`conserved_core_probes.is_confirmation`, `salt="conserved-core-v1"`).
- **Treatment/contrast (arms), all on the SAME windows (paired by window text):**
  1. **baseline** — no intervention (`U_unt` intact, no clamp).
  2. **U_unt-ablation** — `_InputProject` removes `U_unt(L,k=128)` from q+k, every layer (the positive
     control / full-damage reference; reproduces the conserved-core anchors).
  3. **sink-induced(b)** — `U_unt` intact; add a per-row additive logit bias `b` to the **BOS key column**
     of the attention mask at text-query rows, every layer (induces the BOS-sink). Swept over a bias grid
     to trace a **dose-response over achieved BOS mass**.
  4. **matched-mass-null(b)** — `U_unt` intact; add the same per-row bias `b` to a **random non-BOS,
     non-image, causally-visible text column** per text-query row, every layer (diverts the same mass to a
     non-sink token; the PRIMARY null). Same bias grid; matched to sink-induced on **achieved diverted
     mass** at the headline level.
  5. **suppress(+ablation)** *(secondary corroboration)* — `U_unt`-ablation + a large **negative** bias on
     the BOS column (suppress the induced sink): does removing the sink recover position/ppl? (Secondary:
     the diverted mass goes to whatever the broken q/k logits prefer — a weaker, ambiguous direction.)
- **Variable (per arm, on the ablated/clamped forward):** (a) **position-corr@L9** — bounded Pearson
  `corr_score` of a ridge position probe (trained once on baseline discovery tokens) predicting normalized
  within-window token position from the captured q_proj INPUT at L9 (the headline layer); (b) **wikitext
  ppl** — blank-image per-token CE perplexity over all windows; (c) **copy-acc** — `copy_corpus`
  next-token accuracy (an addressing-sensitive behavioral readout; conserved-core: `U_unt`-ablation
  degrades it +0.125 past em). (d) **achieved text→BOS sink mass@L9** and **achieved diverted mass** (the
  matching readouts, from `output_attentions`).
- **Intercurrent events:** (i) clamp does not reach the target BOS-mass band at any grid level →
  INSTRUMENT_BROKEN. (ii) `U_unt`-ablation positive control fails to reproduce the conserved-core anchors
  (|Δppl−49|>15, or position not in [0.0,0.25], or sink not in [0.45,0.85]) → INSTRUMENT_BROKEN. (iii)
  matched-mass null cannot be matched on diverted mass within tol → flag low-power, report the achieved
  masses, do not relabel.
- **Summary measure:** at the headline level (BOS mass closest to the `U_unt`-ablation level, recomputed
  in-run), the **Excess** `= D_sink − D_null` per readout with a **paired block-bootstrap 95% CI over
  confirmation windows** (`conserved_core_probes.probe_contrast_block_ci` for position; FUNC
  `_paired_contrast_ci` for ppl; `synth_contrast_bootstrap` for copy); the **dose-response** trajectory of
  Excess over achieved BOS mass; and the **mediation fraction** `D_sink/D_abl` with CI (ratio bootstrap).
- **Instrument identity:** `invariant_core_func.{_load_full_pg1(eager), _decoder_layers, _InputProject,
  _InputCapture, _consensus_gram_qproj, _bottom_eigvecs, _blank_image, _locate_text_block}`;
  `conserved_core.{_TokenCapture, _probe_forward, _wikitext_windows, _synth_acc, _build_u_unt, _ppl_from_pw}`;
  `conserved_core_probes.{position_labels, corr_score, ridge_fit, linear_predict, copy_corpus,
  is_confirmation, probe_contrast_block_ci, synth_contrast_bootstrap, shuffle_labels, bh_adjust}`. **NEW:**
  `infra/pg/sink_clamp.py` (the pure additive-bias builders + mass-matching) and
  `infra/aws_pg/jobs/sink_order.py` (orchestration). **Per-unit alignment key:** wikitext window text
  (position/ppl/sink read the same windows in the same order → paired); copy items by index.

## 3. Design

**3.1 The Minimum Decisive Experiment.** *One* PG1 blank-image job: build `U_unt(L,k=128)` (rebuild from the
24-ft consensus Gram, verbatim FUNC); run arms {baseline, U_unt-ablation(positive control),
sink-induced(grid), matched-mass-null(grid)} over the same wikitext windows + the copy corpus; read
position-corr@L9, ppl, copy, achieved BOS/diverted mass per arm. The **sufficiency contrast** (Excess at
the ablation-matched BOS-mass level) + the **dose-response** name the ordering. Corroboration:
- **suppress(+ablation)** arm (the necessity direction; secondary).
- **dose-response** over the bias grid (causal-necessity, principle #7).

**3.2 The clamp (the one new mechanism).** Eager attention adds the 4D additive `attention_mask` to the
QKᵀ logits before softmax. A `forward_pre_hook(with_kwargs=True)` on each `self_attn` adds a per-(row,col)
additive bias to `attention_mask`: **sink-induced** adds `+b` to column `bos_idx` at text-query rows;
**matched-mass-null** adds `+b` to one random causally-visible text column per text-query row (never BOS,
never image); **suppress** adds `−b_supp` to column `bos_idx`. The hook reads per-window geometry
(`pos`, `n_text`, `bos_idx`, `T`) set before each forward. Validated at smoke: the hook must move the
measured BOS mass (`output_attentions`) to the target band, else fail loud. Bias grid chosen so the
achieved BOS mass spans ~{baseline .. 0.64 .. higher}; the headline level = the achieved BOS mass closest
to the in-run `U_unt`-ablation sink level.

**3.3 Headline layer/k (frozen, mirrors conserved-core).** position read at **L9**; `U_unt` ablation at
**k=128**, all 18 layers; the clamp applied uniformly to all 18 layers (equivalent, for the L9-input
readout, to clamping 0..8 — §1.4).

## 4. Data
- **wikitext-2-raw-v1** (`Salesforce/wikitext`, split=test) — verbatim `conserved_core._wikitext_windows`;
  record the `datasets` revision; content-hash the loaded windows. Discovery/confirmation = the salted-sha1
  split (probe trained on discovery; headline Excess on the sealed confirmation half).
- **copy corpus** (`conserved_core_probes.copy_corpus`, deterministic, seed-logged) — the addressing-
  sensitive behavioral readout. (`position_corpus`/posq is **waived** as a behavioral readout: PG1 baseline
  ≈0.004, no dynamic range — conserved-core. Position is read via the wikitext decodability probe, which
  has range.)
- **Models (pinned per-job at G0 via `HfApi().model_info`, no baked SHAs):** `google/paligemma-3b-pt-224`
  (PG1) + the 24 `paligemma-3b-ft-*-224` fine-tunes (to rebuild `U_unt`).
- **Parity:** identical forward (blank-image, eager) across all arms; the clamp/ablation are the only
  differences; per-window pairing asserted.

## 5. Controls (each gates a specific claim)
- **Positive control (full-damage reference + wiring gate):** the **`U_unt`-ablation** arm must reproduce
  the conserved-core anchors (Δppl≈+49 ±15; position 0.93→[0,0.25]; sink 0.19→[0.45,0.85]). Proves the
  harness + every readout is wired and has dynamic range; defines `D_abl` (the denominator of the mediation
  fraction). Enforced as an assertion → INSTRUMENT_BROKEN otherwise.
- **PRIMARY null (the generic-break + H_generic killer): the matched-attention-mass null.** Diverting the
  same mass to a random non-sink token controls for "any large attention diversion degrades the forward."
  The binding claim is the **Excess** `D_sink − D_null`; the sink is named primary only if it beats this
  null. Matched on **achieved diverted mass** at the headline level (reported side-by-side).
- **Clamp-bite gate:** sink-induction must raise the measured BOS mass to the target band; the suppress arm
  must lower it. A clamp that does not move the mass → INSTRUMENT_BROKEN (no dynamic range on the lever).
- **Shuffle (probe construct validity):** baseline position-label shuffle → `corr` collapses to ~0 (reuse
  conserved-core's gate). A probe that doesn't collapse under shuffle is VOID.
- **Dose-response (causal-necessity, principle #7):** Excess monotone in achieved BOS mass for a
  confirmatory causal claim; flat/non-monotone downgrades to exploratory.
- **θ (the achievable-null spread of Excess):** the matched-mass-null-vs-matched-mass-null contrast on the
  **discovery** half (two independent random-column draws), 95th percentile of |contrast| — the spread of
  Excess under the null hypothesis of no sink-specificity. The confirmation Excess must exceed θ.

## 6. Metrics + frozen decision rules
Frozen on control/discovery data, before the confirmation Excess:
- **Primary readout:** position-corr@L9 Excess `= D_sink − D_null = corr(matched-null) − corr(sink)`
  *(degradation difference; Excess>0 ⇔ sink degrades position MORE than the matched-mass null; this is
  `probe_contrast_block_ci` with treat=sink, null=matched-null — the conserved-core sign convention)*,
  paired block-bootstrap CI on the confirmation half, at the ablation-matched BOS-mass level. Plus ppl-Excess,
  copy-Excess (same structure), and the **mediation fraction** `D_sink/D_abl` (position) with CI.
- **Naming rule (frozen):** with the positive control VALID (D_abl reproduces the anchors) and the
  clamp-bite gate PASSED, at the headline level:
  - **H_sink-primary** iff: position Excess **CI lo > 0** AND |Excess| > **θ** AND **monotone** in BOS mass
    AND mediation fraction **≥ 0.50** (point estimate; CI reported) AND **BH-FDR-sig** across
    {position, ppl, copy}.
  - **H_compound** iff: position Excess CI lo>0 (+ θ + monotone + BH-sig) but mediation fraction **< 0.50**.
  - **H_addressing-primary** iff: position Excess **CI brackets 0** (or ≤0) AND `D_sink` small (mediation
    fraction **< 0.25**) — the sink at the ablation level does **not** reproduce the position crater; the
    position-loss requires the `U_unt` removal.
  - **H_generic** iff: position Excess CI brackets 0 BUT `D_null` is **large** (matched-mass null itself
    degrades position substantially, mediation fraction of the *null* ≥ 0.5) — generic attention disruption,
    not sink-specific.
  - **INSTRUMENT_BROKEN** iff the positive control or clamp-bite gate fails (§2 intercurrent (i)/(ii)).
  - The mediation-fraction cuts (0.50 / 0.25) are **calibrated/justified on control data** and reported as a
    continuous fraction with CI (the categorical label is secondary to the fraction).
- **Secondary (corroboration):** suppress(+ablation) — H_sink-primary predicts position/ppl **recover**
  toward baseline when the sink is suppressed; H_addressing-primary predicts **no recovery**. Reported as
  corroborative (the "where does the diverted mass go" ambiguity makes it secondary, not decisive).

## 7. Statistical analysis plan
- **Paired block-bootstrap** over confirmation windows (resample window indices once, apply to all arms —
  paired), n_boot=1000, seed logged; CIs on every Excess, the dose-response slope, the mediation fraction.
- **Discovery/confirmation split** (salted-sha1 windows): θ + the dose-response shape tuned on discovery;
  the sealed confirmation Excess is the headline. **BH-FDR** across {position, ppl, copy}.
- **Effect-vs-null, not vs zero:** every sink-specific claim is `D_sink − D_null` (Excess), never
  `D_sink − 0`.
- **Stability:** report across the bias grid (dose-response) and report the suppression arm.

## 8. Threats-to-validity
| threat | effect | mitigation |
|---|---|---|
| position read from q/k INPUT → an attention-output clamp can't change it (no-op readout) | uninterpretable null | read **downstream** (L9-input, built by clamped attention at 0..8) with `U_unt` **intact** (§1.4) |
| generic attention break (forcing mass anywhere degrades the forward) | false sink-specific claim | the **matched-attention-mass null** (PRIMARY); name the sink only past Excess>θ |
| clamp saturates ppl off-scale | readout floor, arms indistinguishable | bias **grid** capped at the ablation BOS-mass level; headline at the matched level; report achieved mass |
| matched-null diverts LESS mass than the sink (BOS has higher baseline logit) | unfair null | **match on achieved diverted mass** (sweep the null's bias to match), report both masses side-by-side |
| baseline-trained probe reads a *rotated* basis as "position lost" even if info survives | overstated sink effect | report the **arm-retrained** probe (best-achievable decodability under the arm) as a secondary readout |
| RoPE-implicit position confound | mis-scoped "position" | the readout is **position-decodability of the residual**, the same object conserved-core named; scope stated as that, not "RoPE position" |
| `U_unt`-ablation positive control doesn't reproduce anchors (download/precision drift) | wrong denominator | the replication assert (§5) → INSTRUMENT_BROKEN, abort |
| clamp hook hits the wrong tensor / mask absent | silent no-op | clamp-bite gate (measured BOS mass must move) + fail-loud asserts on mask shape (§13.3 dry-run + smoke) |
| cross-generation transport | firewall breach | Gemma-1 only; recompute every anchor in-run; no shared thresholds |

## 9. Blind protocol + runbook (strict order)
0. **At freeze:** start `2026-06-24_sink_order_journal.md`; log the §11 grid predictions **before** the
   confirmation contrast unblinds; append at every milestone, never backfill.
1. **Weight-free dry-run (pre-freeze, §13.3):** on tiny synthetic mask/feature tensors — the additive-bias
   builder raises the target column's post-softmax mass and leaves masked columns at 0; the matched-mass
   builder picks only causally-visible non-BOS non-image columns; mass-matching converges; the paired
   block-bootstrap brackets a planted truth and straddles 0 on a null; position probe recovers a planted
   sinusoid and collapses under shuffle. No GPU.
2. **Fail-fast preflight (first GPU step):** reproduce base ppl ≈ 22.43; `U_unt` k=128 ablation reproduces
   Δppl≈+49 / position 0.93→~0.10 / sink 0.19→~0.64 (the positive control); confirm sink-induction moves
   the measured BOS mass and suppress lowers it (clamp-bite). Abort on any fail.
3. **Controls before contrast:** matched-mass-null draws; calibrate θ on discovery; match the null's mass to
   the sink at the headline level. Freeze nothing after seeing the confirmation contrast.
4. **Unblind once:** fill §11 grid whatever the result — H_sink-primary / H_addressing-primary / H_compound
   / H_generic / INSTRUMENT_BROKEN — reported, not relabelled.
5. **Critic-before-belief:** an independent adversarial audit against the artifact (is the position
   degradation sink-SPECIFIC vs the matched-mass null? is the clamp biting? is the positive control valid?
   is the mediation fraction CI honest?). Fail-loud (no try/except, no synthetic fallback). Post-critic:
   if the verdict changes, regenerate every figure/table.

## 10. Artifacts + figures
- `sink_order.json` (metrics): per-arm per-readout degradation + Excess + CI; dose-response over achieved
  BOS mass; mediation fraction + CI; achieved BOS/diverted mass per arm; positive-control replication;
  clamp-bite; θ; suppression arm; the §6 verdict + basis. Per-window banked readouts + `run.log`.
- **Artifact registry** mapping every number/figure → generating script + input content-hash + DISCOVERY/
  CONFIRMATORY tag. On-disk lineage prereg(frozen)→journal(live)→result→figures; result fills §11; updates
  `RESEARCH_INDEX.md` + the lineage README (the conserved-primitive identity row).
- **Figures (each = a number + CI + null):** **F1** the dose-response — position-corr@L9 (and ppl) vs
  achieved BOS mass, sink-induced vs matched-mass null, with the `U_unt`-ablation level + baseline overlaid
  and the headline-level Excess CI annotated (the naming chart). **F2** the arm ladder at the headline level
  — degradation of {baseline, matched-null, sink-induced, U_unt-ablation} for position/ppl/copy side by side
  (so a generic hit is visually distinct from a sink-specific one), Excess CI + θ overlaid. **F3** the
  mediation fraction `D_sink/D_abl` per readout with CI + the suppression-arm recovery.

## 11. Pre-registered prediction grid (filled at unblind)
Headline level = achieved BOS mass closest to the in-run `U_unt`-ablation sink level. Excess = `D_sink −
D_null = corr(matched-null) − corr(sink)` (degradation difference; >0 ⇒ sink degrades more than the
matched-mass null; `probe_contrast_block_ci`/`_paired_contrast_ci`/`synth_contrast_bootstrap` with
treat=sink, null=matched-null).

| readout | D_baseline→abl (pos-ctrl) | D_sink | D_null | **Excess (CI)** | θ | monotone in BOS mass? | mediation `D_sink/D_abl` (CI) | BH-sig? |
|---|---|---|---|---|---|---|---|---|
| position-corr@L9 |  |  |  |  |  |  |  |  |
| wikitext ppl |  |  |  |  |  | n/a |  |  |
| copy-acc |  |  |  |  |  | n/a |  |  |

achieved sink mass per arm (headline): baseline __ · sink-induced __ · matched-null (diverted) __ · U_unt-abl __.
clamp-bite: [sink raises BOS mass __→__ ; suppress lowers __→__]. positive control valid: [yes/no].
suppression(+ablation): position/ppl [recovers toward baseline / no recovery].
**named verdict:** one of {H_sink-primary, H_addressing-primary, H_compound, H_generic, INSTRUMENT_BROKEN}.

## 12. Compute budget + references
- **One** self-terminating AWS `pg` GPU job (`--no-weights`), ~**2–4 GPU-h** (same envelope as conserved-core:
  rebuild `U_unt` over the 24 ft = the cost driver; then baseline + ablation + ~4 grid levels × 2 clamp arms
  × {ppl, position, sink} forwards + copy, one process). g6e.8xlarge (L40S) / p5.4xlarge fallback.
- **References (claim-level cite-verified at freeze; predicted-by vs consistent-with):**
  - conserved-core (`conserved_core.json` @ `21ec9df`) — **predicted-by**: `U_unt` carries position; ablation
    uniquely routes attention onto the BOS sink (0.19→0.64); the anchors + harness this reuses.
  - invariant_core-FUNC (`invariant_core_func.json` @ `197daf9`) — **predicted-by**: `U_unt` LIVE (+49 ppl),
    the `_InputProject`/`_load_full_pg1(eager)` harness.
  - Any attention-sink prior (e.g. "Efficient Streaming LMs with Attention Sinks", massive-activations /
    sink-token work) — cited at the **claim level** in the result doc only if it makes the specific
    prediction that sinks form when content-addressing fails; **consistent-with** otherwise. No citation
    enters any doc without a claim-level verification pass (CLAUDE.md cite-verify gate).

## 13. Reuse ledger + required pre-freeze gates
**REUSED (verify line-by-line against the tree at freeze):** `invariant_core_func.{_load_full_pg1,
_decoder_layers, _InputProject, _InputCapture, _consensus_gram_qproj, _bottom_eigvecs, _blank_image,
_locate_text_block}`; `conserved_core.{_TokenCapture, _probe_forward, _wikitext_windows, _synth_acc,
_build_u_unt, _ppl_from_pw}`; `conserved_core_probes.{position_labels, corr_score, ridge_fit,
linear_predict, copy_corpus, is_confirmation, probe_contrast_block_ci, synth_contrast_bootstrap,
shuffle_labels, bh_adjust}`; `invariant_core.{PG1_REPO, N_LAYERS}`; `diff_harvest.hf_online_setup`.
**NEW (this experiment):** `infra/pg/sink_clamp.py` (pure: `bos_bias`, `matched_mass_bias`,
`match_bias_to_mass`, the per-(row,col) additive-bias builders + the visible-column logic) + its weight-free
unit tests `infra/aws_pg/tests/test_sink_order.py`; the job `infra/aws_pg/jobs/sink_order.py`
(`_AttnBiasClamp` forward_pre_hook(with_kwargs) on `self_attn`, the per-window geometry plumbing, the arms,
the §6 verdict).

**Required pre-freeze gates:**
1. **Weight-free dry-run (§9.1)** — bias builders, visible-column logic, mass-matching, bootstrap, probe
   construct-validity on planted tensors. Must be GREEN before freeze.
2. **Reuse ledger verified** line-by-line against the tree.
3. **Probe/clamp construct-validity smoke** (GPU, `--smoke`): the mask-hook bites (measured BOS mass moves
   to the target band), base ppl wired, `_probe_forward` + sink readout intact, fail-loud asserts fire on a
   broken mask. (The full positive-control replication of the +49/0.93→0.10 anchors runs in the full job's
   preflight, §9.2.)
