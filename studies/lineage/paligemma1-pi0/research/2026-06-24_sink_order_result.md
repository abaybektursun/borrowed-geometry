# sink-order — result: attention CONCENTRATION (any single token), not the BOS sink specifically, suffices to crater residual position-decodability; the sink is sufficient-but-NOT-necessary and non-exclusive

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **Post-critic revision (2026-06-24).** An independent adversarial critic (SOUND-WITH-CAVEATS) flagged that
> an earlier draft over-claimed "two causally-distinct consequences / the position loss is DIRECT" — resting
> on (i) a necessity arm that is itself confounded and (ii) a near-tautological input-read. This doc is the
> revised, narrowed version; the strong-decomposition language is demoted to an *inference*, not a
> demonstration. Critic findings + responses at the end.

**Result doc for the frozen prereg** `2026-06-24_sink_order_prereg.md` @ `0e487fb` (instrument calibration
`04fe291`/`82ce9eb`). Fills the §11 grid at unblind, whatever the result. Every number resolves to
`results/sink_order/sink_order.json` (input the 24-ft PG1 cloud, base `google/paligemma-3b-pt-224 @
35e4f464`, all 18 decoder layers, k=128, n_ppl=120 windows, headline L9); recompute from the artifact,
never from this prose (baseline discipline).

Provenance: `results/sink_order/sink_order.json`; figures `results/sink_order/F{1,2,3}.{png,pdf}`. One
self-terminating AWS `pg` job (g6e.8xlarge / L40S, ~1 GPU-h after a transient HF-download hang forced one
restart — journal 2026-06-24). **Generation firewall:** Gemma-1 only; never numerically diffed against the
Gemma-2 studies.

---

## Verdict (frozen §6 rule): **`H_generic`** — the residual position-decodability loss is caused by attention **CONCENTRATION** (collapse onto *any* single token), **not by the BOS sink specifically**. The BOS-sink collapse is **sufficient** to crater position (sufficiency arm) but **not necessary** (suppression arm, corroborative) and **not BOS-exclusive** (a random-token concentration craters it too). DIAGNOSTIC-ONLY (no transfer arm; does not clear `predictive ∧ novel ∧ practical`).
>
> **Scope of the causal-ordering answer (narrowed post-critic).** The cleanest statement the data support:
> *whatever* makes attention collapse onto a single token destroys residual position-decodability. Under
> `U_unt`-ablation the collapse lands on BOS (FUNC/conserved-core), but the position loss is **not specific
> to that landing**. Whether, under ablation, the position loss is *carried by* the collapse vs by a direct
> q/k-geometry change is **not cleanly separable by these interventions** (the necessity arm is itself
> confounded — see §Honest scope). The parsimonious reading — the position component is removed from the q/k
> *input* itself (near-tautological, since the probe reads that input and conserved-core showed `U_unt`
> carries position there), with the sink a parallel non-exclusive concomitant — is offered as an
> **inference, not a demonstration**. This **reframes** (does not "resolve") conserved-core's
> "co-located not unified" caveat: the sink is shown non-exclusive + non-necessary, but no clean
> intervention isolated the two.

### Instrument soundness (the wiring + positive control — all green)
- base blank-image wikitext ppl **22.4258** = FUNC anchor exactly; position probe construct-valid at the
  headline L9 (corr 0.933 vs shuffle 0.015); baseline text→BOS sink mass 0.190.
- **Positive control VALID:** `U_unt`-ablation (q+k, all layers, k=128) reproduces the conserved-core
  anchors **exactly** — Δppl **+49.14** (anchor +49.1), position-corr **0.096** (anchor ~0.10), sink mass
  **0.641** (anchor ~0.64). The full-damage reference `D_abl` is real and the readouts have dynamic range.
- **Clamp bites:** sink-induction raises text→BOS mass to 0.281–0.770 over the bias grid; the matched-mass
  null reaches diverted mass up to 0.630 (`mass_match_ok=True` at the headline: null div 0.630 ≈ sink BOS
  0.633 ≈ ablation sink 0.641).

### §11 grid (filled at unblind)
Headline level: sink b=4 (BOS 0.633 ≈ ablation 0.641); matched-mass null b=12 (diverted 0.630 ≈ sink 0.633).
Excess `= corr(matched-null) − corr(sink)` (>0 ⇔ sink degrades position MORE than the null).

| readout | D baseline→abl (pos-ctrl) | sink @ headline | null @ headline | **Excess (95% CI)** | θ | monotone in BOS mass? | mediation `D_sink/D_abl` (CI) | sink-specific (BH-sig Excess>0)? |
|---|---|---|---|---|---|---|---|---|
| **position-corr@L9** | 0.933 → **0.096** | **0.142** | **0.034** | **−0.108 [−0.130, −0.085]** | 0.043 | **yes** | **0.944 [0.909, 0.978]** ¹ | **no** ² |
| wikitext ppl | 0 → +49.1 | +589 | +349 245 | −387 381 | n/a | n/a | (>1, n/a) | no |
| copy-acc | 0.988 → 0.039 | 0.000 | 0.000 | +0.000 [0,0] | — | n/a | (both floor) | no |

¹ the induced sink reproduces 94% of the ablation position crater — but at **~12× the ppl cost** (sink Δppl
+589 vs ablation +49); a sledgehammer correspondence, not a matched one.
² `bh=[1,1,1]` (BH-adjusted p for "sink degrades MORE than the null" = 1.0 — the one-sided test is in the
*wrong* tail because the null degrades more). So the sink is **not** significantly more destructive than a
non-BOS concentration → `H_generic` (not BOS-specific). The matched-null's own mediation
`D_null/D_abl` = **1.073 [1.032, 1.116]**.

achieved sink mass @ headline: baseline **0.190** · sink-induced **0.633** · matched-null (diverted) **0.630** · U_unt-abl **0.641**.
clamp-bite: sink raises BOS 0.190→0.770 (grid); suppress lowers 0.641→0.000. positive control valid: **yes**.
matched-null's OWN mediation `D_null/D_abl` = **1.073 [1.032, 1.116]** (the null reproduces ≥100% of the crater).
suppression(+ablation): position **0.096 → 0.076** (NO recovery); ppl +49 → +625 (worse); sink 0.641 → 0.000.
**named verdict:** **`H_generic`**.

> **Basis-string correction (no rule swap).** The JSON `verdict.basis` says "Excess CI brackets 0" — the
> §6 template wording for the `not-sink-specific` branch. Here the Excess CI is **entirely negative**
> (−0.130, −0.085): the matched-mass null degrades position *more* than the BOS sink at matched mass. The
> frozen **label `H_generic` stands** (it fires on `not sink-specific` ∧ `null_self ≥ 0.5`, both true); only
> the auto-generated description is sharpened here (the conserved-core precedent for an imprecise basis
> template). The position loss is not merely "not-more-than" generic — a non-BOS concentration is at least
> as destructive.

---

## Reading (what the three arms establish)

**1. SUFFICIENCY — attention concentration alone (q/k INTACT) craters position, with a monotone
dose-response.** Inducing the BOS sink while leaving `U_unt` in place drives position-corr@L9 down
monotonically as BOS mass rises: 0.913 (mass 0.28) → 0.799 (0.38) → 0.502 (0.49) → **0.142 (0.63)** →
−0.016 (0.77). At the ablation-matched mass (0.63) the induced sink reproduces **94%** of the full
`U_unt`-ablation position crater (`D_sink/D_abl` = 0.944 [0.909, 0.978]) — **though at ~12× the ppl cost**
(sink Δppl +589 vs ablation +49: it reproduces the crater via a far more destructive global forward, not a
matched one). So an attention collapse, by itself, is sufficient to destroy linear position-decodability of
the residual — *without* touching the conserved q/k subspace. (Figure F1, left.)

**2. SPECIFICITY — the position loss is NOT exclusive to the BOS token.** The matched-attention-mass null —
the same diverted mass sent to a *random, per-row-varying, non-BOS, non-image text* column — *also* craters
position: 0.690 (mass 0.18) → 0.234 (0.34) → 0.066 (0.49) → **0.034 (0.63)**. So concentrating attention on
a **non-BOS** token destroys residual position-decodability just as a BOS collapse does (null pos 0.034 ≪
baseline 0.93 at matched mass) ⇒ **`H_generic`**: the loss tracks attention *concentration*, not the BOS /
position-0 token specifically. **Scope (critic-flagged):** the *ranking* at matched mass (Excess −0.108,
i.e. the null appears *more* destructive; `D_null/D_abl` 1.073) is **confounded** by the natural-vs-forced
asymmetry (§Honest scope) — the null reaches that mass only via a far more violent bias — so the *robust*
claim is the weaker "**non-BOS concentration also craters position → not BOS-exclusive**," **not** "the null
is as-much-or-more destructive." (Figure F2.)

**3. NECESSITY (corroborative, confounded) — suppressing the natural BOS sink under ablation does NOT
recover position.** Under `U_unt`-ablation (BOS sink natural 0.19→0.64, position 0.10), clamping BOS mass
back to **0.000** leaves position at **0.076** (vs ablated 0.096 — no recovery). **Caveat (critic-flagged,
not smoothed over):** this arm is **itself confounded** — the −10-logit BOS suppression is a *second*
violent intervention (ppl +49 → **+625**, 13×), so the freed mass floods wherever the broken q/k logits
prefer. Non-recovery is therefore consistent with *both* "position loss is intrinsic to the q/k input" *and*
"suppression is just a second destructive hit." So this arm **corroborates but does not demonstrate**
non-necessity; it was pre-registered as secondary for exactly this reason. (Figure F3, right.)

**Synthesis (narrowed post-critic) — demonstrated vs inferred.** *Demonstrated:* attention concentration
onto **any** single token is **sufficient** to crater residual position-decodability (sufficiency,
monotone); the effect is **not BOS-exclusive** (specificity); the BOS sink is **not shown necessary**
(necessity, corroborative). *Inferred, not demonstrated:* that under `U_unt`-ablation the position loss is
*carried directly by* the q/k-input geometry change rather than *via* the attention collapse. This inference
is parsimonious but **near-tautological** — the probe reads the q/k *input*, and conserved-core already
showed `U_unt` carries position *there*, so removing it from the input lowers the input-read largely by
construction; and no clean intervention separated the direct path from the collapse path (both arms above
are confounded). **Net for the mission:** this **reframes** conserved-core's "co-located not unified" caveat
— "the conserved primitive's position-carrying *is* the attention sink" is **falsified** (the sink is
non-exclusive and non-necessary), but a clean positive decomposition into two separate mechanisms is **not**
established. `U_unt` is best described as carrying position in the q/k input geometry, with the BOS-sink
collapse a generic, non-exclusive concomitant of broken addressing.

---

## Honest scope / threats (what bounds the claim)
- **Natural-vs-forced attractor asymmetry (the load-bearing caveat).** BOS is a *natural* attractor: it
  reaches 0.63 mass at a gentle bias (sink b=4, Δppl +589), whereas forcing a random token to 0.63 needs a
  *brutal* bias (null b=12, Δppl **+349 245**). So the matched-mass null is a far more violent global
  intervention, and the *negative* position Excess (null worse) is partly that violence, not pure target
  specificity. **What survives this caveat robustly:** a non-BOS concentration *also* craters position
  (null pos 0.034 ≪ baseline 0.93 at matched mass) — i.e. the loss is **not BOS-exclusive**. The exact
  *ranking* of sink-vs-null at matched mass (which appears more destructive) is confounded and is **not** a
  load-bearing claim; the `H_generic` / not-BOS-exclusive conclusion is.
- **The necessity arm is itself confounded (critic-flagged).** Suppressing the natural sink is a *second*
  violent intervention (ppl +49→+625); its non-recovery corroborates but does not *demonstrate* that the
  position loss is direct/sink-independent. The "direct" reading is an **inference** (near-tautological,
  since the probe reads the q/k input `U_unt` is removed from), not a clean demonstration — see Synthesis.
- **ppl readout is a sledgehammer.** All-layer sink/concentration induction explodes ppl far past the +49
  ablation (sink +589, null +349 245) — global next-token competence collapses for reasons beyond
  addressing. The **position-decodability readout is the clean primary**; ppl is reported for completeness
  only (its "mediation" would be >1, meaningless), as pre-registered (journal 2026-06-24, smoke-2).
- **copy-acc has no discriminating range here** — base 0.988 but `U_unt`-ablation, sink, and null all floor
  it to ~0.00–0.04, so copy cannot separate the arms (every high-mass intervention destroys it). Banked,
  non-discriminating.
- **Position = linear decodability of the residual** (conserved-core's object), not RoPE-implicit position;
  scope stated as that.
- **DIAGNOSTIC-ONLY.** No transfer/intervention win was run; per the prereg this does **not** clear the
  program's `predictive ∧ novel ∧ practical` bar. It is a mechanism-sharpening diagnostic
  (`memory/project_success_criteria.md`).

## Pre-registered predictions vs outcome (anti-HARKing provenance)
- **Freeze-day (2026-06-24) lean:** `H_compound` (Excess>0, mediation ~0.4). **WRONG.**
- **Smoke-2-revised lean (logged before the 24-ft contrast):** `H_generic` (concentration-mediated, not
  BOS-specific), after the smoke exposed the natural-vs-forced asymmetry. **CORRECT** — the 24-ft contrast
  landed `H_generic` (Excess −0.108, null_self 1.07). The smoke instrument-physics correctly overturned the
  freeze-day lean; recorded plainly. (The freeze-day draft additionally over-read the necessity arm as a
  clean "direct-loss" demonstration — corrected post-critic below.)

## Figures (each = number + CI + null)
- **F1** dose-response: position-corr@L9 (and Δppl) vs achieved text→BOS sink mass — sink vs matched-mass
  null, baseline + ablation overlaid, headline Excess CI annotated. *Both curves crater as mass concentrates
  ⇒ not BOS-exclusive; ranking at matched mass is violence-confounded (see honest scope).*
- **F2** arm ladder @ headline: position / Δppl / copy for {baseline, matched-null, sink-induced, ablation}.
- **F3** mediation (`D_sink/D_abl` 0.94 vs `D_null/D_abl` 1.07) + the suppression-arm non-recovery (0.096→0.076).

## Independent adversarial critic (critic-before-belief, prereg §9.5) — SOUND-WITH-CAVEATS
A critic audited the verdict against the artifact (recomputing from the JSON). Verdict-rule fidelity
confirmed (`H_generic` is the only reachable branch given Excess CI entirely negative, `med` 0.944,
`null_self` 1.073; the "basis-string correction" is a legitimate description-fix, not a rule swap); positive
control confirmed exact. Three `major` findings, all folded in above:
1. **Necessity arm is itself confounded** (suppression is a 2nd violent +625-ppl hit) → demoted from
   "demonstrates direct loss" to corroborative; "direct" is now stated as an inference.
2. **"Two causally-distinct consequences / direct" over-claimed a near-tautology** (the probe reads the q/k
   input `U_unt` is removed from) → headline + verdict narrowed to "concentration-not-BOS sufficient;
   sink non-necessary, non-exclusive"; "resolves" → "reframes" the conserved-core caveat.
3. **Specificity leaned on the sign-flipping matched-mass confound** → restricted to the robust
   "non-BOS concentration also craters position → not BOS-exclusive"; the "as-much-or-more" ranking is
   explicitly marked non-load-bearing.
Minor: §11 BH-sig cell corrected to "no" (+ footnote); 94%-mediation annotated with its ~12× ppl cost;
copy non-discriminating / ppl-sledgehammer / DIAGNOSTIC-ONLY confirmed adequately disclosed. Process note
(recurring): the auto-generated `verdict.basis` string misdescribed the evidence for the **second** time in
this lineage (conserved-core was the first) — the "use a CI-aware basis template" lesson should finally be
applied in the next instrument.
