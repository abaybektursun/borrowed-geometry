# sink-order — live research journal

Append-only judgment trace (distinct from `run.log`/`events.jsonl`). Each entry: date · what changed ·
why · what's now open. **Predictions logged BEFORE unblinding** (anti-HARKing / blind-analysis provenance).

---

## 2026-06-24 — freeze + pre-unblind predictions

**What.** Froze `2026-06-24_sink_order_prereg.md` on branch `science/sink-position-order`
(worktree `../ntm-frozen-gemma-sinkorder`, off `main @ 31333b9`). The experiment: a **sufficiency** test of
the conserved-core open caveat — is the BOS-sink collapse the *cause* of `U_unt`-ablation's position/ppl
damage (one addressing mechanism), or a *co-located epiphenomenon* (two functions)? Induce the BOS-sink with
`U_unt` **intact**, read position-decodability@L9 + ppl + copy **downstream**, vs a **matched-attention-mass
null** (same mass diverted to a random non-sink token), over a dose-response of induced BOS mass; positive
control = `U_unt`-ablation reproducing the conserved-core anchors.

**Why this design and not the literal "clamp post-ablation, re-read position."** Position-decodability is
read from the q/k **input** (the residual feeding attention); an attention-**output** clamp can't change that
input → the literal phrasing is a mechanical no-op. The sound version reads **downstream** (L9-input = built
by clamped attention at 0..8) with `U_unt` intact, controlled by the matched-mass null. (Full rationale §1.4.)

**Pre-unblind predictions (my honest priors, logged before any contrast).**
- **Mechanistic prior → Excess > 0 is expected, but it does NOT settle the verdict.** BOS is token position 0,
  *constant* across all query positions; forcing every text query onto BOS replaces its attention output with
  a position-*invariant* value → maximally destroys position-varying content in the residual. The matched-mass
  null diverts to a random *visible text* column c(t) ∈ [pos, t], whose value is itself position/content
  bearing and varies with t → it preserves more positional structure. So I expect **sink-induction to crater
  position MORE than the matched-mass null (Excess > 0)** on mechanical grounds — the discriminator is real,
  this is unlikely to be a foregone H_generic.
- **The real question is the mediation fraction `D_sink/D_abl`.** Does inducing the sink reproduce a large
  fraction of the full `U_unt`-ablation damage (0.93→~0.10 position, +49 ppl)?
- **My lean: H_compound** (Excess>0 with dose-response, but mediation fraction intermediate, my point guess
  **~0.4, genuinely uncertain in [0.2, 0.7]**). Reasoning: conserved-core's **sided dissociation** (sink loads
  ~2× key-side; position symmetric) and that the **energy-matched null** removes MORE energy / costs +260 ppl
  yet *spares* position and routes attention OFF BOS — together suggest position is carried fairly **directly**
  in the symmetric q/k input geometry, with the sink a **key-side** consequence. So the sink is likely **one
  pathway, not the whole story**. H_sink-primary (fraction ≥0.5) is my second guess; H_addressing-primary
  (fraction <0.25) third; H_generic unlikely (the BOS-vs-random discriminator above).
- **Suppression arm (secondary):** ablate `U_unt` + suppress BOS → I predict **little/no position recovery**
  (the direct position component was removed with `U_unt`, regardless of where attention then goes) — which,
  combined with Excess>0 in the sufficiency arm, is exactly the **compound** picture: a direct q/k position
  component AND a sink pathway both present.

**What's open.** Implement `sink_clamp.py` (pure additive-bias builders + mass-matching) + `sink_order.py`
(the `_AttnBiasClamp` self_attn pre-hook) + weight-free tests; pass the dry-run gate; smoke on AWS pg
(clamp-bite + base ppl); then the full MDE. Risk to watch: the `attention_mask` plumbing under
transformers≥4.47 eager — the clamp-bite gate (measured BOS mass must move) is the fail-loud guard.

---

## 2026-06-24 — freeze committed (0e487fb) + GPU smoke-1 + instrument calibration (pre-confirmation)

**Freeze.** Committed prereg + journal + `sink_clamp.py` + `sink_order.py` + `test_sink_order.py` at
**`0e487fb`** after gate-1 (weight-free dry-run 15/15 GREEN) + gate-2 (reuse ledger verified line-by-line;
45/45 reused-harness tests, no regression). Fixed a pre-commit **sign typo** in the prereg's Excess
shorthand (the prose intent "Excess>0 ⇔ sink degrades more" was always correct; the algebra now reads
`Excess = corr(matched-null) − corr(sink)`, the conserved-core sign convention — not a rule change).

**GPU smoke-1** (`i-0387018bec4cc12e5`, g6e.8xlarge, 3 ft / k=8 — plumbing only, scientifically meaningless;
verdict INSTRUMENT_BROKEN is EXPECTED since 3-ft U_unt can't reproduce the anchors). **Validated:** the
additive-mask clamp **BITES** (`clamp_bite_ok=True`: sink induction raises text→BOS mass b=2→0.387,
b=4→0.639 vs base 0.194), so the transformers≥4.47 eager `attention_mask` plumbing is exactly as assumed
(the hook found a 4D kwarg mask and adding +b raised the BOS column's post-softmax mass); base-ppl wired
(24.56 over 16 windows); probe construct-valid (L9 pos-corr 0.881 vs shuf −0.023); full forward/readout
machinery ran clean to exit-0.

**Two instrument findings the smoke surfaced → pre-confirmation calibration (on smoke/control data, before
ANY real contrast — blind-protocol steps 2–3, NOT a post-unblind rule swap):**
1. **The matched-mass null can't reach the sink's mass at EQUAL bias.** At b=4: sink BOS mass 0.639 but the
   null's diverted mass only **0.078** — BOS is a far stronger attractor per unit logit-bias than a random
   text column (softmax: a random col's baseline mass ≈0.001 vs BOS ≈0.19). Since "matched-attention-mass"
   is matched on ACHIEVED mass (not bias), the null needs a HIGHER bias range. Fix: **decoupled the null
   grid** (`--null-bias-grid`, default `2,4,6,8,10,12`) from the sink grid (`1,2,3,4,5`); the headline
   picks the null level whose achieved diverted mass is closest to the sink's BOS mass, with a
   `mass_match_ok` low-power flag (§2(iii)) if the closest is still >0.12 off. Softmax estimate: the null
   reaches ~0.64 at b≈8 — smoke-2 confirms.
2. **All-layer sink induction is a sledgehammer for global ppl** (b=4 sink Δppl ≈ **+660** vs U_unt-ablation
   +49). Forcing 64% attention to BOS at every layer destroys ALL processing, not just addressing. ⇒ the
   **position-decodability@L9 readout is the clean PRIMARY** (the matched-mass null at the same achieved mass
   controls the generic-disruption confound for it); the **ppl readout overshoots and is corroborative
   only** (its mediation fraction would be >1, nonsensical — `_mediation_pos` is position-only by design).
   This is honest scope, recorded now; it does NOT change the §6 rule (position-Excess-driven).

The smoke ALSO previewed the directional signal (NOT valid science — 3 ft): inducing the BOS sink craters
position (b=4: sink pos 0.210 vs null pos 0.834) with a clean dose-response — consistent with my
pre-unblind Excess>0 prediction. Banked as instrument behavior, not a result.

**What's open.** smoke-2 (decoupled grids) to confirm the null reaches ~0.64 diverted mass → then the full
24-ft MDE (`--bias-grid 1,2,3,4,5 --null-bias-grid 2,4,6,8,10,12 --n-ppl-seq 120 --n-synth 256`).

---

## 2026-06-24 — GPU smoke-2 (decoupled grids): the matched-mass null is feasible BUT reveals the
## natural-vs-forced confound — and clarifies what the frozen verdict labels MEAN (pre-confirmation)

**smoke-2** (`i-…`, 3 ft / k=8 — still INSTRUMENT_BROKEN-by-design, U_unt meaningless). The decoupled null
grid WORKS: null b=12 → diverted mass **0.628 ≈ sink 0.639** (`mass_match_ok=True`). So the
matched-attention-mass comparison is now achievable. **But** the null at matched mass is itself
catastrophic: null b=12 → pos-corr **0.080**, Δppl **+305970**; at matched achieved mass (~0.63) the null
craters position MORE than the sink (smoke pos Excess −0.13, null_self mediation 5.95).

**The methodological point (valid instrument-level finding, independent of U_unt):** BOS is a NATURAL
attractor — it reaches 0.64 mass at a GENTLE bias (sink b=4, Δppl +660) — whereas forcing a random text
token to 0.64 needs a BRUTAL bias (null b=12, Δppl +3e5) that globally wrecks attention. So "match on
achieved mass" and "match on injected bias" give opposite Excess signs, both confounded by the
natural-vs-forced asymmetry. **No forced non-BOS sink is a clean match for the natural BOS sink.**

**Why this is the answer taking shape, not a broken design — and why I run as FROZEN (no rule swap):**
- The position readout under sink-induction with q/k INTACT shows attention **concentration/collapse onto a
  single token destroys position-decodability** — and at matched achieved mass it is **target-agnostic**
  (a random-token collapse craters position at least as much as the BOS collapse). This is a clean, novel,
  VALID finding: position information in the residual requires *distributed* attention; collapsing it
  anywhere destroys it.
- The frozen §6 rule HANDLES this correctly without modification: at matched mass, if `null_self ≥ 0.5`
  (the matched-mass null itself reproduces the crater) with Excess CI bracketing 0, the rule returns
  **H_generic** — which here *means* "the position loss is mediated by attention **concentration**, NOT the
  BOS token specifically." That is a legitimate verdict, not a failure. (If BOS turns out special — sink
  craters more at matched mass — the rule returns H_sink-primary/compound. The rule discriminates.)
- The **rich readout** is the **dose-response in achieved-mass space** (position-corr vs diverted mass, sink
  curve vs null curve) — it shows whether the curves overlap (concentration-generic) or the sink curve sits
  below (BOS-specific). The single matched-mass Excess is one slice of it; both are reported.
- Honest scope to carry into the result: the matched-mass null is a MORE VIOLENT global intervention than
  the sink at the same mass (b=12 vs b=4), so a NEGATIVE Excess (null worse) must be read as "concentration,
  not BOS-specific" rather than "the sink protects position." The NECESSITY arm (ablate → suppress the
  *naturally-formed* sink, vs the ablation reference) avoids the forced-attractor confound and corroborates.

**Decision:** run the full 24-ft MDE exactly as frozen (the only change vs the freeze, the decoupled null
grid, is committed instrument calibration). Grid `--bias-grid 1,2,3,4,5 --null-bias-grid 6,8,10,12` (sink
brackets the ~0.64 ablation sink at b=4; null brackets it at b≈12). Predictions from smoke instrument-physics
now lean **H_generic (concentration-mediated, not BOS-specific)** — a REVISION of my freeze-day H_compound
lean, logged here BEFORE the real (24-ft) contrast. What's open: launch full; unblind; result + critic.

---

## 2026-06-24 — full 24-ft MDE: transient HF hang (recovered) → clean run → UNBLIND = H_generic

**Infra.** First full launch failed on capacity (g6e G-quota held by a draining smoke instance; p5 dry) —
retried after drain. The retry HUNG mid-build at ft 17/24 (`screen2words` HF download frozen at 33% for
30+ min, log fresh but content frozen) — killed it, waited for the G-quota to free, relaunched; the restart
cleared ft 17 (transient) and ran clean to exit-0 (~1 GPU-h, self-terminated, $0 idle). No code change; the
hang was a one-off HF-CDN stall.

**Positive control exact** (instrument sound): base ppl 22.4258 = FUNC; `U_unt`-ablation Δppl +49.14 /
pos-corr 0.096 / sink 0.641 = conserved-core anchors exactly.

**UNBLIND (24-ft, k=128, L9):** verdict **`H_generic`** — matches my smoke-2-revised prediction (freeze-day
`H_compound` was wrong; the smoke instrument-physics correctly overturned it). The three arms:
- **Sufficiency:** inducing the BOS sink (q/k intact) craters position 0.93→0.14 as BOS mass 0.19→0.63
  (monotone), reproducing **94%** of the ablation crater.
- **Specificity:** the matched-mass null (random text col) craters position **as much / more** (107%; Excess
  −0.108 [−0.130,−0.085], negative) ⇒ **not BOS-specific — it's the attention CONCENTRATION**.
- **Necessity:** suppressing the *naturally-formed* sink under ablation does **not** recover position
  (0.096→0.076) ⇒ the position loss is **direct** (q/k geometry), sink not necessary.
- **Synthesis:** pos and sink are **co-located but causally distinct** consequences of removing `U_unt`
  (resolves the conserved-core caveat: NOT unified). Honest caveats: natural-vs-forced asymmetry (null
  needs b=12 vs sink b=4 → more violent; the *ranking* at matched mass is confounded but the not-specific +
  direct-loss conclusions survive via specificity-robustness + the clean necessity arm); ppl is a
  sledgehammer (corroborative); DIAGNOSTIC-ONLY (no transfer; does not clear the program bar, as
  pre-registered). Result doc: `2026-06-24_sink_order_result.md`; figures F1–F3. What's open: critic pass →
  indexes → commit.

---

## 2026-06-24 — critic pass (SOUND-WITH-CAVEATS) → result doc narrowed → closeout

Independent adversarial critic audited the verdict against the JSON. Confirmed: frozen §6 rule yields
`H_generic` (only reachable branch given Excess CI entirely negative, med 0.944, null_self 1.073);
positive control exact; basis-string correction legitimate. Three `major` findings folded in (the earlier
draft over-reached): (1) the necessity arm is itself confounded (suppression = a 2nd +625-ppl hit) →
demoted to corroborative; "direct loss" is now an inference, not a demonstration; (2) "two causally-distinct
consequences / direct" over-claimed a near-tautology (the probe reads the q/k input U_unt is removed from)
→ headline/verdict narrowed; "resolves" → "reframes"; (3) the specificity "as-much-or-more" ranking leans on
the sign-flipping natural-vs-forced confound → restricted to the robust "non-BOS concentration also craters
position → not BOS-exclusive." Minor fixes: §11 BH-sig → "no"+footnote; 94%-mediation annotated with its
~12× ppl cost; F1 caption corrected; figures regenerated (post-critic). Net narrowed finding: **attention
CONCENTRATION (any single token), not the BOS sink specifically, suffices to crater residual
position-decodability; the sink is sufficient-but-not-necessary and non-exclusive — falsifying
"position-carrying = the attention sink," reframing (not resolving) the conserved-core caveat. DIAGNOSTIC-
ONLY.** Closeout: update RESEARCH_INDEX + lineage README frontier (conserved-core follow-up (a) DONE);
commit per-file.
