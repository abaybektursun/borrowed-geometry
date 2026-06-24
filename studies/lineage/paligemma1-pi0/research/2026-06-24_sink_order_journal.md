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
