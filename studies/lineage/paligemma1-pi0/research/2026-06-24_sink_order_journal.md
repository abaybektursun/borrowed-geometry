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
