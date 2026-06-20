# conserved-core — result

**Result doc for the frozen prereg** `2026-06-19_conserved_core_prereg.md` @ `21ec9df`. Fills the §11
prediction grid at unblind, whatever the result. Every number resolves to a result JSON + freeze SHA;
recompute from the artifact, never from this prose (baseline discipline).

Provenance: Tier 1 `results/conserved_core/conserved_core.json`; Tier 2
`results/policy_subject_structure/policy_subject_structure.json`; figures `results/conserved_core/F{1,2,3}.{png,pdf}`.

---

## Tier 1 — what does `U_unt` compute? (PRIMARY MDE)

Wiring validated **exactly**: base ppl 22.4258 = FUNC; `U_unt` k=128 Δppl +49.14 = FUNC; random +2.09 ≈
FUNC +2.1; top-σ +3651 (positive control valid). Confirmatory contrast = energy-controlled excess at the
frozen headline L9 / k=128, four-conjunct §6 rule.

### Frozen verdict: **`H_generic`** (a strict-monotone false negative); the evidence is a clean energy-controlled **position/addressing** dissociation — **diagnostic-only**.

**§11 grid (filled at unblind):**

| probe | deg vs baseline (base→U_unt) | excess vs energy-matched (CI) | θ_X | monotone in k? | synthetic contrast (CI) | BH-sig? | §6 passes? |
|---|---|---|---|---|---|---|---|
| **position (corr)** | 0.933 → **0.096** | **+0.708** [+0.677,+0.739] | 0.043 | **NO** (0.638→0.752→0.708) | posq waived (baseline 0.004) | yes | **NO — monotone only** |
| BOS-sink (two-sided) | 0.190 → **0.641** | −0.619 [−0.623,−0.615] | 0.014 | **NO** (saturated) | n/a | yes | **NO — monotone only** |
| induction (F1) | 0.841 → 0.754 | −0.462 [−0.487,−0.438] | 0.435 | yes | copy +0.125 [+.078,+.172] | no | NO — not U_unt-specific |

**Position localization (the decisive table — F1).** metric = position-corr (base / U_unt / energy-matched / random / bottom-σ):
| k | base | **U_unt** | energy-matched | random | bottom-σ |
|---|---|---|---|---|---|
| 8 | 0.933 | **0.179** | 0.817 | 0.934 | 0.929 |
| 32 | 0.933 | **0.022** | 0.774 | 0.928 | 0.919 |
| 128 | 0.933 | **0.096** | 0.804 | 0.926 | 0.901 |

energy removed per arm (L9, k=128): `U_unt` **0.464** · energy-matched **0.459** (matched) · random ≈k/n
(low). **k-only / q-only:** both q & k carry position (excess +0.755 / +0.639); the ppl cost is key-dominant
(Δppl +30.6 / +4.3). Construct validity (full run): pos-corr 0.933 (shuf 0.015), indu-F1 0.841 (shuf 0.619),
BOS-sink 0.190 (> 5% floor), copy-synthetic 0.988 (posq 0.004 → waived).

**Reading (post result-critic; frozen verdict H_generic stands, no rule-swap):**

**The robust, decisive result — an energy-controlled double-dissociation.** Only `U_unt`-ablation destroys
position-decodability (0.93 → ~0.02–0.18); the **energy-matched null removes the same 0.46 activation energy
and costs 2–5× MORE ppl (+260 vs +49) yet largely preserves position (0.80 — it removes ~14% of the position
correlation vs `U_unt`'s ~90%)**, and the low-energy random/bottom-σ nulls preserve it entirely (0.90–0.93).
The excess (+0.708) sits **16× past the discovery-calibrated θ (0.043)**, BH-significant. So the degradation
is **position-SPECIFIC, not an energy/variance effect** — the energy confound (the load-bearing risk this
whole design was rebuilt to control) is decisively defeated. Sided: both q and k carry it (excess +0.755 /
+0.639), ppl cost key-dominant (+30.6 / +4.3).

**Why the frozen verdict is `H_generic` (and why its auto-generated basis string misdescribes it).** The
§6 four-conjunct rule returned `H_generic` **only because position and sink each fail the strict
point-estimate monotone conjunct** — `U_unt`'s excess dips 0.752→0.708 at k=128. This dip is **within
sampling noise** (the k=32 and k=128 95% CIs overlap) and reflects **saturation**: position is already
floored under `U_unt`-ablation by k=32 (raw corr 0.022), so removing dims 33–128 cannot degrade it further
(L4/L13 excesses *are* monotone-increasing). The JSON's `verdict.basis` string ("no probe beats the
energy-matched null — an energy/variance effect") is the §6 *template* for H_generic and is **factually
wrong here**: position beats em decisively (excess CI excludes 0, 16× θ, BH-sig). The frozen **label**
stands (no post-unblind rule-swap); the basis *description* is corrected here. Process note for the next
prereg: strict point-monotone over 3 doses is brittle (flips on a within-CI dip); use a CI-overlap-aware or
slope-based monotonicity test.

**What `U_unt` carries — stated at the resolution the data support.** `U_unt` **preferentially carries a
positional / addressing component** an equal-energy null does not. Two honest caveats bound the label:
- **The "positional vs copy-routing" label is under-determined.** The pre-registered pos-vs-copy
  opposite-prediction discriminator was lost — the posq synthetic was *waived* (PG1 baseline 0.004, no
  dynamic range), so H_pos rests on the **wikitext position probe alone**, where RoPE-implicit position is a
  known confound (§8). And the *surviving* synthetic — **copy** — points the other way: `U_unt`-ablation
  destroys copy accuracy past em (contrast **+0.125 [+0.078,+0.172]**, CI excludes 0). The wikitext
  induction-**F1** probe disagrees (excess −0.462 — em destroys induction more, `U_unt` does not). So the two
  induction readouts conflict; an induction/copy-routing contribution is **not excluded**.
- **Sink is a robust DIRECTION result, not a coupled-function claim.** `U_unt`-ablation **uniquely routes
  attention ONTO the BOS sink** (0.19 → 0.64) while *every* other arm — including the more-destructive em
  (→ 0.02) — routes it OFF. But the sided arms **dissociate**: sink loads ~2× on the key side (k −0.43 /
  q −0.21) while position is symmetric — so "pos and sink are ONE function" is **not** established (it could
  be two co-located key-side functions). The causal ordering (lost addressing → sink-collapse, vs reverse)
  is a **hypothesis-to-kill**, testable cheaply on cached weights (clamp BOS mass post-ablation, re-read
  position).

**Scope (the program bar).** This is **predictive ∧ novel** (a verified equal-energy double-dissociation,
not an energy gradient) but **DIAGNOSTIC-ONLY** — no transfer/intervention arm was run, so it does **not**
clear the *practical* leg of `predictive ∧ novel ∧ practical` (`memory/project_success_criteria.md`). It is
reported as a **hypothesis-to-kill with a strong diagnostic basis**, not a claimed mission win. The decisive
follow-ups (cheap, cached-weights): (a) the sink-vs-position causal-ordering clamp; (b) a practical arm —
does preserving/transplanting `U_unt` during a fine-tune speed re-acquisition of a position-dependent task
past a matched-random-subspace null?

---

## Tier 2 — per-subject deployed-policy erasure structure (companion, exploratory)

**Finding: the content erasure is approximately UNIFORM across the 57 MMLU subjects** — it is NOT
structured by the frozen physical/spatial-vs-abstract proxy (§3.2). Re-analysis of the PCR banks
(`pcr_full`, 14,042 items; subject re-derivation aligned to the banks **14042/14042 per_item_hash**, fail-loud).

| policy | ρ(per-subject cloze−floor gap, spatial proxy) | 95% CI | verdict |
|---|---|---|---|
| π0 | +0.230 | [−0.006, +0.367] | **UNIFORM** (CI grazes 0; a non-significant hint that spatial/embodied subjects retain marginally more) |
| π0.5 | +0.005 | [−0.166, +0.196] | **UNIFORM** (flat) |

Per-subject gaps are small (≈ ±0.15 around the floor), consistent with PCR's headline that the deployed
policy erases free-standing content to the floor; the residual variation does not track the embodiment
proxy. Highest π0 gaps: machine_learning (+0.15), computer_security (+0.13), world_religions (+0.11) —
no coherent spatial/abstract pattern. This is **descriptive / exploratory** (no causal claim), as
pre-registered. Figure: `F3_subject_map.{png,pdf}`.

> Scope: the proxy is one specific operationalization (spatial keywords vs the rest); a different proxy
> could read differently. The result that *no* obvious semantic axis predicts the per-subject gap is the
> robust, honestly-null companion to Tier 1.

---

## Deliverable D — GATE3 ↔ W15 reconciliation note (documentation, no experiment)

*Resolves the reviewer's GATE3-internal-consistency flag. Both results are PaliGemma-2 / Gemma-2 (26L) —
**generation firewall**: never numerically diffed against the PG1→π0 conserved-core/FUNC work below.*

**The apparent tension.** W15 (`2026-06-05_w15_result.md` @ `ae158c4`) found the RefCOCO-`<loc>` **install
carrier is ~81% OUT-OF-SPAN** of the forgetting carrier (`f_perp(install)=0.81`) — naively "the install
lives out-of-span." GATE3 (`2026-06-18_gate3_outofspan_journal.md`, §5.4) then tested the *practical*
prediction that a frozen-backbone **out-of-span** side-adapter should recover a deleted capability *better*
than an in-span one — and found the **opposite**: in-span recovers best when anything recovers (smoke:
in +0.309 vs out +0.119), and at full scale **no** cheap adapter (in/out/random) recovers anything
(all ≈ chance) → **NO WIN**.

**The resolution — they measure different objects (the `f_perp` two-objects discipline,
`memory/reference_fperp_two_objects.md`).**
- W15's `f_perp=0.81` is the **install-GRADIENT (cotangent) out-of-span fraction** — where the ∂loss
  saliency for *installing* the capability points under a *full* fine-tune. It is an enriched/causal
  **diagnostic of install dynamics** (the install gradient needs the out-of-span component). [predicted-by W15]
  *(Not the raw-ΔW `decompose` f_perp, which sits at the dimension-counting null = the W12 verdict — the
  two coincidentally-close numbers must never be conflated.)*
- GATE3's in/out-span is the **fixed projection subspace of a frozen-backbone low-rank ADAPTER** that
  *recovers* a reinit-deleted capability at matched cheap budget — a constrained **adapter-design** question.
  [predicted-by GATE3]

These are different operations (where full-FT's install gradient *points* vs where a cheap adapter should
*add capacity to recover*). **The out-of-span install-gradient diagnostic does NOT translate into a
practical out-of-span adapter advantage:** recovering a deleted capability wants capacity in the
**high-energy in-span** directions where the computation lived, not the low-energy out-of-span ones.

**What both agree on (consistent-with each other, NOT one predicting the other):** a *cheap, first-order,
in-span* weight manipulation is **insufficient** — W15: in-span first-order r* selection cannot *install*
(carrier out-of-span + entangled, RANK-TAIL×ANTI); GATE3: a cheap in-span/out/random adapter cannot
*recover* (all at chance). Both reinforce the program's **cheap-backbone-reuse-DEAD** verdict; the
out-of-span structure is real *diagnostically* but yields no practical reuse win. (W17/REPRICE separately
show that *large*-budget r512/16k recovery is head **re-pricing**, not knowledge reuse — so not a win either.)

**Tie to conserved-core (conceptual, firewalled — no number crosses generations).** W15/GATE3 concern the
**weight-space directions of CHANGE** (install/forget/recover carriers, Gemma-2). FUNC/conserved-core
concern the **complement**: a conserved q/k **INPUT** subspace `U_unt` of *no* change (Gemma-1) that all 24
fine-tunes route around and that is load-bearing. Orthogonal axes — directions-of-change vs the
conserved-input primitive; Tier 1 above names what that conserved primitive computes.
