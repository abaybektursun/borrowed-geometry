# E2b result — the LM-tower reuse trajectory (Gemma-1-2B → PaliGemma-1 → π0)

**§9.6 deliverable. Tier-1, CPU weight-spine. GEOMETRY ONLY — computation untested.**

> **GEOMETRY-ONLY + N5-PENDING.** Every verdict is a statement about *where ΔW₂ writes relative to the top
> singular directions of ΔW₁* — a geometric construct. (1) Nothing here touches function (the function arm,
> plan §7, is Tier-2 and NOT run; the action expert that consumes the backbone is net-new, so a
> geometrically-reused backbone says nothing about whether π0's policy reuses PaliGemma's computation).
> (2) "Reuse" here means **above the Haar (rotation) null only**. The N5 architecture-intrinsic matched-FT
> control — does an *unrelated* fine-tune of the same backbone reuse ΔW₁'s directions just as much? — is
> **Tier-2 and NOT run**. So this establishes ΔW₂ is *non-rotation-random* w.r.t. ΔW₁, **not** that the
> reuse is task-specific to the FT#1→FT#2 relationship. (3) The headline bins below are the **energy-ranked**
> geometry-only corroboration; the plan's pre-registered PRIMARY verdict is the **function-ranked-r** bin
> (§3.5), which is Tier-2-pending. No function-ranked inversion has been made.

**Provenance.** `e2_geometry.json` @ `results/e2_lm_geometry/` (bucket `pg-lineage-769063704696`), frozen
instrument **`pi-e1-instrument-freeze-v2`** (`reuse_estimators.py` sha256 `693a7d04…`, `gain_routing.py`
`c7389652…`, git `0ca8dc16`; E1 calibration 13/13). Inputs: `google/gemma-2b@9cf48e52` (W0),
`google/paligemma-3b-pt-224@35e4f46` LM tower (W1), `lerobot/pi0_base@26b99b94` backbone (W2, sealed by
E1.5). Both HALT gates green (E0a init-family PASS, E0b-load same-frame PASS). Preflight: recon 1.7e-15;
isotropic straddle 0.01563 vs 0.01562; planted-UNDO a=−1.0 ρ_L=1.0; shuffle ρ_L=0.0155 — all asserted.

---

## 1. The verdict (geometry-only, energy-ranked)

**FT#2 (π0) does NOT build disjoint to FT#1, and does NOT uniformly overwrite it. ΔW₂ writes into ΔW₁'s
top-r left directions above the Haar null at every r, and — where the sign is resolvable — does so with a
positive (extend) alignment that is carried by the MLP. It is best described as PARTIAL REUSE,
MLP-extend-dominant.**

- **Not disjoint.** Pooled (energy-weighted) ρ_L clears the Haar-p95 null at every r: 0.0053 vs 0.0020 (r8),
  0.0085 vs 0.0040 (r16), 0.0142 vs 0.0080 (r32), 0.0248 vs 0.0159 (r64) — ≈1.5–2.6× the random-rotation
  baseline. Under BH-BY (q=0.05, 2520-test family) ρ_L/ρ_R/ρ_J are rejected on ~all 126 matrices
  (498/504/504). **Absolute ρ_L is small (0.5–2.5%)**: because r≪d the forced-overlap floor is ≈0 and the
  most energy ΔW₂ *can* place in a top-r subspace is small — this is **enrichment above chance, NOT a claim
  that FT#2 predominantly reuses FT#1's span** (≳97% of ΔW₂ lies outside ΔW₁'s top-32 at r=32).
- **Signed direction, by r:** robust signed conclusions are at **r=32 (a-halfwidth 0.373) and r=64 (0.249)**,
  where pooled a ≈ +0.72/+0.71 (well above the N1 band) → **extend**. **r=16 is borderline** (frozen
  a-halfwidth 0.4999, i.e. *exactly* at the 0.5 G-power threshold — a different MC seed could flip it
  extend↔inconclusive). **r=8 is INCONCLUSIVE on sign** (a-halfwidth 0.749 > 0.5): ρ_L clears the null
  (~2.7×) but the signed trichotomy is suppressed per the frozen G-power rule — r=8 contributes only
  ρ_L-enrichment evidence, not a bin.

**Per-type at r=32 (bootstrap 95% CI over the 18 layers) — the load-bearing detail:**

| type | abs ρ_L | Haar-p95 | enrich | signed a [95% CI] | reading |
|---|---|---|---|---|---|
| up_proj | 0.0030 | 0.0020 | 1.51× | **+0.95 [+0.90,+0.99]** | extends (sign-consistent all 18 layers) |
| gate_proj | 0.0052 | 0.0020 | 2.60× | **+0.77 [+0.54,+0.94]** | extends |
| o_proj | 0.0321 | 0.0159 | 2.01× | **+0.70 [+0.49,+0.88]** | extends |
| down_proj | 0.0296 | 0.0158 | 1.88× | **+0.52 [+0.33,+0.71]** | extends |
| v_proj | 0.1515 | 0.1273 | 1.19× | **+0.33 [+0.06,+0.56]** | extends (CI excludes 0) |
| q_proj | 0.0269 | 0.0160 | 1.68× | −0.22 **[−0.49,+0.07]** | sign-AMBIGUOUS (CI crosses 0) |
| k_proj | 0.1537 | 0.1280 | 1.20× | −0.20 **[−0.43,+0.06]** | sign-AMBIGUOUS (CI crosses 0) |

**Reading (corrected from the draft):** the **MLP (gate/up/down) + o_proj + v_proj significantly EXTEND**
FT#1's directions (all CIs strictly positive). The **attention Q/K projections are NOT significantly
signed** — their per-type a is negative in point estimate but the bootstrap CI crosses zero, so the
earlier "Q/K reverse" reading is **not statistically supported**; Q/K are mixed/sign-ambiguous, not
reversing. A per-*tensor* minority (20/126, mostly specific mid-layer attention matrices — including a
few v_proj layers, e.g. L11 a=−0.63, L15 a=−0.51, which the positive v-type average masks) does
individually bin `overwrite_undo`, but this is per-tensor heterogeneity, not a per-type Q/K signature.

The pooled headline "extend" is **energy-weighted and MLP-driven**: the high-energy MLP (esp. the
last-layer readout, L17 down/gate/up rel_frob 1.26/1.02/0.92 vs PaliGemma) dominates ‖ΔW₂‖². A
count-democratic aggregate is more mixed (r32: 77 extend / 28 partial / 20 undo / 1 disjoint).

"The directions FT#1 built" = the **top singular directions of ΔW₁** (a geometric construct); whether
those directions are functionally load-bearing in PaliGemma-1 is untested — that is the **function-ranked
r** of Tier-2 (§3.5).

## 2. The form of each hop (§3.1, secondary, own-basis)

Each hop in its OWN W_before SVD basis (FT#1 in W0, FT#2 in W1; the Form and Reuse frames overlap only
0.076 vs a 0.016 random floor → ≈ independent, as declared). Both hops are **gain-enrichment-dominated**:
E_gain ≈ 25 (FT#1) / 19 (FT#2) over the 1/r null (each z-scored against its OWN N1 band), C_route ≈ 1.4,
f_perp ≈ 0.60 (≈60% of each edit outside the substrate top-span). **The same QUALITATIVE pattern was seen
for PaliGemma-2/Gemma-2 in W12 (gain-enrichment-dominated, majority out-of-span); a NUMERIC comparison
(E_gain 19 vs W12's 18) is PROHIBITED** by the Gemma-1/Gemma-2 generation boundary — the null bands differ
by architecture, so the point-estimate similarity carries no evidential weight. This result stands on its
own null and does not require the W12 prior.

## 3. Honesty / scope (mandatory)

- **Reuse = "> Haar null", not "> unrelated FT".** N5 (Tier-2) is unrun; beating r/d at r≪d is a weak bar
  (FT#1's top directions are likely the backbone's high-energy modes any FT edits). The **signed split
  (MLP extends, CI-excludes-0) is the stronger, N5-independent signal**; the bare ρ_L-clears-null is not
  yet evidence of *task-specific* reuse.
- **Enrichment ≠ magnitude** (absolute ρ_L 0.5–2.5%, r≪d) — see §1.
- **FDR vs bins are separate axes.** The BH-BY a_pos (229) / a_neg (53) counts test the per-tensor a
  empirical-p across ALL r including r=8; the classify_reuse bin counts suppress a at r=8 (G-power). The 53
  a_neg rejections and the 20/126 `overwrite_undo` bins are related but not identical sets.
- **Pooled null is approximate.** The pooled Haar-p95 is the energy-weighted average of per-tensor p95s; the
  true null for the pooled estimator is tighter (more conservative toward the null), so the "clears p95"
  comparison is safe-but-approximate. The per-type table (own per-tensor nulls) is the rigorous version.
- **Alternative reading for the MLP extend:** the net-new action expert reads the *last layer's* residual via
  the block-causal prefix, so a large aligned last-layer-MLP edit may be **readout adaptation for the new
  consumer** rather than "reusing PaliGemma's semantic directions" — the weight geometry cannot distinguish
  these (Tier-2 function arm required).
- **Geometry-only, n=1, embedding untestable.** No function claim. One trajectory (generalisation is a
  stated limitation). The tied `embed_tokens` was dropped by the π0 port (openpi #669) → embedding ΔW₂ is
  not gate-verified; analysis is the 18×7 decoder spine + norms.
- **Task arithmetic is NOT refuted.** It is scoped to same-init/parallel FTs and excludes the
  sequential/different-init regime. We report a divergent prediction *in that excluded regime*: ΔW₂ is
  non-additive and (where resolvable) extend-aligned with ΔW₁, MLP-carried — neither ⟂ nor −ΔW₁.

## 4. Tier-2 routing
ρ_L non-disjoint at all r → **GO Tier-2**. Tier-2 (plan §7) adds the N5/N6 matched-FT nulls (turning
"> Haar" into "> unrelated-FT") and the function arm that gates promotion to any behavioural statement.
Specific Tier-1 predictions for Tier-2 to test causally: the **MLP-extend / last-layer-readout** concentration
and whether the attention-QK sign-ambiguity resolves under the function-ranked subspace.

## 5. Figures
`studies/lineage/pi/figures/e2_figures/` — fig1 pooled ρ_L vs r + Haar-p95 & pooled signed-a vs frozen
G-power band; fig2 per-type ρ_L (bootstrap CI); fig3 (type,layer) ρ_L heatmap (last-layer MLP); fig4 form
E_gain/C_route/f_perp per hop; fig5 per-tensor bin distribution + energy-wt headline. Every panel carries
the provenance footer + GEOMETRY-ONLY tag.

*Critic-revised (cross-model result-critic: 11/20 confirmed, 9 refuted). The key correction: per-type `a`
CIs show attention Q/K are sign-AMBIGUOUS (not "reverse"); only MLP+o+v significantly extend. Verdict stands
on the frozen instrument; energy-ranked geometry-only; function-ranked primary + N5 are Tier-2-pending.*
