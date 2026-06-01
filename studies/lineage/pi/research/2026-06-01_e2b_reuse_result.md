# E2b result — the LM-tower reuse trajectory (Gemma-1-2B → PaliGemma-1 → π0)

**§9.6 deliverable. Tier-1, CPU weight-spine. GEOMETRY ONLY — computation untested.** Every verdict below
is a statement about *where ΔW₂ writes relative to ΔW₁'s directions*, not about what π0 computes. The
function arm (plan §7) is Tier-2 and NOT run; until it is, none of this touches behaviour.

**Provenance.** `e2_geometry.json` @ `results/e2_lm_geometry/` (bucket `pg-lineage-769063704696`),
frozen instrument **`pi-e1-instrument-freeze-v2`** (`reuse_estimators.py` sha256 `693a7d04…`,
`gain_routing.py` `c7389652…`, git `0ca8dc16`; E1 calibration 13/13). Inputs: `google/gemma-2b@9cf48e52`
(W0), `google/paligemma-3b-pt-224@35e4f46` LM tower (W1), `lerobot/pi0_base@26b99b94` backbone (W2, sealed
by E1.5). Both HALT gates green (E0a init-family PASS, E0b-load same-frame PASS). Preflight: recon 1.7e-15;
isotropic straddle 0.01563 vs 0.01562; planted-UNDO a=−1.0 ρ_L=1.0; shuffle ρ_L=0.0155 (≈ r/d null) — all asserted.

---

## 1. The primary verdict (geometry-only)

**FT#2 (π0) does NOT build disjoint to FT#1, and does NOT uniformly overwrite it. It PARTIALLY REUSES
FT#1's update directions with a *structured, sign-split* geometry — extend-DOMINANT by energy, but with
a clean by-component division of labour.**

- **ρ_L clears the architecture-intrinsic Haar null at every r** (pooled, energy-weighted): 0.0053 vs
  p95 0.0020 (r8), 0.0085 vs 0.0040 (r16), 0.0142 vs 0.0080 (r32), 0.0248 vs 0.0159 (r64) — i.e. FT#2
  writes into FT#1's top-r directions at **≈1.5–2.6× the random-rotation baseline**. So this is NOT
  `build_disjoint`. Under BH-BY (q=0.05, 2520-test family) ρ_L/ρ_R/ρ_J are rejected on essentially all
  126 matrices (498/504/504).
- **The signed alignment is positive and large in aggregate** (pooled a ≈ +0.68→+0.72 across r, above its
  N1 band) → energy-weighted, FT#2 **reinforces (extends)** FT#1's directions rather than reversing them.
- **Per-type (r=32), the structure splits cleanly** (ρ_L enrichment over p95 ; signed a):
  - **MLP extends**: gate_proj 2.60× / a +0.77, up_proj 1.51× / a +0.95, down_proj 1.88× / a +0.52.
  - **o_proj extends**: 2.01× / a +0.70.
  - **attention Q/K REVERSE**: q_proj 1.68× / a **−0.22**, k_proj 1.20× / a **−0.20**; v_proj mild +0.33.
  - ~16% of matrices (20/126, concentrated in **mid-layer L10–13 attention q/k/v**) individually bin
    `overwrite_undo` (a significantly < 0). a_pos is rejected on 229 tests, a_neg on 53.

**Reading:** π0's backbone fine-tune **extends the MLP transform PaliGemma built (most strongly at the
last-layer readout) while partially reversing some of PaliGemma's mid-layer attention re-orientation.**
The headline "extend" is the energy-weighted aggregate; it is *not* uniform (see §3 honesty).

`r=8` reports `partial_reuse` not `extend` **only because** the signed `a` is unresolvable there: the
frozen E1 G-power half-width at r=8 is 0.749 > 0.5, so per the pre-registered rule `a` is suppressed and
only ρ_L (which clears the null) is read. This is a *resolution* limit, not evidence of disjointness.

## 2. The form of each hop (§3.1, secondary, own-basis)

Measured in each hop's OWN W_before SVD basis (FT#1 in W0, FT#2 in W1 — never one edit in two frames;
the Form/Reuse frames overlap only 0.076 vs a 0.016 random floor, i.e. ≈ independent). Both hops are
**gain-enrichment-dominated**: E_gain ≈ 25 (FT#1) / 19 (FT#2) over the 1/r null, C_route ≈ 1.4,
f_perp ≈ 0.60 (≈60% of each edit lies outside the substrate's top-span). This is **independently
consistent with** the PaliGemma-2 W12 finding (E_gain ≈ 18, gain-enriched-but-low-energy) — but it is a
SEPARATE measurement on the Gemma-1 lineage, **not** the PG2 prior transferred numerically (the firewall
forbids that across the generation boundary; the agreement is corroboration, not import).

## 3. Honesty / scope (mandatory caveats)

- **"Reuse" here means "> the Haar (rotation) null", NOT "> an unrelated fine-tune".** The plan's N5
  architecture-intrinsic matched-FT control (does an *unrelated* FT of the same backbone reuse FT#1's
  directions just as much?) is **Tier-2 / GPU and NOT run**. Beating the Haar null at r≪d is a weak bar:
  it shows FT#2 is *not rotation-random* w.r.t. FT#1, but cannot yet show the reuse is *task-specific to
  the FT#1→FT#2 relationship*. The signed split (extend vs undo by component) is the stronger, N5-independent signal.
- **Enrichment ≠ magnitude.** Absolute ρ_L is small (0.5–2.5%) because r≪d; the forced-overlap floor is
  ≈0 at these r. "Extends FT#1's directions" = "writes into them above chance + with positive sign", NOT
  "most of FT#2's energy reuses FT#1".
- **The headline is energy-weighted and the energy is concentrated.** The last-layer MLP (L17 down/gate/up,
  rel_frob 1.26/1.02/0.92 vs PaliGemma) carries outsized ‖ΔW₂‖² and drives the pooled "extend". A
  democratic (count) aggregate is more mixed (e.g. r32: 77 extend / 28 partial / 20 undo / 1 disjoint).
- **Alternative reading for the last-layer-MLP extend:** the net-new action expert reads the *last layer's*
  residual via the block-causal prefix, so a large, aligned last-layer-MLP edit may be **readout adaptation
  for the new consumer** rather than "reusing PaliGemma's semantic directions". The weight geometry cannot
  distinguish these — Tier-2 function arm required.
- **Geometry-only, n=1, embedding untestable.** No function claim (the backbone feeding a net-new expert
  means a reused backbone says nothing about whether π0's *policy* reuses PaliGemma's computation). One
  trajectory; generalisation is a stated limitation. The tied `embed_tokens` was dropped by the π0 port
  (openpi #669), so embedding ΔW₂ is not gate-verified — analysis is the 18×7 decoder spine + norms.
- **Task arithmetic is NOT refuted.** Task arithmetic (2212.04089) is scoped to same-init/parallel FTs and
  explicitly excludes the sequential/different-init regime. We report a *divergent prediction in that
  excluded regime*: ΔW₂ is non-additive and sign-structured relative to ΔW₁ (extend-dominant with a
  localised undo counter-current), not "FT#2 ⟂ FT#1" and not "FT#2 = −FT#1".

## 4. Tier-2 routing

ρ_L is **non-disjoint at all r → GO Tier-2** (the reuse claim survives Tier-1; it is not falsified). Tier-2
(plan §7) gates promotion of any of this to a *function* statement and adds the N5/N6 matched-FT nulls that
turn "> Haar" into "> unrelated-FT". The signed extend/undo split + the MLP-vs-attention division are the
specific Tier-1 predictions Tier-2 should test causally.

## 5. Figures
`studies/lineage/pi/figures/e2_figures/` — fig1 pooled ρ_L vs r + Haar-p95 & pooled signed-a vs frozen
G-power band; fig2 per-type ρ_L (bootstrap CI); fig3 (type,layer) ρ_L heatmap (depth structure / last-layer
MLP); fig4 form E_gain/C_route/f_perp per hop; fig5 per-tensor bin distribution + energy-wt-pooled headline.
Every panel carries the provenance footer + GEOMETRY-ONLY tag.

*Critic-revised (cross-model result-critic, §9.6). Verdict stands on the frozen instrument; corrections
folded into §1/§3.*
