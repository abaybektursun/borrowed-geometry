# E2b result — the LM-tower reuse trajectory (Gemma-1-2B → PaliGemma-1 → π0)

**§9.6 deliverable. Tier-1, CPU weight-spine. GEOMETRY ONLY — computation untested.**

> **POST-VERIFICATION STATUS — ALL CLOSED (2026-06-01, re-aggregation `pi-e2-reagg-v3`).** The 4-lens
> cross-check returned **needs-correction, not rework**; the frozen extraction + firewall prose were clean
> (waterfall, pinned G-power gate, 5-estimand BH-BY=2520, energy-weighted pooling verified vs
> `e2_lm_geometry.py @ 0ca8dc16`). All three follow-up items are now resolved (pure re-aggregation over the
> frozen per-tensor table — NO re-extraction): **(1) decisive L17 check** — pooled-`a`-excl-L17-MLP =
> +0.672/+0.663 SURVIVES the band → `backbone_wide_MLP_extend` (rule pre-registered before the number, tag
> `pi-e2-reagg-prereg`; §4 Step-0); **(2) per-type signed-`a` CIs re-frozen** (`by_type_a`, reproduce
> exactly — §1, post-hoc caveat dropped); **(3) figures regenerated** from the corrected map (fig5 r8
> hatched/inconclusive, fig4 cross-hop caveat, fig2 +signed-`a` panel + k/v near-null, new fig6 the L17
> story). Extraction provenance unchanged at `pi-e1-instrument-freeze-v2 / 0ca8dc16`.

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
positive (extend) alignment.**

**The frozen estimator's bin is EXTEND, with a small magnitude.** `classify_reuse` on the pre-registered
pooled energy-weighted scalars returns `headline_bin_per_r = {r8: partial_reuse (sign G-power-suppressed),
r16: extend, r32: extend, r64: extend}` — i.e. **EXTEND at every power-resolvable r**. Two qualifiers,
both *separate* from the bin and neither overriding it: (i) the **absolute reuse fraction is small** (ρ_L
0.5–2.5%; ≳97% of ΔW₂ lies outside ΔW₁'s top-32 at r=32 — small-magnitude is not the pre-registered
decision variable, so it does not relabel the bin to "partial"); (ii) the pooled "extend" is
**energy-weighted and concentrated in the last-layer MLP**, which — critically — is *not* where ΔW₂ most
overlaps ΔW₁'s span (see the energy-vs-overlap dissociation below and §3). **The L17-readout confound is
now resolved (§4 Step-0, pre-registered `pi-e2-reagg-prereg`): the positive sign SURVIVES excluding
L17-MLP at both r and is positive across all 18 layers → the MLP-extend is *backbone-wide*, not an
L17-readout artifact.** So: **EXTEND (frozen bin), low-magnitude, backbone-wide MLP-carried positive sign
(geometric); task-specificity (N5) still untested.**

- **Not disjoint.** Pooled (energy-weighted) ρ_L clears the Haar-p95 null at every r: 0.0053 vs 0.0020 (r8),
  0.0085 vs 0.0040 (r16), 0.0142 vs 0.0080 (r32), 0.0248 vs 0.0159 (r64) — ≈1.5–2.6× the random-rotation
  baseline. Under BH-BY (q=0.05, 2520-test family = 5 estimands {ρ_L,ρ_R,ρ_J,a_pos,a_neg} × 4 r × 126
  matrices) ρ_L/ρ_R/ρ_J are rejected on 498/504/504 of the 504 (matrix×r) tests per estimand.
  **Absolute ρ_L is small (0.5–2.5%)**: because r≪d the forced-overlap floor is ≈0 and the
  most energy ΔW₂ *can* place in a top-r subspace is small — this is **enrichment above chance, NOT a claim
  that FT#2 predominantly reuses FT#1's span** (≳97% of ΔW₂ lies outside ΔW₁'s top-32 at r=32).
- **Signed direction, by r:** the load-bearing signed call rests on **r=32 (a-halfwidth 0.373) and r=64
  (0.249)** — both comfortably clear of the 0.5 G-power threshold — where pooled a ≈ +0.72/+0.71 (well
  above the N1 band) → **extend**. **r=16:** by the *frozen* rule (a-halfwidth 0.4999 ≤ 0.5) the instrument
  marks it resolvable and bins it **extend**; we report that bin but **do not lean on it**, because the
  frozen halfwidth sits 1e-4 below threshold and the signed call is already carried by r=32/64.
  **r=8 is INCONCLUSIVE on sign** (a-halfwidth 0.749 > 0.5): ρ_L clears the null (~2.7×) but the signed
  trichotomy is suppressed per the frozen G-power rule — r=8 contributes only ρ_L-enrichment evidence, not
  a bin.
- **G-power halfwidth provenance (disclosure).** The frozen freeze-v2 halfwidths actually used were
  **0.749 / 0.4999 / 0.373 / 0.249** (r8/16/32/64), which **diverge from the pre-registered spec values**
  0.748 / 0.484 / 0.318 / 0.243 — materially at r16 (0.484→0.4999, crossing onto the passing side of the
  exact 0.5 gate) and r32 (0.318→0.373) — a batched-vs-loop MC re-sequencing in the v2 vectorisation
  re-touched a pre-registered gate. The a-null halfwidth is spectrum-dependent, so a single synthetic
  value applied to 126 heterogeneous tensors is already an approximation; this is why the signed verdict is
  confined to r=32/64, where both the frozen and prereg halfwidths are clear of 0.5.

**Per-type at r=32 (bootstrap 95% CI over the 18 layers) — the load-bearing detail.** *Provenance: these
per-type signed-`a` CIs are now emitted by the re-frozen aggregation `infra/pg/e2_aggregate.py::by_type_a`
(tag `pi-e2-reagg-v3`, seed 1337, n=18-layer resampling unit — the SAME unit as `by_type_rho_L`; extraction
data unchanged at `…-v2 / 0ca8dc16`). They **reproduce the table below exactly** — the earlier "post-hoc"
caveat is closed; the Q/K sign-ambiguity (CI crosses 0) is provenance-clean.*

| type | abs ρ_L | Haar-p95 | enrich | signed a [95% CI] | reading |
|---|---|---|---|---|---|
| up_proj | 0.0030 | 0.0020 | 1.51× | **+0.95 [+0.90,+0.99]** | extends (sign-consistent all 18 layers) |
| gate_proj | 0.0052 | 0.0020 | 2.60× | **+0.77 [+0.54,+0.94]** | extends |
| o_proj | 0.0321 | 0.0159 | 2.01× | **+0.70 [+0.49,+0.88]** | extends |
| down_proj | 0.0296 | 0.0158 | 1.88× | **+0.52 [+0.33,+0.71]** | extends |
| v_proj | 0.1515 | 0.1273 | 1.19× | **+0.33 [+0.06,+0.56]** | extends (CI excludes 0) |
| q_proj | 0.0269 | 0.0160 | 1.68× | −0.22 **[−0.49,+0.07]** | sign-AMBIGUOUS (CI crosses 0) |
| k_proj | 0.1537 | 0.1280 | 1.20× | −0.20 **[−0.43,+0.06]** | sign-AMBIGUOUS (CI crosses 0) |

**Reading (corrected from the draft):** the **MLP (gate/up/down) + o_proj + v_proj** are positively signed
(per-type a CIs > 0, re-frozen `by_type_a` @ `pi-e2-reagg-v3`). The **attention Q/K projections are NOT
significantly signed** — their per-type a is negative in point estimate but the bootstrap CI crosses zero,
so the earlier "Q/K reverse" reading is **not statistically supported**; Q/K are mixed/sign-ambiguous, not
reversing. A per-*tensor* minority (20/126 **at r=32**, mostly specific mid-layer attention matrices —
including a few v_proj layers, e.g. L11 a=−0.63, L15 a=−0.51, which the positive v-type average masks) does
individually bin `overwrite_undo` (these are per-tensor reads, r-dependent — 0 tensors bin undo at r=8), but
this is per-tensor heterogeneity, not a per-type Q/K signature.

**Energy-vs-overlap dissociation (do not skip — the central interpretive point).** "Extend" is read off the
**sign** of the overlap; the **magnitude** of the overlap points the other way. The MLP (up/gate/down) has
the **lowest absolute ρ_L of any type** — up/gate ρ_L 0.0030/0.0052 sit essentially **at** their Haar floor
(0.00195) — so their confident +a is a *confident sign on a near-null overlap*; only down_proj carries any
MLP overlap magnitude. The **highest geometric overlap lives in attention K/V** (ρ_L ≈ 0.15, ~30–50× the
MLP) — and K/V are precisely the **sign-ambiguous** types. So the energy-weighted "extend" headline and the
geometric-overlap picture **disagree**, and per the spec that disagreement *is* the finding: ΔW₂ is
non-rotation-random w.r.t. ΔW₁ with a weak, positive, **energy-concentrated** MLP alignment, while the
directions where ΔW₂ most overlaps ΔW₁'s span (K/V) have **unresolved** sign. "MLP-extend-dominant" must be
read as *energy-dominant*, **not** "the MLP is where geometric reuse concentrates" (it is the opposite).

The pooled headline "extend" is **energy-weighted and MLP-driven**: the high-energy MLP (esp. the
last-layer readout, L17 down/gate/up rel_frob 1.26/1.02/0.92 vs PaliGemma) dominates ‖ΔW₂‖². A
count-democratic aggregate is more mixed (r32: 77 extend / 28 partial / 20 undo / 1 disjoint).

"The directions FT#1 built" = the **top singular directions of ΔW₁** (a geometric construct); whether
those directions are functionally load-bearing in PaliGemma-1 is untested — that is the **function-ranked
r** of Tier-2 (§3.5).

## 2. The form of each hop (§3.1, secondary, own-basis)

Each hop in its OWN W_before SVD basis (FT#1 in W0, FT#2 in W1; the Form and Reuse frames overlap
0.076 vs a 0.016 random floor = **~4.75× random** — moderately correlated but substantially non-collinear,
*not* "independent"; each estimand is still scored against its own null, so the separation discipline
holds). Both hops are **gain-enrichment-dominated**:
E_gain ≈ 25 (FT#1) / 19 (FT#2) over the 1/r null (each z-scored against its OWN N1 band), C_route ≈ 1.4,
f_perp ≈ 0.60 (≈60% of each edit outside the substrate top-span). **The same QUALITATIVE pattern was seen
for PaliGemma-2/Gemma-2 in W12 (gain-enrichment-dominated, majority out-of-span); a NUMERIC comparison
(E_gain 19 vs W12's 18) is PROHIBITED** by the Gemma-1/Gemma-2 generation boundary — the null bands differ
by architecture, so the point-estimate similarity carries no evidential weight. This result stands on its
own null and does not require the W12 prior.

## 3. Honesty / scope (mandatory)

- **Reuse = "> Haar null", not "> unrelated FT".** N5 (Tier-2) is unrun; beating r/d at r≪d is a weak bar
  (FT#1's top directions are likely the backbone's high-energy modes any FT edits). The signed split
  (positive MLP a) is N5-independent. The readout confound it was exposed to — that the positive a is
  carried by the **last-layer MLP** the net-new action expert reads — has now been **resolved by the
  pre-registered L17 re-check (§4 Step-0): the signed-extend SURVIVES excluding L17-MLP at both r (+0.672/
  +0.663 vs band +0.348/+0.246) and the MLP `a`-per-layer is positive across all 18 layers → backbone-wide,
  NOT an L17-readout artifact.** What remains untested is **task-specificity**: N5 (does an *unrelated* FT
  reuse ΔW₁'s directions just as much?) is Tier-2. So the signed MLP-extend is now a robust *geometric*
  statement, but "non-rotation-random" ⇏ "task-specific semantic reuse" until N5.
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
ρ_L non-disjoint at all r → **GO Tier-2**. The free CPU re-check below ran first (it gated whether the
MLP-extend prediction is even worth carrying into N5).

**Step 0 — DONE (re-aggregation `pi-e2-reagg-v3`, rule pre-registered `pi-e2-reagg-prereg` before the
number; `results/e2_reagg/`). Verdict: `backbone_wide_MLP_extend` — the signed-extend is NOT an
L17-readout artifact.** Pooled signed-`a` with the three L17-MLP tensors EXCLUDED is **+0.672 (r=32) /
+0.663 (r=64)** — barely below the full +0.721/+0.713 — and both clear the same-null exL17 a-band upper
edge (+0.348 / +0.246) by ~2×. Graded exclusion of the top-{1,2,3,5,10} highest-energy tensors barely
moves it (0.72→0.69→0.68→0.69), so it is **not** an energy-artifact; dropping all of L17 (q/k/v/o too)
gives the same +0.67/+0.66. The MLP `a`-per-layer profile is **positive at all 18 layers** (17/17 of
layers 0..16 > 0; mid-layers L12–16 dip to ~0.34–0.54 but stay positive). By the frozen rule this is
**backbone-wide MLP-extend as a GEOMETRIC statement** — the readout-adaptation confound is resolved in
favour of backbone-wide; **task-specificity (N5) remains untested**.

**Then Tier-2 (plan §7), in order:** (1) **N5 FIRST** — the architecture-intrinsic matched-FT null (does an
*unrelated* fine-tune of the same backbone reuse ΔW₁'s directions just as much?), the load-bearing missing
control that turns "> Haar" into "> unrelated-FT"; (2) **N6** deflation; (3) only then the **function arm**
+ the function-ranked-r PRIMARY verdict that gates any behavioural statement. Specific Tier-1→Tier-2
predictions to test causally: the L17-readout concentration (does the MLP-extend survive L17 exclusion and
N5?), and whether the attention-K/V sign-ambiguity — *where the geometric overlap actually concentrates* —
resolves under the function-ranked subspace.

## 5. Figures
`studies/lineage/paligemma1-pi0/figures/e2_figures/` — fig1 pooled ρ_L vs r + Haar-p95 & pooled signed-a vs frozen
G-power band; fig2 per-type ρ_L (bootstrap CI); fig3 (type,layer) ρ_L heatmap (last-layer MLP); fig4 form
E_gain/C_route/f_perp per hop; fig5 per-tensor bin distribution + energy-wt headline.

**⚠ FIGURES PENDING REGENERATION (do not cite until rebuilt — they predate the post-critic fold):**
- **fig5** prints the *retracted* bins in its title (`r8:partial_reuse, r16:extend`, read literally from
  `headline_bin_per_r`). Rebuild so **r8 = "ρ_L-only / signed INCONCLUSIVE (G-power)"** (hatched, not a
  named bin) and **r16 = "extend (borderline, a-hw=0.500)"**.
- **fig4** plots E_gain 25 (FT#1, Gemma-1 substrate) and 19 (FT#2, PaliGemma-1 substrate) on one shared
  axis — a cross-substrate juxtaposition the firewall forbids. Add the on-panel caveat *"each z-scored vs
  its OWN null; not numerically comparable across hops; no declining-gain trend implied"* or split the axes.
- **fig2** shows only sign-blind ρ_L (k/v tallest — could read as contradicting the MLP-extend text). Add a
  **per-type signed-`a` panel** (so the load-bearing sign claim is figure-backed) and annotate k/v
  `d_out=256` (null ≈ 0.125 → their tall ρ_L is *near-null*, not high enrichment).

Once rebuilt, every panel carries the provenance footer + GEOMETRY-ONLY tag.

*Verification-revised 2026-06-01 (4-lens adversarial cross-check on top of the earlier cross-model
result-critic). Folded: headline = frozen bin EXTEND (small-magnitude) not "partial"; per-type `a` CIs
flagged post-hoc (pending `by_type_a` re-freeze); G-power halfwidth drift disclosed (signed call confined to
r=32/64); energy-vs-overlap dissociation made explicit (MLP lowest ρ_L, K/V highest but sign-ambiguous);
the signed-MLP-extend connected to its L17 readout confound; "≈independent"→~4.75×; 126-vs-504 multiplicity
unit fixed. Remaining: regenerate fig5/fig4/fig2; compute pooled-`a` sans-L17 (free). The earlier cross-model
result-critic (11/20 confirmed, 9 refuted) had corrected "Q/K reverse" → sign-AMBIGUOUS; that stands. Verdict
stands on the frozen instrument; energy-ranked geometry-only; function-ranked primary + N5 are Tier-2-pending.*
