# W12 — Gain vs Routing: the form of the LM re-weighting (RESULT, §9.6 deliverable)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Study.** PaliGemma 2 (SigLIP + Gemma 2) lineage. **Workstream.** W12 (exploratory extension;
**no confirmatory weight** — enriches the W7 synthesis + the conceptual note, cannot overturn
anchors A1/A2). **Date.** 2026-05-31. **Discipline.** Provenance-first; every claim stated as
**enrichment above the matched-random null** (§5/§6 honest-scope rule), never a raw fraction; the
develop-on-control → freeze → unblind-once firewall + an adversarial critic on a different base
model (sonnet) gate the result (W6/W9/W10/W11 protocol). Critic-revised (4 lenses, verdict
**supported**, 6 MAJOR + 9 MINOR precision fixes folded in below).

**Prereg.** `research/2026-05-31_w12_gain_routing_prereg.md` (vla-plan). **Freeze tag**
`w12-gain-routing-prereg` @ `0f4d81b` (UTC 2026-05-31T18:24:45Z), before any real ΔW split was read.
Harness branch `w12/gain-routing`. **Subject:** `ΔW = W_after − W_before`, AFTER = PG2-3b-pt LM
decoder, BEFORE = base gemma-2-2b decoder (the A1 PRIMARY-B / W1 extraction), all 26 layers × 7
projections = 182 weight matrices.

---

## 0. Headline

In W_before's SVD basis, `M = Uᵀ ΔW V` splits ΔW into **gain** (`‖diag M‖²`, rescale existing
pairings v_i→u_i), **in-span routing** (`‖offdiag M‖²`, recombine existing directions), and
**out-of-span** (`‖ΔW‖²−‖M‖²`, directions outside W_before's span) — each calibrated against a
matched-random-matrix null (the dimension-counting baseline the cited LLM literature omits).

**Two facts must not be conflated** (the critic's lead correction): an **enrichment** ratio (how
far above the random null) vs an **absolute energy** fraction.

- **Absolute energy of ΔW:** ~50% out-of-span, ~50% in-span; within in-span, **routing (off-diagonal)
  carries ≈99%** and gain (diagonal) ≈1%. By raw energy, **routing and out-of-span dominate; gain is
  a sliver (~0.5% of total).**
- **Enrichment above the null:** **gain is 18× its 1/r random expectation** (E_gain = 17.96
  [15.3, 21.5], **all 182/182** matrices, robust to the rank-matched null) — the single most
  statistically anomalous feature of ΔW. Routing is structured only **1.37×** above the uniform
  (C_route = 1.372 [1.33, 1.41]; 177/182). Out-of-span is **at the dimension-counting null**
  (0/7 types enriched → **¬H_new**, consistent with — not a replication of — W8).

**Tier-1 verdict (frozen §6 rule): MIXED, GAIN-ENRICHMENT-DOMINATED** — both gain (enrichment) and
routing (concentration) are real above the null; gain dominates *enrichment*, routing dominates
*absolute energy*. Top singular vectors **rotate** (same-index cosine 0.24–0.39 — the Jin/Si
signature present), with degeneracy ruled out (degen_route_frac ≤ 2e-3).

**Tier-3 (§6C causal) — enrichment ≠ function; a three-way gradient, not a clean dissociation:**
- **Text-forgetting (MMLU, W11-A axis) is routing-carried.** routing-only forgets free-standing text
  almost fully (R_cap_forget **0.98** [0.89, 1.07], MMLU 24.7% ≈ PG2-pt 24.8%); gain-only carries
  **~30%** of the forgetting (R_cap_forget **0.30** [0.21, 0.38], MMLU 40.9% — a real ~7pp drop below
  base 47.9%, **not** preservation, but far less than routing).
- **The multimodal install (RefCOCO) needs the out-of-span component.** The in-span reconstruction
  (gain+routing) recovers **0/300** RefCOCO boxes vs full 0.33 (`in_span` vs `full` comparison, valid);
  the gain-vs-routing carrier question on RefCOCO is genuinely undecidable (both in-span arms at
  floor → reported INVALID, a *separate* comparison).

**One line.** *The LM rewrite's single most anomalous weight feature — exact-gain, 18× above the
random baseline — is functionally minor (it carries ~30% of the forgetting and ~0.5% of the energy);
the energy and the function live elsewhere: routing (≈50% of energy) carries the text-forgetting,
and the out-of-span component (≈50% of energy, but at the random expectation) is necessary for the
vision install. The statistically anomalous component is not the functional one — the program's
KL≠capability / magnitude≠function lesson, now on the weight-decomposition axis.*

---

## 1. Tier-1 — gain vs routing vs out-of-span (the cut)

Stated as enrichment over the §5 matched-random null (calibrated exactly: E_gain→1, C_route→1,
f_perp→1−r²/mn; CONTROLS_OK, planted positive controls recovered to 1.0, N1 identity = 0).

| family (n=182) | value [95% CI] | vs frozen null | reading |
|---|---|---|---|
| **E_gain** (enrichment) | **17.96** [15.29, 21.54] | τ_gain p99 ≈ 1.07; **182/182** enriched (BH-FDR q=0.05); 182/182 under rank-matched null | gain (pairing-rescale) **18× chance** — most anomalous, but ≈0.5% of absolute energy |
| **C_route** (concentration) | **1.372** [1.332, 1.413] | τ_route p99 ≈ 1.005; **177/182** | routing structured above chance, weakly; ≈50% of absolute energy |
| **f_perp** (out-of-span) | per-type (below) | 0/7 types > null; **19/182 matrices** (all pass BH) | **¬H_new** (at the dimension-counting null) |
| same-index cos_u | 0.24–0.39 | (stable ⇒ 1.0) | top vectors **rotate** (Jin/Si) |

**f_perp is per-shape** (the pooled mean 0.497 has no single null — shape nulls span 0.111–0.750):

| type | observed f_perp | shape null 1−r²/mn | reading |
|---|---|---|---|
| q_proj / o_proj | 0.098 / 0.105 | 0.111 | at/below null |
| k_proj | 0.508 | 0.556 | below null |
| v_proj | 0.532 | 0.556 | below null |
| gate/up/down_proj | 0.745 / 0.745 / 0.743 | 0.750 | at null |

Every type is **at or below** its shape-specific null → ¬H_new holds type-wise. The **19/182**
individual matrices that exceed their null (f_perp excess 0.001–0.018) all pass BH-FDR at q=0.05
(p-floor 1/257 = 0.00389 < BH threshold 19·0.05/182 = 0.00522); they cluster in late v_proj
(L16–24, n=6) and mid-late MLP (down L19–23 n=5, up L12–16 n=4) — a mild pattern noted, not
verdict-altering (the type-level ¬H_new — 0/7 types ≥20/26 — stands).

**Per projection type** (E_gain / C_route): attention rows carry the strongest routing concentration
(q 1.67, o 1.48) at low out-of-span; MLP rows carry the largest gain enrichment (o 26×, gate 24×,
down 24×) at f_perp = the rectangular dimension-counting null. **Depth:** layer 0 is anomalous
(family E_gain ≈ 57), driven by a single **v_proj L0 outlier (E_gain ≈ 240, the dataset max, 11× the
next v_proj layer)** — v_proj E_gain mean 16.4 but **median ≈ 5.6** (bimodal; CI [5.9, 35.5] dominated
by L0). The family E_gain CI is robust to this single outlier.

**Honest scope.** The raw routing fraction (≈ `1−1/r` ≈ 0.99 by dimension-counting) is **never** the
finding; the finding is the *enrichment* E_gain ≫ 1 and the *concentration* C_route > 1 above the
matched-random band — the methodological contribution over Jin/Si/SVFT, which report raw rotation
without the dimension null.

## 2. Tier-3 — which component carries capability (§6C causal, GraftLM-E4 harness)

Four arms differ ONLY in the 182 decoder weight matrices (norms/embed/vision/projector held at
PG2 = CEILING): FLOOR = W_before; gain-only = W_before + U diag(M) Vᵀ; routing-only = W_before +
U offdiag(M) Vᵀ; in_span = gain+routing; full = W_after. δ = 0.10 frozen at `0f4d81b`. Arms
validated non-degenerate (distinct MMLU accuracies). RefCOCO acc@0.5 (install axis) + blank-image
MMLU (W11-A forgetting axis).

| arm | RefCOCO acc | MMLU acc | R_cap_forget (vs in_span) |
|---|---|---|---|
| FLOOR (base decoder¹) | 0.00 | 47.9% | 0 (retains text) |
| **gain-only** | 0.00 | **40.9%** | **0.30** [0.21, 0.38] (partial forget) |
| **routing-only** | 0.00 | **24.7%** | **0.98** [0.89, 1.07]² (forgets like PG2-pt) |
| in_span (gain+routing) | 0.00 | 24.2% | 1.0 |
| full (PG2-pt) | **0.33** | 24.8% | (= W11-A chance) |

- **Forgetting is routing-carried, gain partial** (routing R_cap_forget 0.98 vs gain 0.30) — and is
  **in-span** (in_span arm forgets fully). Recombining existing directions overwrites free-standing
  text far more than rescaling them does.
- **The install needs out-of-span — two distinct comparisons, do not conflate:** (a) the
  **gain-vs-routing carrier question on RefCOCO is INVALID** (both in-span arms 0/300, no in-span
  dynamic range to normalise); (b) the **OOS-necessity question is valid and conclusive**:
  `in_span` = 0/300 vs `full` = 0.33 — removing the out-of-span weight energy removes the entire
  install. **Caveat (critic):** this rules out *in-span sufficiency*; it does **not** prove the OOS
  energy is functionally *special* rather than simply being the ~75% of MLP ΔW that was trained — a
  random ΔW of the same norm also has ~75% OOS energy (untested whether that would install RefCOCO).
- KL≠capability lesson applies (capability metric primary): the most enriched component (gain) is not
  the functional carrier; the function lives in routing (forgetting) and out-of-span (install).

¹ **FLOOR is chimeric**: base Gemma2 decoder matrices + PG2 embed_tokens/extended vocab — MMLU 47.9%
is *not* comparable to standalone gemma-2-2b; intra-study R_cap (shared embed) is valid.
² Routing CI upper bound > 1 is bootstrap variance when the arm and the in_span ceiling are nearly
co-located on the forgetting axis; the point estimate 0.98 is the stable quantity.

## 3. §6B spectra cross-check + reconciliation

Same-index left-cosines 0.24–0.39 (top vectors rotate) coexist with high exact-gain enrichment:
diag(M)_i = u_iᵀ W_after v_i − σ_i measures rescaling of the OLD pairing, large even as W_after's
own singular vectors rotate away — the gain≠Δσ distinction the prereg flagged. Degeneracy is not the
explanation (degen_route_frac ≤ 2e-3 max, all types ≪0.2%; the §5 subspace concern is closed by this
energy bound).

**Reconciliation with the mechanism stack** (W12 adds, does not overturn — no confirmatory weight):
- **W1** (full-rank, depth-uniform ΔW): consistent; W12 adds the depth note (L0 anomaly via v_proj).
- **W4/W9** (re-weighting of existing features, ρ_novel≈0): the in-span new couplings (off-diagonal
  M) live by construction within W_before's span, so their outputs are bounded to W_before's
  representation space — *indirect* support for ρ_novel≈0. Whether those couplings produce
  activations the W9 SAE would classify as "known" is **untested by W12** (open).
- **W8** (¬H_new, out-of-span not enriched): W12 confirms ¬H_new in weight space **and adds a new,
  non-W8 result** — the *non-enriched* out-of-span component (≈75% of MLP ΔW by dimension-counting,
  not 0%) is **causally necessary** for the RefCOCO install. This is layered on ¬H_new, not a
  replication of W8 (which tested the activation subspace, not weight-space causal sufficiency).
- **W11** (text-forgetting): W12 localises it to the **routing** component of the weight delta.

## 4. §9 runbook execution + provenance

Preflight PASSED (base-init match 182/182 zero shape-mismatch; W1 LM-ΔW port reproduced
rel_frob 0.237880 + eff_rank 1440.315 to |Δ|=0; fp64 reconstruction identity 3e-15 on **all three
rectangular orientations** q/o/down — the rectangular shape families, plus planted positive controls
= 1.0 validating fp64 integrity of the projection) → develop-on-control → **adversarial harness
critic** (sonnet, 5 lenses → 4 CRITICAL + 9 MAJOR + 3 MINOR, all fixed) → **freeze**
`w12-gain-routing-prereg`@`0f4d81b` → controls-live (null calibrated to the analytic dimension-counting
expectation; CONTROLS_OK) → **unblind once** (base-pt headline) + §6C causal → **result critic**
(sonnet, 4 lenses, verdict supported, 6 MAJOR + 9 MINOR precision fixes folded) → this doc + fold.

**Control-driven fixes (pre-unblind, no real split read; W11-style):** (1) analytic matched-random
null replacing full-SVD-per-draw (rotation-invariance; validated to reproduce the empirically
computed shapes; 90-min timeout → seconds); (2) `check_recon=False` in the per-matrix unblind (the
O(n³) projector identity, validated in preflight on all 3 rectangular orientations + the positive
controls, was the runtime bottleneck).

**Disclosed leak.** The preflight build printed E_gain/f_perp for **3 specific layer-0 matrices —
q_proj, o_proj, down_proj** — to stdout before freeze. All are far above τ_gain p99 ≈ 1.07–1.10, so
threshold-setting was impossible from them (thresholds derive from the §5 null only). The dataset's
most extreme value (**v_proj L0, E_gain ≈ 240**) was **not** among the leaked three. No secondary
analysis or figure was tailored to the leaked values; all secondary analyses were preregistered in
the frozen harness, and the depth figure is rendered by the frozen job. Leak removed from the harness.

**Non-brokenness caveat (critic, §5).** The arms' distinct MMLU accuracies confirm valid text
generation but not that the in_span arm emits well-formed `<locDDDD>` boxes; a stronger check would
inspect the first RefCOCO token per arm. The OOS-necessity conclusion holds conditional on valid
output formats (logged as a follow-up).

**Artifacts (S3 `pg-lineage-769063704696`):** `results/w12_{preflight,controls,unblind,unblind_ptmix,
causal,figures}`. **Compute:** AWS `pg` launcher; CPU r-family for the weight decomposition (Standard
quota), g6e (L40S) for §6C generation; self-terminating. Figures rendered weight-free from the frozen
JSONs. **Critics:** sonnet (different base model), 2 workflows.

## 5. Caveats (travel with every external claim)
1. **Enrichment ≠ energy:** "gain-enrichment-dominated" means gain is 18× its random null; in
   *absolute* energy gain is ~0.5%, routing ~50%, out-of-span ~50%.
2. **Three-way gradient, not clean:** routing carries forgetting (0.98), gain partial (0.30),
   out-of-span necessary for install. gain-only is a real ~7pp MMLU degradation, not preservation.
3. **OOS-necessity** rules out in-span sufficiency for RefCOCO; it does not prove OOS is functionally
   special vs the trained-75%. RefCOCO gain-vs-routing is INVALID (in-span arms at floor).
4. **Scope:** base→pt LM decoder (the §2 estimand). PT→Mix is a logged secondary (§ secondary).
5. **No confirmatory weight** (parent §2.5): W12 enriches W7 + the conceptual note; cannot overturn A1/A2.

## 6. PT→Mix secondary (logged) — the form is stable across stages, the balance shifts

The logged secondary applies the same frozen shape-keyed thresholds to the **PG2-pt → PG2-mix** ΔW
(the W6 instruction/task-tuning step, W_before = PG2-pt, W_after = PG2-mix). Verdict: also **MIXED,
gain-enrichment-dominated, in-span (¬H_new)** — E_gain **4.24** [3.66, 4.90] (182/182 enriched),
C_route **1.566** [1.53, 1.61] (180/182 structured), out-of-span **0/182** above null. But the
balance shifts vs the base→pt rewrite: the second fine-tune is **less gain-enriched (4.2× vs 18×)**
and **more routing-concentrated (1.57× vs 1.37×)**. The *form* (gain-enriched, in-span, no new
directions) is **qualitatively stable across both fine-tuning stages**; the *magnitude* of
gain-enrichment is largest at the big multimodal-pretraining step and smaller at instruction tuning.
§6C causal was not re-run for pt-mix (base→pt is the headline). Scope: PG2-pt→mix; logged secondary,
no confirmatory weight.
