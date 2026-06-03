# PRE-REGISTRATION — W14 / Does the fine-tuning change concentrate into a small set of behaviorally-causal *edges* (feature→feature couplings), and can protecting the forgetting-edges preserve a capability through fine-tuning?

**Intended path:** `studies/lineage/paligemma2/research/2026-06-02_w14_edge_attribution_prereg.md` (sibling of W12/W13). The `paligemma2/research/` tree lives on the W12-lineage branch, not `main`; place this file there and create a fresh worktree `../ntm-frozen-gemma-w14` before tagging the freeze.

> **Why this experiment exists.** W12 showed the function (text-forgetting) is carried by **routing** — the off-diagonal of `M = UᵀΔWV`, i.e. the *coupling* between feature directions — not by gain (diagonal) and not by raw energy. But W12 measured routing in **weight energy**, and the program's own meta-thesis is that **energy ≠ function** (`2026-06-02` blog §8). W14 measures the same coupling object **function-weighted and per-edge**: it uses gradient-based causal edge attribution (EAP-IG) to localize *which* couplings causally carry the forgetting and *which* couplings carry the grounding install, then tests whether protecting the forgetting-edges during a new fine-tune preserves the capability. This is the node→edge correction the "SAE catalogs nodes, the change rewires edges" critique demands, and the function-weighted instrument the energy≠function principle requires.

---

## 0. Status + provenance

- **Status:** PRE-REGISTRATION, frozen before any real edge-attribution score or behavioral graft is read (§7). Post-freeze **exploratory extension** (workstream **W14**, sibling of W12/W13). **NO confirmatory weight** against the lineage anchors (parent spec §2.5): W14 enriches/qualifies the energy≠function meta-thesis with a function-weighted edge map; it cannot overturn anchors A1/A2.
- **The claim under test, plainly.** W14 tests a NEW proposition not pre-registered earlier: *the behavioral effect of ΔW concentrates into a small, localizable set of feature→feature edges, distinct for forgetting vs install, and the forgetting-edges are protectable.* This is W12's "routing carries the forgetting" read **causally and per-edge** rather than in weight-energy.
- **Parent spec (frozen):** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10` (`80b1167`). Inherits the discovery/confirmation split, the control trinity, the blind protocol, and the provenance-first schema.
- **Siblings reused (and the exact limits of that reuse):**
  - **W12** (`w12-gain-routing-prereg`; `infra/pg/gain_routing.py`) — the `M = UᵀΔWV` basis machinery and the routing-carries-forgetting result W14 lifts from weight-energy to per-edge causal. **W14 does NOT inherit W12's energy nulls** — they are the wrong instrument here (the whole point is energy≠function). W14 builds new edge-level nulls (§4).
  - **GraftLM E4 / EQ1** (`graftlm-capreadout-prereg`; `e4_compress_curve.py`, `e4_capability.py`) — the **no-retrain weight-graft → capability** harness. EAP-IG is the efficient first-order *estimator* of "which edges, if grafted/reverted, move the behavior"; the **exact graft on the top-K edges is the validator** (§4-V). The subspace-necessity ladder (random-init rank-512/1024 install ~0% capability) anchors the random-edge null.
  - **W11-A** (`w11-behavioral-closure`; `results/w11_legA_unblind`) — the MMLU capability axis (the forgetting readout) and the full-FT retention figure the §6 payoff arm must beat.
- **Compute:** AWS `pg` ephemeral self-terminating launcher (`aws-pg` skill, `infra/aws_pg/`). **NO Modal** (`no_modal_credits`). Tier-1 (edge attribution + exact-graft validation) is **forward/backward-only, no training** → `g6e`. The §6 payoff arm trains and is gated/secondary. GPU budget §8.
- **Design doctrine (inherited):** Platt strong inference · blind analysis · controls beat the right null · ICH E9 estimand discipline · provenance-first · claims backed by number + CI + null before any figure · the simplest design that decisively answers wins.

> **Provenance discipline (parent CLAUDE.md — non-negotiable).** No baseline number is baked into this prose. Every numeric anchor is a **recompute pointer**, regenerated from its artifact at analysis time with a read-time SHA:
> - MMLU after / base / floor (the forgetting axis and the §6 retention target) → recompute from `results/w11_legA_unblind/out/legA_unblind.json`; the full-FT-at-matched-RefCOCO retention number the payoff arm must beat → recompute from a fresh full-FT run + `docs/BASELINES.md @ <SHA>` (run `python scripts/compute_baselines.py > docs/BASELINES.md` first).
> - the routing-carries-forgetting prior (R_cap from routing-only reconstruction vs gain-only) → recompute from `results/w12_unblind/out/unblind_base-pt.json`; **NOT** quoted here as a frozen number.
> - the RefCOCO install rank-cliff and CEILING/FLOOR → recompute from `results/e4_capreadout_sweep` and `results/eq1_*`.

> **The energy-trap rule (W14's defining hazard, inherited from W12/W13).** Edge importance is **behavioral/causal** (EAP-IG leverage on the task metric, validated by exact graft), **never** edge weight-magnitude. An edge selected by ΔW-magnitude alone is rejected at review — that is the exact instrument energy≠function says is blind.

---

## 1. Mission tie-in, question, competing hypotheses + falsification table

**Mission tie-in.** The mission is open-ended understanding of *what fine-tuning preserves/changes + the mechanism* (`project_mission_reframe`), and the program's success bar is **predictive + practical** (`project_success_criteria`). W1+W4+W8+W9+W11+W12 establish the LM is rewritten full-rank, in-span on the read side, with the forgetting carried by routing (coupling) not gain. W14 asks whether that coupling **localizes causally** into a small protectable edge set — the step that turns "routing carries the forgetting" from a weight-energy description into a function-weighted map with an engineering payoff (protect the forgetting-edges → preserve the capability).

**The question (one sentence).** *Does the behavioral effect of ΔW concentrate into a small set of feature→feature edges — distinct edges for text-forgetting vs grounding-install — such that (a) the top forgetting-edges causally carry the MMLU loss above a random-edge null, (b) the top install-edges causally carry the RefCOCO install above that null, and (c) freezing the forgetting-edges during a new fine-tune preserves MMLU at matched RefCOCO better than full fine-tuning?*

**The object & the readouts.** The "edges" are the ΔW-induced changes to the component→component couplings in the decoder's computational graph (attention-head and MLP read/write edges in the residual stream; escalate to feature→feature edges via a cross-layer-transcoder replacement model only if component-level is too coarse — §3 staging). EAP-IG gives each edge a first-order causal leverage score on a chosen metric:
- **Forgetting-edges** — start from AFTER, revert edges toward BEFORE; the edges whose reversion most restores MMLU. Metric = MMLU answer-token logit margin.
- **Install-edges** — start from BEFORE, apply edges from AFTER; the edges whose application most installs RefCOCO. Metric = RefCOCO `<loc>` emission / acc@0.5.

| Hypothesis | Meaning | Primary-readout prediction | Killed by |
|---|---|---|---|
| **H_edge-local** (ours) | the effect concentrates into a small edge set; forgetting-edges and install-edges are **distinct**; both beat the random-edge null | top-K (K ≤ frozen `K*`) forgetting-edges recover ≥ `R*` of MMLU vs ≤ random-edge null; top-K install-edges install ≥ `R*` of RefCOCO vs null; Jaccard(forgetting, install) < frozen `J*` | top-K recovers no more than the random-edge null at K* (no localization), **OR** forgetting/install edge sets coincide (Jaccard ≥ `J*`) → **our framing FALSIFIED**: the coupling does not localize / is not separable |
| **H_diffuse** (the falsifier) | the effect is spread across ~all edges (the change is edge-irreducible, mirroring the full-rank weight result) | top-K leverage ≈ random-K leverage for all K ≪ \|E\|; no knee | top-K ≫ random-K with a clear knee → localized, H_diffuse falsified |
| **H_energy-trap** (artifact to refuse) | edges selected by ΔW-magnitude "work" | magnitude-top-K recovers behavior while EAP-IG-top-K and magnitude-top-K **diverge** | guarded by §4: the binding selector is EAP-IG leverage validated by exact graft; magnitude-top-K is reported only as the **null-of-record** that energy≠function predicts should FAIL |
| **H_install≠coupling** (honest caveat, not a competitor) | install is carried by out-of-span *new directions*, not couplings between existing components → the install-edge map under-localizes by construction | install-edge top-K recovers **less** than forgetting-edge top-K; exact full-ΔW graft ≫ best edge graft for install | not a failure of W14 — it is a **pre-stated limitation** (§9): the edge instrument sees couplings among existing components; genuinely new directions are out of its span. Reported, not hidden. |

**H_edge-local and H_diffuse make opposite predictions on the top-K-vs-random-K leverage curve.** That is the crux (Platt), and it is decisive *only* because edge importance is causal+behavioral (EAP-IG validated by exact graft), not weight-magnitude.

**Prior (direction, not threshold).** W12 (routing carries forgetting; recompute) predicts forgetting-edges exist and concentrate in the routing (off-diagonal) couplings. EQ1 (random subspace installs 0) predicts the install-edges are **specific**, so a random-edge null should install ~0 — that null is well-defined here (unlike the degenerate full-rank-random case W13 hit).

---

## 2. Estimand (ICH E9 — five attributes)

1. **Population.** Edges of the LM-decoder computational graph: residual-stream read/write edges among the 26 layers × {attn heads, MLP} components (exact edge set + count recompute from the model config at preflight; embeddings + final norm excluded, logged). Tier-2 (conditional): feature→feature edges of a cross-layer-transcoder replacement model.
2. **Treatment/contrast.** `ΔW = W_after − W_before` (AFTER = `paligemma2-3b-pt-224` LM decoder; BEFORE = base `google/gemma-2-2b` decoder; the W1/W12 extraction). The contrast is **EAP-IG edge-leverage of the ΔW-on-edge vs the random-edge null**, separately for the forgetting metric (MMLU) and the install metric (RefCOCO).
3. **Variable (primary).** Two: (a) `R_forget(K)` = fraction of MMLU loss recovered by reverting the top-K forgetting-edges, vs random-K; (b) `R_install(K)` = fraction of RefCOCO installed by applying the top-K install-edges, vs random-K. Plus the **separation** Jaccard(top-K forget, top-K install).
4. **Estimand.** The smallest K at which `R_forget`/`R_install` cross the frozen target `R*` (the localization "knee"), and whether it sits below the frozen `K*`; and whether the two edge sets are distinct (Jaccard < `J*`).
5. **Inference.** Per-edge leverage with a bootstrap over the probe set; BH-FDR (q = 0.05) over the edge family for "edge above null"; the top-K curves with bootstrap CIs vs the random-K null band. **Exact-graft validation** on the top-K (§4-V) is the binding check — EAP-IG is the cheap estimator, exact graft is the truth.

---

## 3. Method — EAP-IG on the ΔW edge set (staged)

**Clean/corrupted construction (the ΔW-as-intervention framing).** Unlike standard EAP-IG (which finds a task circuit within one model), W14 attributes the **change**:
- **Forgetting run:** model = AFTER; the "clean" run is AFTER with an edge reverted to its BEFORE coupling; EAP-IG with integrated gradients along the AFTER→BEFORE edge path estimates each edge's leverage on the MMLU metric. (One backward + a few forward passes per IG step, per Hanna et al. 2024.)
- **Install run:** model = BEFORE; edges applied from AFTER; EAP-IG leverage on the RefCOCO metric.

**Probe sets (frozen, held-out split).** MMLU: a frozen subset (size + seed in §7) of the 14,042-item set, answer-letter token. RefCOCO: a frozen RefCOCO+TextVQA grounding probe matching the E4/EQ1 harness. A **disjoint held-out probe** is reserved for the predictive gate (§5-P): the edge map is computed on the development probe and must predict graft outcomes on the held-out probe it never saw.

**Tier-1 (the headline, runnable now, no training):** component-level edges. Cheap; directly upgrades W12.
**Tier-2 (conditional escalation):** if component-level edges do not localize (H_diffuse at Tier-1) **or** are not feature-resolved enough to interpret, train a cross-layer-transcoder replacement model (Lindsey et al. 2025) and attribute feature→feature edges. Heavier (trains transcoders); gated on a Tier-1 trigger logged at freeze.

---

## 4. Controls + nulls

- **N-rand (random-edge null).** Random K-edge sets matched in count (and, in a second variant, matched in ΔW-magnitude rank-band) — the chance level for `R_forget`/`R_install`. EQ1 predicts the magnitude-matched random null installs ~0 for RefCOCO.
- **N-mag (energy-trap null-of-record).** Top-K edges selected by **ΔW-magnitude** instead of EAP-IG leverage. Energy≠function predicts this **fails** to recover behavior where EAP-IG top-K succeeds; if magnitude-top-K matches EAP-IG-top-K, the energy≠function claim is locally weakened and that is logged (it does not change frozen thresholds).
- **V — exact-graft validation (binding).** For the chosen top-K (a few K values bracketing the knee), run the **exact** no-retrain graft (revert/apply those exact edges, full forward) and confirm EAP-IG's first-order estimate within a frozen tolerance. EAP-IG can over/under-estimate (linear approx, zero-gradient saturation — Syed et al. 2023); the exact graft is the truth and the reported `R_forget`/`R_install` are the **exact-graft** values, with EAP-IG used only to *rank* edges.
- **Positive control.** A known induction/IOI-style circuit reproduced with the same harness on the base model, to assert the EAP-IG implementation matches published edge recovery before any ΔW attribution is trusted (preflight gate §7).

---

## 5. Frozen decision rules / SESOI / thresholds (committed numerically at freeze)

- `K*` — the localization budget (e.g. a small fraction of \|E\|; exact value committed at §7 from \|E\|).
- `R*` — the fraction-of-behavior-recovered target for "localized" (committed; ≥ the random-K null + the SESOI margin).
- `J*` — the Jaccard ceiling for "distinct edge sets."
- SESOI margin from the random-edge null band (the chance level sets the smallest believable effect).
- **Primary verdict:** H_edge-local iff (forgetting top-K* exact-graft `R_forget ≥ R*` AND beats N-rand at BH-FDR) AND (install top-K* `R_install ≥ R*` AND beats N-rand) AND (Jaccard < `J*`). H_diffuse iff top-K ≈ random-K (no knee). H_install≠coupling reported descriptively regardless.
- **5-P — the predictive gate (the bar that makes this more than a circuit diagram).** The edge map (ranking) computed on the development probe must predict, on a **held-out** probe it never saw, which exact grafts install/preserve capability — a held-out rank correlation above a frozen threshold. Clears `project_success_criteria` "predictive."

---

## 6. The payoff arm — insulated fine-tuning (secondary, conditional, trains)

**Only if §5 returns H_edge-local with distinct, validated forgetting-edges.** Run a new fine-tune (the same grounding objective) with the top forgetting-edges **frozen / projected out of the update**, and measure **MMLU retention vs full fine-tuning at matched RefCOCO acc@0.5**. The win condition (clears `project_success_criteria` "practical"):

> insulated-FT MMLU retention − full-FT MMLU retention > frozen `δ_retain`, at matched RefCOCO within `±ε`.

This is the **insulated-adapter prescription with a number the program currently borrows externally and has never demonstrated itself.** Reported as discovery; the matched-RefCOCO constraint is the honest control (retention is trivial if you also lose the new task). Full-FT and matched-RefCOCO numbers recomputed, never baked.

---

## 7. Gates / preflight / blind protocol / freeze

1. **Preflight gates (assert before freeze):** (a) AFTER/BEFORE decoder extraction byte-matches the W1/W12 object; (b) the EAP-IG positive control reproduces a published circuit's edge recovery within tolerance; (c) exact-graft↔EAP-IG agreement on a smoke K on the positive control; (d) MMLU + RefCOCO probe harnesses reproduce W11/E4 numbers within tolerance; (e) the edge count \|E\| and `K*`/`R*`/`J*` are computable and committed.
2. **Blind protocol:** thresholds (`K*`, `R*`, `J*`, `δ_retain`, `ε`, the predictive-gate threshold, probe seeds/sizes) frozen before any real ΔW edge score is read. Develop the harness on the positive control + nulls only.
3. **Freeze of record:** tag `w14-edge-attribution-prereg` at the freeze commit, UTC-stamped, with the controls SHA and the committed thresholds, before any real edge attribution or graft is read.

---

## 8. Compute budget (AWS `pg`)

- **Tier-1 (headline):** edge attribution (forward/backward, no training) on PG2-3b decoder over the frozen probes + exact-graft validation on top-K + positive control. Forward-only/backward-only `g6e` jobs; ephemeral self-terminating. Recompute the exact GPU-h at the §7 config; report run-count, not engineering time.
- **Tier-2 (conditional):** cross-layer-transcoder training (heavier) only on a Tier-1 trigger.
- **§6 payoff arm (secondary):** one insulated fine-tune + one matched full-FT + MMLU/RefCOCO eval. Gated on §5 H_edge-local.

---

## 9. Scope, limits, honest caveats

- **n = 1, discovery-grade, no confirmatory weight.** One model, one fine-tune; W14 enriches the energy≠function meta-thesis, it does not establish a law.
- **Install ≠ coupling (pre-stated).** The edge instrument sees couplings among **existing** components; the grounding install is partly carried by **out-of-span new directions** (in-span-only reconstruction recovers 0/300 — recompute). So the install-edge map is expected to **under-localize**; that gap is a result, not a bug, and is the reason install and forgetting may behave differently (§1 H_install≠coupling). Do not over-narrow "capability = coupling": coupling is the **forgetting** facet cleanly, the **install** facet only partly.
- **First-order approximation.** EAP-IG is a gradient/IG estimate; saturation/zero-gradient and linearity can mislead (Syed et al. 2023). All headline `R` values are **exact-graft**, not EAP-IG; EAP-IG only ranks.
- **Component vs feature granularity.** Tier-1 edges are component-level; feature-level interpretation needs Tier-2 (transcoders), gated.
- Citations below are verified at the claim level (cite-verify gate); re-verify at any later edit.

---

## 10. References (claim-level verified 2026-06-02)

- **EAP** — *Attribution Patching Outperforms Automated Circuit Discovery.* Syed, Rushing & Nanda. 2023. arXiv:2310.10348 (BlackboxNLP 2024). All edge scores in ~1 backward + 2 forward passes; linear approximation, can over-estimate, struggles at zero gradient.
- **EAP-IG** — *Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms.* Hanna, Pezzelle & Belinkov. 2024. arXiv:2403.17806 (COLM 2024). Integrated-gradients variant of EAP; circuits more faithful than plain EAP at similar node overlap.
- **Circuit tracing / cross-layer transcoders / attribution graphs** — *On the Biology of a Large Language Model* (+ the Circuit Tracing methods paper). Lindsey et al. 2025. transformer-circuits.pub. CLT "replacement model"; attribution graphs over feature→feature edges. (Tier-2.)
- **Integrated Gradients** — Sundararajan, Taly & Yan. 2017. arXiv:1703.01365. (The IG path underlying EAP-IG.)
- Internal anchors: W12 gain/routing prereg + `gain_routing.py`; GraftLM E4/EQ1 capreadout + trained-exploit preregs; W11-A behavioral-closure (`results/w11_legA_unblind`); blog §8 "Energy is not function" (`2026-06-02`).
