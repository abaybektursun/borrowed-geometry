# PRE-REGISTRATION — W14 / Does the fine-tuning change concentrate into a small set of behaviorally-causal *edges* (feature→feature couplings), distinct for forgetting vs install, and can freezing the forgetting-edges preserve a capability through fine-tuning?

**Intended path:** `studies/lineage/paligemma2/research/2026-06-02_w14_edge_attribution_prereg.md` (sibling of W12/W13). The `paligemma2/research/` tree lives on the W12-lineage branch, not `main`; create a fresh worktree `../ntm-frozen-gemma-w14` before tagging the freeze.

> **Why this experiment exists.** W12 found the text-forgetting is carried by **routing** — the off-diagonal of `M = UᵀΔWV`, the *coupling* between feature directions — not gain, not raw energy. But W12 measured routing in **weight energy**, and a scoped candidate finding (blog §8, `2026-06-02`) — that on this fine-tune magnitude is the wrong axis for ranking functional importance — is here **put under test, not assumed** (via the N-mag null, §5). W14 measures the same coupling object **function-weighted and per-edge** via gradient-based causal edge attribution (EAP-IG), localizes which couplings causally carry the forgetting vs the grounding install, and tests whether freezing the forgetting-edges through a new fine-tune preserves the capability. This is the node→edge correction the "SAE catalogs nodes, the change rewires edges" critique demands, and the function-weighted instrument energy≠function requires.

---

## 0. Status + provenance

- **Status:** PRE-REGISTRATION, frozen before any real edge-attribution score or behavioral graft is read (§9). Post-freeze **exploratory extension** (workstream **W14**, sibling of W12/W13). **NO confirmatory weight** against the lineage anchors (parent spec §2.5).
- **Claim under test, plainly.** *The behavioral effect of ΔW concentrates into a small, causally-validated set of edges, distinct for forgetting vs install, and the forgetting-edges are freezable* — W12's "routing carries the forgetting" read **causally and per-edge** instead of in weight-energy.
- **Parent spec (frozen):** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10` (`80b1167`).
- **Freeze of record:** tag `w14-edge-attribution-prereg` at the §9 freeze commit, UTC-stamped, with the `controls.json` SHA and the numerically-committed thresholds (`K*`, `R*`, `J*`, `δ_retain`, `ε`, predictive-gate `τ_pred`, probe seeds/sizes), before any real edge score is read.
- **Compute:** AWS `pg` ephemeral self-terminating launcher (`aws-pg` skill, `infra/aws_pg/`). **NO Modal** (`no_modal_credits`). Tier-1 (edge attribution + exact-graft validation) is forward/backward-only, no training → `g6e`. The §11 payoff arm trains and is gated/secondary. Budget §13.
- **Design doctrine (inherited):** Platt strong inference · blind analysis · controls beat the right null · ICH E9 estimand discipline · provenance-first · claims backed by number + CI + null before any figure · simplest design that decisively answers wins.

> **Provenance discipline (parent CLAUDE.md — non-negotiable).** No baseline number is baked into this prose. Every numeric anchor is a **recompute pointer**, regenerated from its artifact at analysis time with a read-time SHA:
> - MMLU after/base/floor (forgetting axis; §11 retention target) → recompute from `s3://pg-lineage-769063704696/results/w11_legA_unblind/out/legA_unblind.json` (S3; not in the local tree).
> - routing-carries-forgetting prior (R_cap routing-only vs gain-only recon) → recompute from `s3://…/results/w12_unblind/out/unblind_base-pt.json`. **NOT quoted as a frozen number here.**
> - RefCOCO install rank-cliff, CEILING/FLOOR → recompute from `s3://…/results/e4_capreadout_sweep` and `…/results/eq1_*`; the full-FT-at-matched-RefCOCO retention the payoff arm must beat → recompute from a fresh full-FT run + `docs/BASELINES.md @ <SHA>` (`python scripts/compute_baselines.py > docs/BASELINES.md` first).
> - eff-rank → recompute from the local `studies/lineage/paligemma2/results/w1_real_dw/w1_real_dw_summary.json` (committed) via `infra/pg/weight_diff.py::_participation_ratio` (L48, `(Σσ)²/Σσ²`).

> **The energy-trap rule (W14's defining hazard).** Edge importance is **behavioral/causal** (EAP-IG leverage on the task metric, validated by exact graft), **never** edge weight-magnitude — that is the exact instrument energy≠function says is blind. Magnitude-selected edges enter only as a **null-of-record** (§5, N-mag) the principle predicts should fail.

---

## 1. Mission tie-in, question, competing hypotheses + falsification table

**Mission tie-in.** Mission = understanding *what fine-tuning preserves/changes + the mechanism* (`project_mission_reframe`); success bar = **predictive + practical** (`project_success_criteria`). W14 asks whether the coupling that carries the forgetting **localizes causally** into a small freezable edge set — turning W12's weight-energy description into a function-weighted map with a payoff (freeze the forgetting-edges → preserve the capability).

**The question (one sentence).** *Does the behavioral effect of ΔW concentrate into a small set of feature→feature edges — distinct for forgetting vs install — such that (a) the top forgetting-edges causally carry the MMLU loss above a random-edge null, (b) the top install-edges causally carry the RefCOCO install above null, (c) the two sets are distinct, and (d) freezing the forgetting-edges through a new fine-tune preserves MMLU at matched RefCOCO better than full fine-tuning?*

**Minimum Decisive Experiment (principle 11).** *Tier-1: EAP-IG forgetting-edge localization on the existing PG2 decoder + exact-graft validation of the top-K, on a sealed confirmation probe.* One model, forward/backward only, no training. It alone decides H_edge-local vs H_diffuse for forgetting. Everything else (install map, predictive gate, payoff arm, Tier-2 transcoders) is corroboration or escalation.

| Hypothesis | Meaning | Primary-readout prediction | Killed by |
|---|---|---|---|
| **H_edge-local** (ours) | the effect concentrates; forgetting-edges and install-edges are **distinct**; both beat the random-edge null | exact-graft top-K* (K* frozen) recovers ≥ `R*` of MMLU (and of RefCOCO) vs ≤ random-edge null; Jaccard(forget, install) < `J*` — all on the confirmation half | top-K* ≤ random-edge null (no localization), **OR** Jaccard ≥ `J*` (sets coincide) → **framing FALSIFIED** |
| **H_diffuse** (falsifier) | effect spread across ~all edges (edge-irreducible, mirroring the full-rank weight result) | top-K leverage ≈ random-K for all K ≪ \|E\|; no knee | top-K ≫ random-K with a clear knee → localized, H_diffuse falsified |
| **H_energy-trap** (artifact to refuse) | magnitude-selected edges "work" | N-mag top-K recovers behavior while EAP-IG-top-K and N-mag diverge | guarded by §5: binding selector is EAP-IG leverage validated by exact graft; N-mag is the null-of-record energy≠function predicts should FAIL |
| **H_install≠coupling** (pre-stated limitation, not a competitor) | install is carried by out-of-span **new directions**, not couplings among existing components → the install-edge map under-localizes by construction | install top-K recovers **less** than forgetting top-K; exact full-ΔW graft ≫ best install-edge graft | **not a failure** — a pre-stated limit (§12): the edge instrument sees couplings among existing components; new directions are out of its span. Reported, not hidden. |

**H_edge-local and H_diffuse make opposite predictions on the top-K-vs-random-K curve** (Platt) — decisive *only* because edge importance is causal+behavioral (EAP-IG validated by exact graft), not weight-magnitude.

**Prior (direction, not threshold).** W12 (routing carries forgetting; recompute) → forgetting-edges concentrate in routing couplings. EQ1 (random subspace installs 0; recompute) → install-edges are **specific**, so the random-edge null installs ~0 (a well-defined null, unlike W13's degenerate full-rank-random case).

---

## 2. Estimand (ICH E9) + the exact instrument

1. **Population.** Edges of the LM-decoder computational graph: residual-stream read/write edges among 26 layers × {attn heads, MLP} components (exact \|E\| recompute from the model config at preflight; embeddings + final norm excluded, logged). Tier-2 (conditional): feature→feature edges of a cross-layer-transcoder replacement model.
2. **Treatment/contrast.** `ΔW = W_after − W_before` (AFTER `paligemma2-3b-pt-224` decoder; BEFORE `google/gemma-2-2b` decoder; the W1/W12 extraction). Contrast = EAP-IG edge-leverage of ΔW-on-edge vs the random-edge null, separately for MMLU (forgetting) and RefCOCO (install).
3. **Variable (primary).** `R_forget(K)` = MMLU loss recovered by reverting the top-K forgetting-edges (exact graft) vs random-K; `R_install(K)` likewise for RefCOCO; and Jaccard(top-K* forget, top-K* install).
4. **Intercurrent events.** RefCOCO capability is an all-or-nothing `<loc>`-format flip — `R_install` is read as the **atom-count at which `<loc>`-emission first crosses 50%** on a fine grid bracketing the cliff (the trained-exploit prereg convention), not a continuous curve. Edges with zero gradient (EAP-IG saturation) are flagged and resolved by exact graft, never dropped silently.
5. **Summary measure.** The knee-K where `R ≥ R*`, whether it sits below `K*`, and Jaccard < `J*`; each with a bootstrap CI over confirmation-probe items, BH-FDR (q=0.05) over the edge family for "edge above null."

**Exact instrument identity (principle 13).** Measurement function `eap_ig_edge_leverage(model_after, model_before, edge, metric, n_ig_steps)` — **NEW** (no EAP code in the tree; §9 reuse ledger). Forward condition: **ΔW-as-intervention** — integrated-gradient path between the AFTER and BEFORE coupling on `edge`, metric evaluated on the frozen probe. Return: a scalar per-edge leverage. **Alignment key:** edge id `= (layer, src_component, dst_component)`; per-probe-item content-hash so bootstrap is paired. The **binding** number is the exact-graft `R` (revert/apply those exact edges, full forward), not the EAP-IG estimate — EAP-IG only *ranks*.

---

## 3. Design — the instruments, staged

**Clean/corrupted construction.** W14 attributes the **change**, not a within-model task circuit:
- **Forgetting run:** model = AFTER; IG path AFTER→BEFORE on each edge; leverage on the MMLU answer-token logit margin.
- **Install run:** model = BEFORE; IG path BEFORE→AFTER; leverage on the RefCOCO `<loc>`/acc@0.5 metric.

**Tier-1 (the MDE, runnable now, no training):** component-level edges. Cheap; directly upgrades W12.
**Tier-2 (conditional escalation, gated at freeze):** if Tier-1 does not localize (H_diffuse) **or** component edges are not feature-resolved enough to interpret, train a cross-layer-transcoder replacement model (Lindsey et al. 2025) and attribute feature→feature edges. Heavier; trigger logged at freeze.

**Discovery/confirmation split (principle 5).** The probe is split into a **discovery half** (rank edges, locate the knee, choose K* — the analyst tunes here freely) and a **sealed confirmation half** (measure `R_forget`/`R_install` once at the frozen K*, under BH-FDR). The confirmation estimate is the headline (discovery values are upward-biased generators). The pipeline-tuner never sees the confirmation half. The predictive gate (§6-P) is evaluated on the confirmation half.

---

## 4. Data — manifest, split, contamination

- **MMLU probe** (forgetting): a frozen, content-hashed subset of the 14,042-item set (size + seed in §9); answer-letter token. Discovery/confirmation split by item hash.
- **RefCOCO+TextVQA probe** (install): the E4/EQ1 grounding harness items, content-hashed; same split.
- **Forward-condition parity:** identical multimodal forward path for AFTER and BEFORE (decoder-only swap), asserted in preflight.
- **Contamination:** MMLU/RefCOCO overlap with PG2 fine-tuning data disclosed; the forgetting/install claims are about *recovery under graft*, not absolute scores, so contamination biases magnitude not direction — disclosed in §8 threats.
- **Manifest:** every probe file → path + content-hash + size, written to `data_manifest.json` at freeze.

---

## 5. Controls (each gates a specific claim)

- **Positive control (gates the instrument).** Reproduce a published EAP-IG circuit (IOI / induction) on the base model with this harness; edge recovery must match the published result within tolerance before any ΔW attribution is trusted (preflight §9).
- **N-rand (null baseline).** Random K-edge sets matched in count → chance level for `R`. EQ1 predicts magnitude-matched random installs ~0 for RefCOCO.
- **N-shuffle (shuffle test).** Permute the per-edge leverage→edge assignment (and a variant permuting ΔW across edge positions); structure must **collapse** — top-K-by-shuffled-leverage ≈ random-K. Gates "the ranking is real, not an artifact of the metric's scale."
- **N-mag (energy-trap null-of-record).** Top-K by ΔW-magnitude. Energy≠function predicts this **fails** where EAP-IG-top-K succeeds; if it matches, the energy≠function claim is locally weakened and logged (does not move frozen thresholds).
- **V — exact-graft validation (binding).** For K values bracketing the knee, run the exact graft and confirm EAP-IG's estimate within a frozen tolerance; reported `R` are **exact-graft**.

---

## 6. Metrics + frozen decision rules (committed numerically at §9 freeze)

- `K*` — localization budget (small fraction of \|E\|; value from \|E\| at freeze).
- `R*` — fraction-recovered target for "localized" (≥ random-edge null + SESOI margin from the N-rand band).
- `J*` — Jaccard ceiling for "distinct edge sets."
- **Primary verdict (on the confirmation half):** H_edge-local iff (forgetting exact-graft `R_forget(K*) ≥ R*` AND > N-rand at BH-FDR AND > N-shuffle) AND (install `R_install(K*) ≥ R*` AND > N-rand) AND (Jaccard < `J*`). H_diffuse iff top-K ≈ random-K (no knee). H_install≠coupling reported descriptively regardless.
- **6-P — predictive gate (makes it more than a circuit diagram; `project_success_criteria` "predictive").** Edge ranking from the discovery half must predict, on the confirmation half, which exact grafts install/preserve capability — held-out rank correlation ≥ `τ_pred`.

---

## 7. Statistical analysis plan

- Bootstrap CI (≥ 2000 resamples, paired by probe-item hash) on every `R_forget`/`R_install`/Jaccard.
- BH-FDR q = 0.05 over the edge family for "edge leverage > N-rand."
- Effect size reported as `R` vs the N-rand band (not vs zero).
- Stability: re-run the ranking at ≥ 2 seeds and ≥ 2 IG-step counts; the verdict must not flip (logged).
- `value ± stat ± syst` where `syst` includes the EAP-IG↔exact-graft gap.

---

## 8. Threats-to-validity budget

| Threat | Effect on result | Mitigation |
|---|---|---|
| EAP-IG linear/IG approximation; zero-gradient saturation | over/under-estimates edge leverage | exact-graft is the binding `R`; EAP-IG only ranks; saturated edges flagged + exact-grafted (§2.4) |
| Install carried by out-of-span new directions | install-edge map under-localizes | **pre-stated** (H_install≠coupling); report exact-full-ΔW-vs-best-edge-graft gap as the size of the out-of-span residual |
| Probe contamination (PG2 saw MMLU/RefCOCO) | biases absolute scores | claims are *recovery under graft* (direction), not absolute; overlap disclosed |
| Magnitude/energy confound | a magnitude-ranked set spuriously "works" | N-mag null-of-record; binding selector is causal |
| Multiplicity over \|E\| edges | false "edge above null" | BH-FDR; discovery/confirmation split; test-once |
| Component-level too coarse to be a "feature" edge | un-interpretable localization | Tier-2 transcoder escalation, gated |
| EAP-IG harness is NEW, unverified | wrong wiring → garbage | positive-control gate + weight-free dry-run (§9) |
| Full-FT retention baseline drift (pre/post-PR#20) | wrong payoff comparison | recompute from a fresh full-FT run + `docs/BASELINES.md @ SHA`; match the same `W_before` |

---

## 9. Blind protocol + runbook + reuse ledger + dry-run

**Reuse ledger (principle 13 — verified against the tree 2026-06-02).**
- **REUSED, verified present:** `infra/pg/weight_diff.py::_participation_ratio` (L48, eff-rank), `::compute_weight_diff` (L67); `infra/pg/gain_routing.py::matched_random_delta` (L156), `::null_band` (L196) — used only for the N-mag magnitude-null variant.
- **REUSED-from-S3-bundle, NOT in the local tree (must re-pull + verify before freeze):** the E4 no-retrain graft harness (the W13 prereg's `e4_compress_curve.py`/`e4_capability.py` paths do **not** exist on this tree — they ran from an S3 code bundle, like W11); the W11 MMLU eval harness; the W12 unblind. Each must be recovered and its signature verified, or reimplemented as NEW, before freeze.
- **NEW (must be written + dry-run-tested):** `eap_ig_edge_leverage` (the instrument); the ΔW-as-intervention clean/corrupted construction; the exact-edge-graft validator; the decoder edge-graph builder; (Tier-2) the cross-layer transcoder.

**Weight-free dry-run gate (before freeze).** Unit-test the PURE logic on tiny tensors, no model/GPU: the edge-leverage transform, the top-K selection, the N-rand / N-shuffle / N-mag null arithmetic, the Jaccard, the knee-finder. Must pass before freeze (distinct from the runtime preflight below).

**Runbook (strict order; gates fail loud, no try/except swallowing):**
1. **Fail-fast preflight:** (a) AFTER/BEFORE decoder extraction byte-matches the W1/W12 object; (b) EAP-IG positive control reproduces a published circuit within tolerance; (c) exact-graft↔EAP-IG agreement on a smoke K on the positive control; (d) MMLU + RefCOCO probe harnesses reproduce W11/E4 numbers within tolerance; (e) \|E\|, `K*`, `R*`, `J*`, `τ_pred` computable and committed.
2. **Weight-free dry-run** (above) green.
3. **Freeze:** commit thresholds + `controls.json` SHA + this ledger; tag `w14-edge-attribution-prereg` (UTC). Develop only on positive-control + nulls + discovery half until here.
4. **Discovery half:** rank edges, locate knee, pick K*.
5. **Unblind once:** measure on the sealed confirmation half; fill the §11 prediction grid; BH-FDR.
6. Payoff arm (§11) only if H_edge-local.

---

## 10. Artifacts, logs, figure suite

- **Artifacts:** `data_manifest.json` (path/hash/shape), per-edge result `parquet` (edge id, leverage, exact-graft `R`, null draws), `metrics.json` (every number a figure cites), `controls.json`, `run.log` + append-only `events.jsonl`, realised GPU logged per stage, and an **artifact registry** mapping every figure/number → generating script + input hashes + DISCOVERY/CONFIRMATORY tag.
- **Figure suite (each illustrates a claim independently backed by number + CI + null; colourblind-safe; PNG review + PDF paper; `bbox_inches="tight"`; provenance footer = run id · SHA · input hash · tag):**
  1. **Headline:** `R_forget(K)` and `R_install(K)` vs the N-rand band, with the knee marked — answers H_edge-local vs H_diffuse.
  2. Forgetting-vs-install edge-set overlap (Jaccard vs N-rand) — the distinctness claim.
  3. EAP-IG↔exact-graft agreement (faithfulness of the estimator).
  4. (payoff) MMLU retention: insulated-FT vs full-FT at matched RefCOCO, with `δ_retain`.
- Every figure critic-reviewed before it enters any synthesis.

---

## 11. Payoff arm + pre-registered prediction grid

**Payoff arm — insulated fine-tuning (secondary, conditional, trains).** Only if §6 returns H_edge-local with distinct, validated forgetting-edges. Re-run the grounding fine-tune with the top forgetting-edges **frozen / projected out of the update**; measure **MMLU retention vs full-FT at matched RefCOCO acc@0.5 (±ε)**. Win (`project_success_criteria` "practical"): insulated-FT retention − full-FT retention > `δ_retain`. This is the insulated-adapter prescription **with a number the program has never demonstrated itself.**

**Two controls the payoff arm must clear (red-team amendment, 2026-06-02).**
- **Restore ≠ unmasking.** Retained MMLU is scored under the **W14-R bounded format/conjugate transform set** (`2026-06-02_w14_recovery_gate_prereg.md`), so "retention" is real capability, not an un-suppressed output mode. **The payoff arm is gated on W14-R returning H_deletion** — if the lost capability is recoverable by a prompt alone, insulating a *weight* edit is moot. Run W14-R first.
- **Second-ΔW generality (n=1 → "our fine-tunes").** The forgetting-edge map **and** the retention win must reproduce on a second ΔW (the 10B-seed via A1-10b, or a different grounding fine-tune) before the claim reads "our task fine-tunes" rather than "this one." Pre-stated escalation gate, not optional.

**Prediction grid (filled at unblind; empty now):**

| Cell (confirmation half) | H_edge-local | H_diffuse | Result |
|---|---|---|---|
| `R_forget(K*)` vs N-rand | ≥ `R*`, ≫ null | ≈ null | _____ |
| `R_install(K*)` vs N-rand | ≥ `R*`, ≫ null | ≈ null | _____ |
| Jaccard(forget, install) | < `J*` | n/a | _____ |
| N-shuffle collapse | yes | yes | _____ |
| N-mag (energy trap) | fails (≪ EAP-IG) | — | _____ |
| Predictive gate (held-out ρ) | ≥ `τ_pred` | < `τ_pred` | _____ |
| install exact-full-ΔW − best-edge graft (out-of-span residual) | > 0 (under-localizes) | — | _____ |
| Payoff: insulated − full-FT retention | > `δ_retain` | — | _____ |

---

## 12. Scope, limits, honest caveats

- **n = 1, discovery-grade, no confirmatory weight.** One model, one fine-tune; W14 enriches energy≠function, does not establish a law.
- **Install ≠ coupling (pre-stated).** The edge instrument sees couplings among **existing** components; the grounding install is partly carried by **out-of-span new directions** (in-span-only reconstruction recovers 0/300 — recompute). The install-edge map is expected to **under-localize**; that gap is a measured result (grid row), not a bug. Do not over-narrow "capability = coupling": coupling is the **forgetting** facet cleanly, install only partly.
- **First-order approximation.** All headline `R` are exact-graft, not EAP-IG.
- **Granularity.** Tier-1 edges are component-level; feature-level needs Tier-2 (gated).
- Citations verified at the claim level (cite-verify gate); re-verify at any later edit.

---

## 13. Compute budget + references

**Budget (AWS `pg`, report run-count not engineering time).** Tier-1: edge attribution (forward/backward, no training) + exact-graft validation on top-K + positive control — ephemeral `g6e`. Tier-2 (conditional): transcoder training. Payoff arm: one insulated FT + one matched full-FT + eval. Recompute exact GPU-h at the §9 config.

**References (claim-level verified 2026-06-02):**
- **EAP** — *Attribution Patching Outperforms Automated Circuit Discovery.* Syed, Rushing & Nanda. 2023. arXiv:2310.10348 (BlackboxNLP 2024). All edge scores in ~1 backward + 2 forward passes; linear approx, can over-estimate, struggles at zero gradient.
- **EAP-IG** — *Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms.* Hanna, Pezzelle & Belinkov. 2024. arXiv:2403.17806 (COLM 2024). IG variant; more faithful than plain EAP at similar node overlap.
- **Circuit tracing / cross-layer transcoders / attribution graphs** — *On the Biology of a Large Language Model* + the Circuit Tracing methods paper. Lindsey et al. 2025. transformer-circuits.pub. CLT "replacement model"; feature→feature attribution graphs. (Tier-2.)
- **Integrated Gradients** — Sundararajan, Taly & Yan. 2017. arXiv:1703.01365.
- Internal anchors (verified in tree where local): `infra/pg/weight_diff.py` (L48, L67), `infra/pg/gain_routing.py` (L156, L196); S3-bundle anchors (W11-A `results/w11_legA_unblind`, W12 `results/w12_unblind`, E4/EQ1 `results/e4_capreadout_*`/`eq1_*`) — re-pull + verify before freeze; blog §8 "Energy is not function" (`2026-06-02`).
