# W15 — The Carrier Gate (pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **One paragraph, for the executing agent.** You will run **one cheap (~4 GPU-h),
> training-free decision experiment on cached weights** that forks the program's entire
> gate-3 (practical-win) effort. It has two arms over **one shared instrument** (a
> function-weighted importance ranking of the fine-tuning weight-change ΔW): an **INSTALL
> arm** (can the RefCOCO `<loc>` capability be installed at low rank by *re-ordering* ΔW's
> directions, or is it rank-tail-irreducible?) and a **RETENTION arm** (is the
> forgetting-carrier subspace *separable* from the install-carrier subspace?). The two
> outcomes form a 2×2 that tells the lab **which, if any, cheap gate-3 method is worth
> funding** — *before* spending 30–70 GPU-h training one blind. Every threshold here is
> frozen on control/recomputed-comparator data before the real contrast. You do **not**
> fine-tune a model to answer the core question. Most-likely outcome on our own evidence is
> a sharp *negative* that is itself a result. Your job is made step-by-step explicit in §9.

---

## 0. Status & provenance

- **Type:** pre-registration (confirmatory decision gate + exploratory mechanism readout, labeled per-claim).
- **Study:** PaliGemma-2 (SigLIP + Gemma-2-2b, **26 layers**). **Generation: Gemma-2.** Never numerically diff against the PaliGemma-1→π0 (Gemma-1, 18L) lineage; compare *verdicts* only.
- **Parents:** `2026-05-31_w12_gain_routing_result.md` (gain/routing/out-of-span ΔW decomposition), `2026-06-03_w14_result.md` (deletion / distributed / subspace-privileged / no-cheap-restore), `2026-05-29_graftlm_*` + E-Q1 (the no-retrain/trained graft cliff), `2026-05-31_conceptual_lessons.md` (energy≠function), `2026-06-01_w13_apd_spd_prereg.md` (necessity).
- **Freeze rule:** this file is frozen by committing it (Step 9.3); the freeze tag = `git log -1 --format=%h` at that commit + UTC timestamp. No decision rule, threshold, or comparator in §6 may change after the freeze; post-freeze additions are dated, labeled **EXPLORATORY**, and carry no confirmatory weight. **FROZEN: `ae158c4` (2026-06-04 16:33:48 -0500), after §9.0 provenance + §9.1 dry-run + §9.2 preflight all passed.** §6 is immutable from here.
- **Provenance rule (hard gate, Step 9.0):** every comparator number used in a kill-threshold (the energy-order install at r=512, W14 R_eff, the W11-A MMLU floor/ceiling, the install ceiling at full rank) is **RECOMPUTED from its canonical artifact at freeze** and written to a local `BASELINES_W15.md` with the source run-id + S3 path + commit SHA. Numbers appearing in this document tagged `[ASSERTED → VERIFY]` are agent-asserted from prior reports and are **not** to be trusted until recomputed. Never quote a comparator from prose. (Project rule: `CLAUDE.md` baseline discipline.)

---

## 1. Mission tie-in, question, competing hypotheses

**Mission.** For a pretrained model X and a fine-tune Y: what is preserved / rewritten / genuinely new, and the mechanism — toward principled *reuse*. **Success bar (IFF, all three):** the finding must be **predictive** (out-of-sample, not retrodiction) **AND novel/surprising AND practically consequential** (a measured win vs a real baseline: faster / less data / less compute / higher score). Gate-2 is strong; **gate-3 is failing** (zero measured wins; the one attempt, E-Q1, was a seed-unstable, CI-less, gate-waived murky negative). Every candidate gate-3 method depends on the **carrier structure of ΔW**: (a) is the new capability cheaply *installable* by selecting the right ΔW directions, and (b) is the old capability *retainable* by protecting a separable subspace. **W15 measures both, cheaply, before any method is funded.**

**The question.** Decompose the decoder weight-change `ΔW = W_after − W_before` (PaliGemma-2 base→pt language model). Two readouts:

- **INSTALL (orderability):** At the cliff rank r* (`[ASSERTED → VERIFY]` r*=512, where an energy-ordered rank-r graft installs `R_cap = 0` while full-rank installs ~ceiling), does a **function-ordered** selection of r* ΔW directions install the RefCOCO `<loc>` capability where the **energy-ordered** selection installs zero — and what is the **oracle ceiling** (the best any r* re-ordering can achieve)?
- **RETENTION (separability):** Are the **forgetting-carrier** directions (those whose movement deletes free-standing MMLU) **disjoint** from the **install-carrier** directions (those that install RefCOCO), beyond a matched-random null?

**Competing hypotheses & falsification table.** Each row names the observation that kills it. Rows make *opposite* predictions on the primary readouts.

| # | Hypothesis | Primary prediction | Killed by |
|---|---|---|---|
| **I-order** | Install is *orderable*: function-ranking picks install-carriers energy misses | leverage-order R_cap@r* > energy-order R_cap@r* + δ, and oracle@r* clears the null | oracle@r* ≤ null (no ordering installs) OR leverage ≈ energy |
| **I-tail** | Install is *rank-tail-irreducible*: no r* ordering installs | **oracle@r* < null + δ** (even the best-possible r* selection is dead) | oracle@r* clears null by ≥ δ |
| **I-energy** | Energy already suffices (the cliff is an artifact) | energy-order R_cap@r* > 0 (recomputed) | energy-order@r* = 0 on recompute (expected) |
| **I-known** | Any gradient ordering helps (no decision-token specificity) | leverage ≈ whole-loss-gradient (LoRA-GA) ordering | leverage-order beats whole-loss-order outside CI |
| **R-separable** | Forget ⟂ install at the function-weighted edge level | overlap O < null_p5 **and** O < magnitude-overlap | O ≥ null_p5 |
| **R-coincident** | Forget = install (the structural risk) | O within [null_p5, null_p95] | O < null_p5 |
| **R-anti** | Forget and install *co-localize* (worse) | O > null_p95 | O ≤ null_p50 |
| **R-artifact** | The saliency map is just magnitude | I_forget ≈ I_install ≈ I_magnitude (O driven by \|M\|) | O(forget,install) < O(forget,\|M\|) — function beyond magnitude |

**Strong-inference crux.** The INSTALL arm excludes **I-tail XOR I-order**; the RETENTION arm excludes **R-separable XOR R-coincident**. The 2×2 of (install-orderable?, forget≠install?) is decisive for which gate-3 method survives (§7).

---

## 2. Estimands (ICH-E9 five attributes)

**ESTIMAND-INSTALL (oracle ceiling + ordering).**
- *Population:* the per-direction set of **ΔW's** right/left singular directions of each of the 26×7 = 182 PaliGemma-2 decoder ΔW matrices (the INSTALL arm orders ΔW's own SVD directions; energy = ΔW's σ — cf. RETENTION below, which projects into `W_before`'s SVD basis); decisive evaluation unit = RefCOCO testA examples (`_per_item_scores`, acc@0.5), image-hash-disjoint from any selection input.
- *Contrast:* `R_cap` (RefCOCO acc, worst-case-0 on non-emission) of a no-retrain rank-r* graft under three selections — **oracle** (top-r* directions by realized marginal contribution to the GT `<loc>` log-prob under the *full* graft), **leverage** (top-r* by first-order base-gradient of GT `<loc>` log-prob), **energy** (top-r* singular values) — each vs a **matched-norm random-rotation** null at r*.
- *Variable:* per-item RefCOCO acc@0.5 (0/1) and per-item `<loc>`-emission (0/1).
- *Intercurrent events:* non-emission scored 0 (policy floor, identical across arms → cancels); a graft that diverges numerically → fail-loud (assert finite). Seed = the random-rotation draw and the selection minibatch; report banded, never point.
- *Summary measure:* mean `R_cap` per arm with paired-bootstrap 95% CI (B=2000), and the contrasts (oracle−null), (leverage−energy), (leverage−wholeloss); BH-FDR over the arm×seed family.

**ESTIMAND-RETENTION (carrier overlap).**
- *Population:* the coupling edges (i,j) of `M = UᵀΔWV` (W_before SVD basis, fp64) of the 182 decoder matrices, pooled within-matrix (cluster) then across with per-matrix energy normalization.
- *Contrast:* `O = |top-k(I_forget) ∩ top-k(I_install)| / k − O_perm`, where `I_task(edge) = |M_edge · (Uᵀ G_task V)_edge|` (movement saliency), `G_forget` = mean base-gradient of blank-image-MMLU CE, `G_install` = mean base-gradient of RefCOCO loss; `O_perm` = function-permuted null.
- *Variable:* binary top-k membership of each edge in each map, paired by (matrix-key, i, j).
- *Intercurrent events:* near-degenerate singular values (degen_rtol=1e-3) → matrix excluded from pooled O with a logged count; square matrices have f_perp≡0 by construction (report separately); zero-gradient items dropped with a count.
- *Summary measure:* `O` and `O − O_perm` with cluster-bootstrap 95% CI; the out-of-span install fraction `f_perp` (install gradient energy outside `W_before`'s top-eff-rank span) reported alongside; BH-FDR over {pt, mix} × {3 saliency seeds}.

---

## 3. Design & the Minimum Decisive Experiment

**One shared instrument.** A function-weighted importance of ΔW directions from backward passes at `W_before` and (for the oracle) at the full graft. The INSTALL `leverage` map and the RETENTION `I_install` map are computed from the **same** RefCOCO backward pass — build it once.

**MDE = Stage-0 alone** (no fine-tuning). Two arms:

- **INSTALL arm (≈2 GPU-h).** (i) **Oracle ceiling:** measure each ΔW-SVD direction's realized marginal contribution to the GT `<loc>` log-prob under the full ΔW graft; keep top-r*; graft via `e4_capability._build_edit_family` / `_set_decoder`; score RefCOCO via `_generate` + `_score_task`. (ii) **Ordering:** repeat keeping top-r* by leverage, by energy, and by whole-loss-gradient (LoRA-GA honesty arm); plus a matched-norm random-rotation null (≥8 draws). 
- **RETENTION arm (≈2 GPU-h, shares the install backward).** Build `I_forget`, `I_install`, magnitude map `|M|`; compute `O`, the function-permuted null band, the magnitude-overlap control, and `f_perp`; 3 saliency seeds; on {pt} and (generality) {mix}.

**Why MDE = Stage-0.** Both forks are answered from cached weights with the existing graft + SVD + MMLU infra. The expensive method experiments (Stage-1, §7) are **corroboration of a green-lit branch only**, never run blind.

---

## 4. Data & artifacts manifest

| artifact | source (reuse) | content gate |
|---|---|---|
| `ΔW` base→pt (182 matrices) | `diff_harvest.build_pair("base-pt")` | byte-identical to W12/W14 dW; assert SHA of `W_before`, `W_after` |
| `ΔW` base→mix (generality arm) | `diff_harvest.build_pair("base-mix")` | W14 second-ΔW gate |
| RefCOCO install corpus + testA | `e4_capability.INSTALL_CORPORA["refcoco"]`, `_split_audit` | image-hash-disjoint selection vs eval |
| blank-image MMLU | `text_eval.mmlu_accuracy` via `mmlu_blankimg` forward | gemma-2-2b tokenizer (BOS), text-only, single-token answers (see `reference_w11_mmlu_scorer_reuse`) |
| SVD of `W_before` | `gain_routing._svd_fp64` (fp64 mandate) | reconstruction residual < 1e-10 |
| graft harness | `e4_capability._build_edit_family / _set_decoder / _generate / _score_task` | the frozen E4/E-Q1 rig |
| energy-order comparator @r* | recompute `graft_ladder.json` / `results/eq1_r512_*` | **§9.0 provenance gate** |

All numbers point to run-id + S3 path + commit SHA in the artifact registry (§10).

---

## 5. Controls (the trinity, each gating a specific claim)

Frozen on control data **before** the real contrast.

- **Positive control (estimator works).** Planted maps: two synthetic edge-saliency maps with known *disjoint* top-k (→ O≈0) and known *identical* top-k (→ O≈1), tol 1e-6 (mirror `gain_routing.plant_*`). INSTALL: a planted direction known to carry `<loc>` must be recovered by the oracle (→ R_cap near full). **Fail → halt, estimator broken.**
- **Null / matched-random.** RETENTION: function-permuted null (shuffle item→gradient assignment, B≥1000) **and** the analytic `k/N_edges` expected overlap. INSTALL: matched-norm random-rotation of the kept subspace at r* (≥8 draws), the W14-Arm-1 null. A claim of separation/installation must clear the *null*, not zero.
- **Shuffle / instrument-validity.** RETENTION: the **magnitude map** `|M|` — require `O(forget,install) < O(forget,|M|)` and `< O(install,|M|)` (function beyond magnitude) else **instrument-null**, redesign the map, do not fork. INSTALL: the **base-vs-after leverage rank-correlation** sanity check (leverage is computed at base where the FLOOR emits no `<loc>` → first-order saliency may be near-degenerate; if base-leverage and after-leverage rankings are uncorrelated, the base map is degenerate → use the oracle ceiling as the verdict and flag leverage as non-resolving).
- **Honesty arm (novelty falsifier).** INSTALL: the **whole-loss-gradient ordering = LoRA-GA**. If leverage (decision-token-specific) ties whole-loss within CI, the novelty collapses to known prior art and is reported as such (not hidden).
- **Seed control.** Every map re-estimated on 3 disjoint minibatch draws; verdict must hold ≥3/3.

---

## 6. Metrics & frozen decision rules

All rules below are immutable after Step 9.3. **Non-waivable BH-FDR (q=0.05)** across each declared family (the explicit E-Q1 anti-pattern). **≥3 seeds; a verdict that flips across seeds is reported `SEED-UNSTABLE = non-result`, never rounded.** Paired-bootstrap 95% CI on every reported number. `k` (RETENTION top-edge fraction) pre-committed = the top-energy-fraction capturing 50% of `|M|` Frobenius energy per matrix (headline; 25%/75% as robustness). `δ` margins set on recomputed anchors at Step 9.0, **not** on the real contrast.

**INSTALL decision (set δ_install on the recomputed energy@r* + random-rotation null):**
- **I-ORDERABLE** iff `leverage-order R_cap@r* − energy-order R_cap@r* > δ_install` (CI excludes 0) **AND** `leverage > random-rotation null` **AND** `leverage > whole-loss-order` (decision-token specificity), all ≥3/3 seeds, BH-FDR-pass.
- **I-RANK-TAIL (KILL)** iff `oracle@r* ≤ random-rotation null + δ_install` (even the best-possible r* selection cannot install). → the cliff is rank-tail, not order-dependent: a citable negative that *sharpens* the graft-cliff finding. Do **not** run the INSTALL Stage-1.
- **I-MURKY** iff oracle clears null but leverage does not beat energy/whole-loss stably → leverage is not the lever; report, no install-method greenlight.

**RETENTION decision (set on permuted-null + magnitude controls):**
- **R-SEPARABLE** iff `O < null_perm p5` **AND** `O < O(forget,|M|) p5` **AND** `O < O(install,|M|) p5`, ≥3/3 seeds, BH-FDR-pass.
- **R-COINCIDENT** iff `O ∈ [null_perm p5, null_perm p95]`.
- **R-ANTI** iff `O > null_perm p95`.
- **R-INSTRUMENT-NULL (no fork)** iff `O(forget,install)` not below `O(.,|M|)` → maps are magnitude; redesign.
- **Report `f_perp` regardless.** If install gradient mass is dominantly out-of-span (`f_perp` large), the in-span edge map cannot see the install carrier → that is itself a finding (install lives out-of-span → cannot be frozen in-span → effectively R-ANTI via a different route); state it, do not hide it.

**The 2×2 fork → §7.**

---

## 7. What each outcome decides (the gate-3 viability map)

| INSTALL | RETENTION | Reading | Greenlit Stage-1 (corroboration only) |
|---|---|---|---|
| ORDERABLE | SEPARABLE | best case: cheap-install **and** insulation both alive | **A-install** (function-graft ladder vs energy/LoRA-GA) **and/or A-retain** (edge-disjoint freeze vs magnitude-EWC) |
| ORDERABLE | COINCIDENT/ANTI | cheap-install alive; insulation dead | **A-install** only |
| RANK-TAIL | SEPARABLE | install irreducible; forget≠install → insulation may still retain | **A-retain** only |
| RANK-TAIL | COINCIDENT/ANTI | **both backbone methods dead** | **none** → write the principled negative ("the capability is irreducibly high-rank *and* entangled with forgetting"); redirect gate-3 to parallel-path install (frozen-LM side-path) **or** to a predictive reuse-triage (requires building a dynamic-range forgetting battery first — a separate study). |

**Stage-1 (only if greenlit), hardened:** matched rank/norm/compute, ≥3 seeds, non-waivable BH-FDR, paired-bootstrap CIs, the relevant baseline (energy-graft / LoRA-GA for install; magnitude-EWC + random-count-freeze for retention), matched-grounding Pareto frontier for retention. Budget in §11.

---

## 8. Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| 1 | Saliency = magnitude in disguise | spurious O / spurious ordering | magnitude-map control + magnitude-shuffle; instrument-null gate (§5,§6) — NON-WAIVABLE |
| 2 | Leverage degenerate at base (FLOOR emits no `<loc>`) | first-order map meaningless | base-vs-after rank-corr check; oracle (after-based) is the verdict ceiling, leverage flagged if non-resolving |
| 3 | In-span edge map misses out-of-span install carrier (W12: in-span recon 0/300) | O mis-reads separability | report `f_perp`; large f_perp → in-span gate is the wrong instrument → finding, not a silent pass |
| 4 | First-order saliency ignores interaction/Hessian carrier | O under/over-states overlap | DISCLOSED limitation; second-order (integrated-Hessian) named as a future arm, not run; report `value ± syst` |
| 5 | Oracle uses privileged info | ceiling not achievable | the oracle is *intended* as the upper bound; only the KILL direction (oracle low) is load-bearing, and an upper bound that is low is conclusive |
| 6 | Selection/eval leakage | inflated install | `_split_audit` image-hash-disjoint; selection inputs never in eval |
| 7 | Multiplicity (E-Q1 mode) | false positive | BH-FDR non-waivable across all declared families; thresholds frozen pre-contrast |
| 8 | Generation firewall | invalid cross-gen number | PG2-only; mix arm is same-generation; any PG1 comparison is verdict-only |
| 9 | Comparator drift / agent-asserted facts | wrong kill-threshold | §9.0 recompute gate; cite-verify the prior-art claims |

---

## 9. Runbook (strict order; fail-fast; unblind-once)

> Each step has a gate. Do not proceed past a red gate. Compute → AWS `pg` (ephemeral, self-terminating; CPU aggregation on r-family `--no-weights`, Standard quota). No Modal.

**9.0 — PROVENANCE GATE (no GPU; do this first).** Recompute and write `BASELINES_W15.md`: (a) energy-ordered graft `R_cap` at r* from `results/eq1_r512_*` (assert it is the cliff value the design assumes — `[ASSERTED → VERIFY] ≈ 0`); (b) full-rank install ceiling; (c) W14 R_eff range and W11-A MMLU floor/ceiling; (d) confirm r* is the cliff rank from `graft_ladder.json`. **Cite-verify** every prior-art ID in §12 at the claim level. Set `δ_install`, `δ_retain`, `k` from these recomputed anchors. **Gate:** recomputed energy@r* must reproduce the cliff; if not, the premise is void — STOP and report.

**9.1 — OFFLINE DRY-RUN (no GPU, laptop).** Unit-test pure logic on tiny tensors: planted disjoint→O≈0 / identical→O≈1; permuted-null overlap matches `k/N`; `M=UᵀΔWV` round-trips < 1e-10 (reuse `gain_routing.decompose check_recon`); oracle arithmetic on a toy where the carrier direction is known. Run the full pipeline minus model-forward on real data + tokenizers (offline-gate rule, `feedback_offline_gate_before_gpu`). **Gate:** all pass.

**9.2 — FAIL-FAST PREFLIGHT (~0.3 GPU-h).** Reproduce ONE cached number end-to-end: load `build_pair("base-pt")`, recompute the `gain_routing` energy split on one matrix and match the cached W12 `controls.json` band; reproduce the W11-A blank-image MMLU floor/ceiling on small n. **Gate:** match cached → proceed; mismatch → halt (harness drift).

**9.3 — FREEZE.** Commit this prereg + `BASELINES_W15.md`; record freeze tag (SHA) + UTC. Thresholds now immutable.

**9.4 — STAGE-0 INSTALL arm (~2 GPU-h).** Build the RefCOCO backward (shared with 9.5). Oracle ceiling; leverage / energy / whole-loss / random-rotation grafts at r*; 3 seeds; score RefCOCO; write `metrics.json` + `controls.json`. `pg run infra.aws_pg.jobs.w15_install --type p5.4xlarge,g6e.8xlarge --s3-prefix results/w15_install_pt --budget-min 150`.

**9.5 — STAGE-0 RETENTION arm (~2 GPU-h GPU for gradients + ~1 CPU-h aggregation).** Build `I_forget`, `I_install` (reuse 9.4 backward), `|M|`; compute O, permuted null (B≥1000, CPU r-family `--no-weights`), magnitude controls, `f_perp`; 3 seeds; {pt, mix}. `pg run infra.aws_pg.jobs.w15_retention ...`.

**9.6 — UNBLIND-ONCE.** Apply the §6 rules → the 2×2 (§7). Fill the §11-grid. **This is the only unblinding.**

**9.7 — CRITIC-BEFORE-BELIEF.** An adversarial reviewer (different model/agent) audits the maps, the controls, and the fork *before* belief. Regenerate every figure after any critic fold (`feedback_post_critic_artifact_desync`). Write the result doc.

**9.8 — STAGE-1 (only if §7 greenlights a track).** Run the corroborating method experiment, hardened (§7). Otherwise STOP at the negative — it is the deliverable.

---

## 10. Artifacts, logs, figure suite

- `metrics.json` — every number the figures cite (O, O−O_perm per {pt,mix,seed}, null percentiles, magnitude-overlaps, f_perp, oracle/leverage/energy/wholeloss/random R_cap + CIs).
- `controls.json` — planted O (≈0/≈1), permuted-null raw samples (empirical-p+BH), magnitude-shuffle O, base-vs-after leverage rank-corr, seed std, frozen `k`/`δ`/win-rule snapshot.
- per-direction table (parquet, INSTALL): (matrix-key, dir-idx, σ, leverage, wholeloss, oracle-contribution, in_top_*). per-edge table (RETENTION): (key, i, j, S_forget, S_install, S_mag, in_top_*).
- `BASELINES_W15.md` (recomputed comparators + sources), `run.log`, `events.jsonl`, realized GPU-h per stage.
- **Artifact registry:** every figure/number → generating script + input content-hashes + DISCOVERY/CONFIRMATORY tag + commit SHA.

**Figure suite** (each = a claim backed by number+CI+null; PNG review + PDF; CI bands; null overlaid; finding in title; provenance footer):
- **F1 (headline INSTALL):** R_cap by selection {oracle, leverage, energy, whole-loss} at r*, random-rotation null band + the recomputed energy@r* anchor + full-rank ceiling. Title = the install verdict.
- **F2 (headline RETENTION):** O vs permuted-null band, planted anchors (0,1), magnitude-overlap reference. Title = separable/coincident/anti.
- **F3 (instrument validity):** I_forget vs I_install scatter (top-k highlighted) with `|M|` as a third color; base-vs-after leverage rank-corr inset.
- **F4 (out-of-span disclosure):** install vs forget gradient energy, in-span M vs `f_perp`.
- **F5 (robustness):** O and R_cap across 3 seeds + k∈{25,50,75}% with CIs (seed-stability gate).
- **F6 (Stage-1, only if greenlit):** the method frontier/ladder vs its baseline.
- Lead with F1+F2 (the forks), then controls F3–F5, then F6.

---

## 11. Pre-registered prediction grid (fill at 9.6, whatever the result)

| readout | predicted (pre-unblind) | observed | CI | null | verdict |
|---|---|---|---|---|---|
| energy-order R_cap @r* | ≈0 `[VERIFY 9.0]` | | | — | reproduces cliff? Y/N |
| oracle R_cap @r* | — (the key unknown) | | | rand-rot band | clears null? |
| leverage−energy @r* | — | | | 0 | >δ_install? |
| leverage−wholeloss | — | | | 0 | decision-specific? |
| carrier-overlap O (pt) | — | | | perm null | <p5 / in-band / >p95 |
| O vs magnitude-overlap | — | | | \|M\| | function beyond magnitude? |
| f_perp (install) | — | | | — | in-span gate valid? |
| O (mix, generality) | — | | | perm null | same verdict as pt? |
| **2×2 fork** | — | | | — | which track greenlit |

**Definition of done (check before declaring the gate complete):** [ ] §9.0 comparators recomputed + cited; [ ] all controls passed or instrument-null declared; [ ] every number has CI + null; [ ] ≥3 seeds, no silent seed-rounding; [ ] BH-FDR applied, unwaived; [ ] grid filled; [ ] figures regenerated post-critic; [ ] the 2×2 fork and the greenlit/▢-none track stated explicitly; [ ] result doc names the negative as a result if that is what landed.

---

## 12. Compute budget & references

**Budget (GPU-h only; staged, abort-early; p5.4xlarge / g6e.8xlarge fallback):** 9.0–9.1 = 0 (CPU/laptop). 9.2 preflight ≈ 0.3. 9.4 INSTALL ≈ 2. 9.5 RETENTION ≈ 2 GPU + ~1 CPU-h (r-family). **Stage-0 total ≈ 4.3 GPU-h** → a falsifiable gate-3 viability map. **Abort-early:** if the fork lands RANK-TAIL × COINCIDENT, STOP at ≈4.3 GPU-h with the principled negative; do **not** pay Stage-1. Stage-1 (only if greenlit): install ladder ≈ 12–20 GPU-h; retention frontier (4 arms × 3 seeds) ≈ 30–45 GPU-h. No blind spend; no calendar/engineering estimates (`feedback_no_engineering_cost`).

**References — VERIFY AT FREEZE (claim-level, §9.0; `feedback_cite_verify_gate`).** Energy≠function / magnitude≠saliency: Optimal Brain Damage (LeCun 1990); Movement Pruning (Sanh 2020, 2005.07683); Small-Singular-Values-Matter (2410.17770); Shuttleworth intruder-dimensions (2410.21228). Gradient-chosen > energy directions (the INSTALL honesty-arm prior art): LoRA-GA, EVA, SVD-LLM-V2, PrunedLoRA, Task Singular Vectors, Delta-SVD, ABM-LoRA — each `[ASSERTED → VERIFY]`; the novel sliver is *no-retrain graft of a base→FT delta × decision-token leverage × matched-norm random-rotation install null on a behavioral capability*, to be confirmed-or-collapsed by the LoRA-GA honesty arm. Do not state any of these in the result doc until the mapping is verified.

---

*End of pre-registration. Nothing in §6 changes after freeze (9.3). The most likely outcome on current evidence is RANK-TAIL × COINCIDENT — a sharp negative that costs ≈4.3 GPU-h and tells the lab the cheap-backbone gate-3 methods are dead, redirecting effort to parallel-path or predictive-triage. That is a result, not a failure.*
