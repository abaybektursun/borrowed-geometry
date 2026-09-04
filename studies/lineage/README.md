# Lineage — what is preserved and what changes when an expensively pretrained model is fine-tuned

> ⚠ **SUPERSEDED IN PART — read `studies/lineage/STATE_2026-09-04.md` first.** Four audits on
> 2026-09-04 found: the band is DEFINED as least-displacement (so "untouched" is circular); the
> 23.8×/44.4× load-bearing headline INVERTS under an energy-matched null (+49.14 vs +260.1,
> `INVERSION-HOLDS` 98/98 windows); z≈−3428 measures the null's 0.2% variance, not a 10³ effect
> (honest ratio ≈5×); 63% of the Adam suppression is the update rule; and the object itself is
> published (arXiv 2605.16600) while the name "gradient sink" is taken (arXiv 2603.17771).

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> ## ✅ 2026-09-03 — instrument alarm raised and RESOLVED the same day. No claim changed.
> The blank-image MMLU letter readout scores an off-format token surface (the processor appends a newline;
> the model answers with the no-space letter). Re-measured on both surfaces: identical accuracies, because
> the four-way ranking is surface-invariant; the pipeline also reproduces the banked per-item vectors
> exactly. All tags lifted. The real surviving caveat is the forward condition, not the readout — the
> blank-image shell costs the healthy model 0.158 accuracy on the same items, so install claims carry the
> text-only number beside the shell number. See `2026-09-03_INSTRUMENT_INCIDENT.md` and `CLAIMS_LEDGER.md`.
> Unaffected and still standing: C6, the crosscoder with FVU 8.6, is VOID.


This subtree holds a focused research thread: **given a model X that someone else paid heavily
to pretrain, and a fine-tune Y of X for a downstream task, what is preserved, what is rewritten,
and what is genuinely new?** The thread is interpretability-led but instrument-trinity-disciplined
(controls beat null, never zero; every claim has a CI; every figure backs a number + CI + null).

The end-game for the thread is threefold (the third was discovered, not planned):
- **Reuse.** Which pieces of a pretrained model can be kept frozen (and reused as-is) vs which
  must be adapted? Where does adaptation actually live (weights, geometry, features, behaviour)?
  The answer informs cheap, principled fine-tuning recipes — and the choice between LoRA, full
  fine-tune, swap, or distillation.
- **Mechanism.** Of the parts that DO change, is the change *re-weighting of existing features*
  or the *installation of genuinely new features*? The two have different reuse implications and
  different downstream-risk profiles.
- **Dispositional layer.** A capability absent from *behaviour* can still be *latent* — cheaply
  restorable by further training. "Preserved/deleted" therefore needs a **budget subscript**
  (manifest = zero-edit score; latent = best score reachable within an edit budget) and an
  **interface subscript** (through which readout the task is run). Measured directly by the
  W16–W18 + SAV + SHARP arc; the conceptual master is
  [`paligemma2/research/2026-05-31_conceptual_lessons.md`](paligemma2/research/2026-05-31_conceptual_lessons.md).

**One-line state of the program (2026-06-23).** Both studies have run end-to-end. The cross-cutting
finding: *the measure is not the mechanism* — the cheap, energy/variance-ranked instruments
(features, geometry, output-KL) read "preserved" while a behavioural capability is gone; the loss is
a full-rank, direction-specific weight rewrite those instruments cannot see; and the lost capability
is **cheaply re-learnable (latent/recoverable) — but only from the pretrained substrate**: FAIRSCRATCH
(2026-06-23) closes W17's under-trained-baseline confound — a *fairly-trained* from-scratch decoder
recovers **chance** (sealed ΔS_A 0.64, 4× δ_eq, 3 seeds × 2 draws), so W17's +0.64 survives its
strongest control and the recoverability is **reachability, not just compute** (`H_construction`).
*Retention*, though, is position-dependent: the
single-hop deletion is a readout **re-pricing** (content recognition retained — REPRICE), but **by the
deployed robot policy content recognition is genuinely erased** (cloze at floor, not just the MCQ-letter
readout — OWN-EMBED + PCR) — a single-hop-vs-deployed dissociation. **RFP (read-from-passage, 2026-06-21)
qualifies this: the same own-embed shell floors a no-stored-fact reading task too → the deployed
"erasure" is NOT knowledge-specific (reading and recall die together; π0 at the reader floor, π0.5 a weak
partial; the same text-shell scope-limit binds PCR).** Verdict ledger + frontier below.

> 📑 **Single source of truth → [`RESEARCH_INDEX.md`](RESEARCH_INDEX.md)** — the program-level code
> registry (every A/W/E/N/XGEN/VLAT/GraftLM workstream + one-line verdict + authoritative doc), the
> headline result + confidence tiers, the **decision tree**, and the live open questions. Start there
> to navigate; the per-study READMEs below hold the detail.

## Per-model studies

| dir | model · **generation** · base (layers) | status | what it studies |
|---|---|---|---|
| [`paligemma2/`](paligemma2/) | **PaliGemma 2** · Gemma-**2** · `google/gemma-2-2b` (**26L**) → `paligemma2-3b/10b-{pt,mix}` | **DONE** — single-hop dissection (A1, W1–W15) + the dispositional program (W16–W18, SHARP); status table in [`paligemma2/README.md`](paligemma2/README.md) | The in-depth before/after dissection. Vision tower **translated** (reusable frozen), LM **re-written** (re-weighted, not augmented — **W9**; W4 re-scoped to `UNMEASURED` 2026-08-02). Free-standing text-QA **deleted** while features/geometry read preserved (W11-A); the rewrite is full-rank, direction-specific, entangled (W12/W14/W15). The deletion is **manifest only** — the capability is latent and cheaply re-learnable (W16/W17), and **FAIRSCRATCH confirms that re-learnability is a property of the pretrained init: a fairly-trained from-scratch decoder recovers chance, so W17's +0.64 survives its strongest control (`H_construction`)**. |
| [`paligemma1-pi0/`](paligemma1-pi0/) | **PaliGemma 1 → π0 → π0.5** · Gemma-**1** · `google/gemma-2b` (**18L**) → `paligemma-3b-pt-224` → `lerobot/pi0_base` | **DONE (Tier-1 geometry + cross-gen + lineage savings)** — E2b/N5C, XGEN, VLAT, SAV-A/B; Tier-2 function arm deferred. Status in [`paligemma1-pi0/README.md`](paligemma1-pi0/README.md) §8 | The lineage followed into a deployed robot policy. π0 geometrically **extends** PG1's directions (unique among 24 siblings — N5C); the PG2 structural verdict **replicates** cross-generation (XGEN, qualified — `H_retain`); free-standing text reasoning is **GENUINELY DELETED in the deployed policy** — VLAT's base-embed INCONCLUSIVE was resolved by **OWN-EMBED** (own-embed readout ≈ floor) and confirmed by **PCR** on the cloze *content* readout (policy cloze at floor, not just the MCQ-letter axis; π0 clean, π0.5 small residual — a single-hop-vs-deployed dissociation vs REPRICE's ~85%-retained single hop); **but RFP (read-from-passage, 2026-06-21) shows this deployed deletion is NOT knowledge-specific — the same shell floors a no-stored-fact reading task too (base 99.6%; π0 25.1% at floor → reader-dead; π0.5 31.1% weak partial); reading and recall die together (H_reader-intact falsified);** the capability stays **re-learnable / storage-conserved** (SAV-A + SHARP-2, a separate recoverability axis). **CTRLIFACE (2026-07-01, DONE/diagnostic):** what the deployed π0.5 policy reuses from its backbone for CONTROL — ablating the rank-k action-sensitivity subspace `S_action` (activation-grad Gram of the flow-matching loss) from the backbone residual during sealed LIBERO rollout craters `pc_success` MONOTONICALLY (0.95→0.30, k=1→128) beating an energy-matched-random null (RF≈1.0; gap ci-lo 0.095>0) yet **no small k floors control** ⇒ **`H_distributed`** (direction-specific but NOT a low-rank interface; no freezable handle); `S_text` is near-orthogonal + causally non-critical (ablating it preserves control, RF 1.22 ⇒ Axis-2 `H_shared` knife-edge). IFF-bar not cleared → diagnostic. **INHERIT (2026-07-02, DONE/diagnostic):** is that `S_action` read inherited from pretraining or built by robot-training? Transporting the frozen `S_action` bank into **PaliGemma-1** shows it is **INHERITED** — load-bearing in PG1 at L0 before any robot training (ppl +29 vs em +3; robust across an independent noise draw; *exploratory* — the forward CKA transport gate went red, a weak instrument, so the sealed forward was skipped) — **but a distinct subspace: NOT the VL computation** (G-reverse: ablating PG1's `S_vl` leaves π0.5 control intact, RF 0.95/1.10 at L0/L14) **and NOT the conserved primitive `U_unt`** (U_unt ablation preserves control RF 0.95; `S_action`⟂`U_unt` near-orthogonal; robot-training conserves U_unt too). The inherited content pre-exists in the same directions (Arm C PG1-twin R² 0.77 vs 0.50). Distributed/high-dim + flow-noise-unstable (top-16 subspace 36% reproducible → a subspace *family*) ⇒ no cheap handle → diagnostic. **ENDOW (2026-07-03, DONE):** the pretrained endowment named along four axes. **Origin CONFIRMED** — swapping INHERIT's weak CKA leg for a direct forward-effect gate (green) and spending the preserved seal once, transported `S_action` at L0 clears on the sealed half (gap ci-lo 0.533, BH p 5e-4) → `H_inherited-aligned(L0)`, the deployed controller runs pretraining-made structure. **Form:** the invariant-core conserved subspace is UNIVERSAL across every projection (q/k/v/o/gate/up all beyond the rotation null — F3 "mlp has no core" refuted) but NON-uniform in canonicity (MLP cores crisp 0.85, v_proj 0.31 ≈ read → a two-kinds-law counterexample). **Potential:** at power (relearn n=8000) reachability-without-content is REAL (PG1 re-learns MMLU +0.745 over scratch) but FRAGILE (robot training drives π0 to scratch-level, −0.765 vs PG1 → destroys the re-learnability, not just the content) and HOLISTIC (the 8-cell gain-of-function ladder shows no component — not even the conserved primitive — carries it → `H_holistic`). **Plurality:** read⇒inherited and conservation-is-special (robot hop avoids every core below chance, 6/6) both hold. 5/10 blind predictions missed; practical read — reachability is a basin property, so protection-based reuse is the wrong shape. **RATION→STENCIL (2026-07-14→16, DONE):** does the two-regime susceptibility map Q *prescribe* an intervention? RATION: Q is a DIAGNOSTIC not a compression PRESCRIPTION (allocating a bit-budget by Q preserves LESS behavior than energy, at all 18 layers — the large-perturbation regime is governed by reconstruction). **STENCIL** then tests the SMALL-matched (fine-tuning) regime Q was built for — a fixed-basis adapter pins the residual writer's output factor to `U_policy` (susceptibility vs energy vs random) — and finds Q is DIAGNOSTIC there too, `H_subspace-agnostic`: adapting inside the top-Q subspace reaches LOWER task competence than the energy axis or even a RANDOM subspace (mean max-gain sus +0.022 < energy +0.028 < random +0.031, scale-matched; sus 0/9 reaches τ*), because high-Q directions carry behavioral SENSITIVITY but not task GRADIENT. Two novel predictive by-products survive: **Q⊥energy separability is a MID-STACK + L0 phenomenon** (overlap≈0 at L0 & L5–L11, ≈0.6–0.96 at both ends — LATLOC-aligned) and the **PG1 adaptation regime** (gentle-lr learns / aggressive-lr destabilizes; multimodal VQA/COCO collateral vs broad-MMLU transfer). The prescriptive practical gate is NOT earned — the map predicts damage, it does not prescribe efficient adaptation. **CLEAVE (2026-07-17, DONE/diagnostic):** the successor that asks the question STENCIL's result implies — Q ranks directions by *damage*, so does it prescribe what to **remove**? Answer: **no, and the map's top-*r* is not a reproducible object at all.** Measuring Q **≥3× independently per layer** shows independent measurements agree on only **18.6%** of `U_sus` at r=20 — *STENCIL's own r\**; stability RISES with rank (0.97@679) because Q is built as *spikes + a bulk scalar per Σ sub-band*, making within-band eigenvectors **exchangeable** (at r=5 the overlap is 0.395 ≈ **2/5** = exactly the 2 reproducible spikes). **8 of 18 layers certify at NO rank; the whole-stack intersection is EMPTY** ⇒ every low-rank map arm in this lineage (STENCIL's r*=20 included) was reading a partly-arbitrary slice — which *explains* STENCIL R2 rather than overturning it. On the one axis that needs no task range, the **task gradient is measured** (T4 fix) to live in **energy**: a 20-dim energy subspace captures **26× chance** vs 6× for `U_sus`, with the random null pinned to the Haar floor. And the sharpest transferable finding: **gradient concentration ≠ solution concentration** — deleting an entire 679-dim subspace across 8 layers, *including the energy subspace holding 54% of the gradient*, leaves the task **intact**. PROTECT's sealed primary lands the frozen verdict **`H_diagnostic-only`**: `E_protect = −0.0048` CI **[−0.0104, 0.0000]** (n=5) — removing the map's directions buys nothing over removing a random subspace. (Three intermediate author claims about the *ordering* of policies were **retracted on n≤2** — see the journal's E19: the ordering reshuffles between runs and its sign tracks how much the subject forgets, not the map.) TARGET points the same way at iso-*forgetting* (into-energy +0.120 vs into-sus +0.070 ≈ into-random +0.061; n=2, directional). The unifying `learning=energy, forgetting=susceptibility` is measured **half-true** — its learning leg holds, its forgetting leg is unsupported. Also corrects the lineage's own recipe premise: **PG1 MMLU fine-tuning reliably damages and rarely teaches** (1 of 18 subjects learns; 6 negative; A-STENCIL-9 had validated "cleanly learns" on n=1). **QUORUM (2026-07-17, DONE):** the successor that turns CLEAVE-R5 (`gradient concentration ≠ solution concentration`) into one measured quantity — the **necessary-rank n\***, the smallest removal rank at which an installed capability's task-gain retention breaks — across a bank of 13 CARRY capabilities. Frozen verdict **`H_compact`**, but "compact" means ENERGY-ALIGNED, not low-rank: removing the top-r ENERGY subspace breaks a capability a median **174 ranks earlier** than removing r random directions (Δn\* CI **[113, 308]** > random-vs-random null band 50; Δn\* > 0 for **all 13**), so storage does follow the gradient's energy directions — **refuting the hypothesis-to-kill** (`H_redundant`: energy no better than random) that the near-isotropic energy census (Arm-0: Σ only **2.2× chance** at r=20, yet Q@679 = 0.364 reproduces CARRY's stiff-band 0.352) had foreshadowed. YET n\*_energy is a **1→1028-of-2048 continuum** (median 91, unimodal dip p=0.22): a rank-≤25 surgery removes ~half the bank (ai2d 1.3, docvqa 9, ocrvqa 22) and cannot touch the other (vqav2 1028, cococap 776). The practical handle is the predictive Arm-3 result — **the curvature footprint predicts n\*_energy** (Spearman ρ=**0.65**, p=0.015, FDR-passing) while energy-concentration (0.22) and ‖ΔW‖ (0.02) do NOT — so a capability's curvature footprint triages whether a low-rank install/protect/remove surgery will work on it; the Arm-0 energy census, being near-isotropic, does not forecast functional necessity but curvature does. A create-vs-inherent check (Arm 2) shows a deliberately rank-8 update still needs n\*=153 energy directions ⇒ the diffuseness is representational, not a fine-tuning-trajectory artifact. The **first non-null map result** in the RATION→STENCIL→CLEAVE arc (energy-alignment is real, robust, and universal); the practical leg is a bounded triage rule gated by n=13 / single-model / correlational (cross-model n\* + a causal curvature test are the named successors). **FULCRUM (2026-07-18, DONE/diagnostic):** that causal curvature test — strip a capability's curvature content (ΔW−θ·P_curv on the R1-safe r=679/CERT8 subspace) and ask whether n\*_energy falls more than a matched random strip AT MATCHED GAIN. **H_lever finds no support.** *Leg A (test-time)* frozen verdict `INSUFFICIENT-primary`: the matched-gain test is structurally unpowerable on the one reproducible curvature subspace — only 2 of 13 caps are movable enough to reach g\*, and those are the n\*=1 caps with no rank to lower, while the high-n\* diffuse caps where curvature could matter are unmovable (a rank-matched random strip can't follow curv deep enough; two measured confounds — reachability ≤33% Haar capture, and weak purchase, an 8/18-layer strip removing 0–4% of a diffuse cap's gain). *Leg B (training-time)*: a curvature penalty DOES collapse n\*_energy 669→~3 at preserved gain — but the matched **random**-subspace penalty collapses it just as well (669→1), so the n\*-lever is **generic, not curvature-specific**. The footprint moves and the controls fire, so the instrument is sound; QUORUM's ρ=0.65 stays a correlation, not a causal curvature lever (Q is diagnostic, not prescriptive — the RATION→STENCIL→CLEAVE arc extended). IFF-bar not cleared → diagnostic; the products are a feasibility bound on interventional curvature-unlearning + the movable⊥high-n\* obstruction + the generic-not-curvature training result. **LACUNA (2026-07-28, DONE/map-completion+diagnostic):** the audited hop×axis gaps filled in one program — one PG1-VLM shell, one 4-task battery × {real, gray-128}, every lineage stage a row. **The VLA hop's consumption of the multimodal faculty is RECIPE-DEPENDENT, not intrinsic, and FACULTY-SELECTIVE within the preserving recipe:** π0 is `consumed` on all four tasks (S=0.000, Δ_perception=0, rare-token-gibberish generation) while π0.5 is `retained` on VQAv2 (raw **0.6938** vs the 0.5134 PG1 ceiling — it *exceeds* it) and TextVQA (S **0.781**), `partial` on COCO (0.073), `consumed` on RefCOCO (0.000) — a monotone ordering tracking the co-training recipe's task shape. **H_uniform and H_shell both KILLED**: the identical shell/items/prompt yields canonical VQA from π0.5, so π0's hard 0.0 is a property of π0's WEIGHTS, not of the re-shell — the control the spec could only have disclosed via the G5 cap. The retained capability lives substantially in π0.5's **co-trained embedding** (S 1.000→**0.165** under PG1's table; 2f: π0's tied head is 0.6% from PG1's, π0.5's **28.2%**). **Cell 4A-cloze filled:** PG1 reads at **63.40** RFP-cloze (answer in the prompt) while its MCQ letter axis sits at chance (**26.85**) — REPRICE's letter-vs-content dissociation at the INSTALL hop, so every prior PG1 text number here (VLAT S_text 0.182) is on the readout that is at chance. **Cells 8A–8D filled:** neither vision tower is byte-frozen (max|Δ| **0.94** / **1.90**) yet both are subspace-PRESERVED (0.6755 / 0.4515 vs matched-rotation null p95 **0.0298**). **2d:** text geometry across the install is `partial`, P=**0.4515** — on a REBUILT instrument (v1's contiguous split-half ceiling was invalid, P=4.6>1; v2's two independent ceilings agree to 0.0002). **A negative control result worth carrying forward: the Frobenius-matched Gaussian stable-rank band is an UNFAILABLE null** — 126/126 ΔW matrices fall below it, but so do **123/126 BASE matrices**, and srank(ΔW)/srank(W_base)=**1.331**, so "the gemma→PG1 install is low-rank" is NOT supported and any lineage result resting on that null deserves the same control. Arm 3 **VOID-by-budget** but F0 proved **U3/U4 buildable** (604 backbone + 164-key expert untouched, banked to S3) → P-A3-1 not triggered, cell 5C/5D-action stays **OPEN**. Withdrawn after control: "π0.5's backbone beats PG1 as a VQA model" — the ordering REVERSES under a forced-choice readout (0.4987 vs 0.7747, chance 0.25); that post-hoc arm also showed π0's image path is **worse than useless** (Δ_perception −0.104), not merely dead. IFF bar: predictive ∧ novel, **practical NOT earned**. **PLENUM (2026-07-28→31, DONE/map-completion):** LACUNA's successor — the deliverable is a *completed map* in which every cell is `measured` / `impossible` / `VOID`-with-a-named-gate / `rule_selected_out`, so `pending` is a mechanical predicate rather than a judgement. **It is complete: `pending = 0` over all 1054 frozen cells** (measured 582, VOID 155, impossible 100, rule_selected_out 217). **The sealed predictions do not beat chance** — program/`H_recipe` 41/112 = **0.366**, `H_fragility` 0.482, `H_similarity` **0.25**, with 56 of 168 sealed cells unmeasured and listed rather than dropped. **Arm 1: nothing predicts faculty survival** — over n=26 hop-children (104 rows) recipe-membership has ΔLOO +0.0437 (p_perm 0.0095) but its bootstrap CI is **[−0.383, +0.921]** (`excludes_zero: false`) and the fitted law predicts worse than the mean (**R²_aug = −0.617**); §6's frozen conjunction requires ΔLOO>0 *with a CI excluding 0*, so **`H_recipe_supported = false`**. The permutation p and the CI disagree, and the pre-registered rule is the CI; a format/capability *dissociation* was **RETRACTED** when a critic's named test (re-fit excluding grounding) flipped all three predictors. Forced-choice grounding is `VOID/N1_power_gate` for every unit *including the CEILING* — a statement about the readout, not the units. **Arm 2 is complete and entirely VOID**: the gemma-2b stream's two seeds agree at **0.232** against a 0.50 identity floor while its FVU is a healthy **0.117**, reproducing REGRAIN's "R² never validates a featurizer" from this program's own data. **Census:** PG1 differenced against itself is an exact **0.0** (the load path is verified deterministic, which the whole census rests on); the action-expert census carries an *unplanned matched control* — U3/U4's **freshly initialised** experts land INSIDE the Frobenius-matched Gaussian band (355.5 / 355.0) while both trained experts land far below it (π0 90.2, π0.5 35.4), so the trained-vs-untrained contrast survives N2 even though the band claim alone does not (123/126 PG1 *base* matrices are also below band — LACUNA's unfailable-null lesson, reproduced). **Instrument self-correction:** the forced-choice battery is **not** bit-deterministic — 74 verified replications beside 18 benign disagreements (0.05–1.8% of items flip on near-tie argmax, shifting a cell mean ≤0.005 against CIs of 0.02–0.05, so no verdict moves); the earlier "deterministic" claim generalised from the two units that happened to agree and is retracted. **Arm 3:** bf16 AdamW makes the §2.3 co-training intervention runnable on a 44 GB card — fp32 needs ≈53 GB, and the "80 GB" blocker was an fp32-master *assumption*, not a measurement — so the pre-registered `cotrain_loader_infeasible` pivot is **unavailable**: feasibility was measured and it passed. **Two label defects, each of which would independently have manufactured `U3c ≈ U3`** (the reading that kills H_recipe-causal) were caught by measurement: the VL stream supervising PaliGemma's **trailing newline** (17.04→0.0045), and the answer sitting in the **bidirectional prefix** where the model can attend to it while predicting it (→0.012). The pre-committed adjudicator then established the intervention has strength — held-out VQA CE **1.7050 → 0.7062** (drop 0.9988, `generalises=true`) on rows disjoint from both the battery and the supervision **by construction**. An unplanned instrument check falls out of the grid: **`u3` reads exactly `pg1`'s 0.7815**, so battery and census agree on a byte-level fact through disjoint code paths. **But `H_recipe-causal` is NOT adjudicated and cannot be at this budget** — U3's LM is byte-identical to PG1, so it loses no faculty for co-training to spare. u3c's VQA contamination was **repaired, not carried** (clean 0.8460 vs contaminated 0.8618 — the overlap worth only 0.0158, leaving **+0.0645 over the ceiling** real and unexplained). IFF bar: **practical NOT earned** — a completed map plus a measured null is diagnostic. |

> ⚠️ **Generation firewall.** `paligemma2/` is Gemma-**2** (`gemma-2-2b`, 26L); `paligemma1-pi0/` is
> Gemma-**1** (`gemma-2b`, 18L) — a *different model generation*. The two HF ids differ by one character.
> **Never diff weights/features across the two studies** (the code asserts `n_layers==26` vs `==18`).
> Across studies, compare **verdict labels only, never numbers.**

## Program arcs & verdict ledger (the map)

**COPERNICUS (open 2026-08-17, `science/copernicus`).** Successor to MERCATOR; decides the two
questions MERCATOR left open. Spec (frozen v0.7):
[`paligemma1-pi0/research/2026-08-17_copernicus_program_spec.md`](paligemma1-pi0/research/2026-08-17_copernicus_program_spec.md)
· journal `…/2026-08-17_copernicus_journal.md` · board `…/copernicus_board.md` · arm ledger
`…/copernicus_arms.tsv`. Primaries: **CO-A1** (item 27 — does the sink carry load-bearing cargo, or
is it a parking lot?) and **CO-A2** (item 86 — is the release a mechanism, or optimizer degradation
wearing one?). Landed (W-0 complete): **CO-A2 MECHANISM-CLEAN** (learning-rate degradation does not explain the release; noise ladder COVERAGE-IMPOSSIBLE) · **CO-B3 REFUTER-FIRED** (release depth-uniform) · **CO-A1 VOID-INSTRUMENT** (twin gate + no unflagged k; item 27 NOT decided, full reading shipped) · **CO-F1 REFUTER-FIRED** (γ² is not the sink address) · **CO-M4 REFUTER-FIRED** (item 54 — core motion under SGD is diffusive,
but no more so than a matched-random subspace of the same width). Result doc:
[`paligemma1-pi0/research/2026-08-17_copernicus_result.md`](paligemma1-pi0/research/2026-08-17_copernicus_result.md).
**CO-X4 PARKED** — its stated input, short-run ΔW, is banked nowhere (unlock = any run that banks
short-FT ΔW or per-layer Grams).

Verdict **labels** + result-doc pointers only — every number lives in the cited result doc +
`results/<ws>/metrics.json` at its freeze tag (never quote a number from this index; recompute from
the artifact — see baseline discipline in [`../../CLAUDE.md`](../../CLAUDE.md)). Per-workstream detail:
[`paligemma2/README.md`](paligemma2/README.md) · [`paligemma1-pi0/README.md`](paligemma1-pi0/README.md).

**PaliGemma-2 (Gemma-2) — the in-depth dissection.** *Reuse:* vision **translated** / LM **rewritten**
(A1). *Mechanism:* ΔW full-rank, depth-uniform (W1); **no new features** — now **W9 only**, since
W4 was re-scoped to `UNMEASURED` on 2026-08-02 (its crosscoder ran at the setting TESSERA's P1
proved blind, and its own shuffle null could not fire; see the W4 row in `RESEARCH_INDEX.md`); text geometry
preserved (W8), Platonic alignment null (W3); the rewrite is gain/routing/out-of-span with
**enrichment ≠ energy ≠ function** (W12); capability install is rank-expensive and direction-specific,
not isolable by energy (GraftLM/E-Q1 — the surprise's sole anchor). *Behaviour:* free-standing
text-QA **deleted** under green representational lights (W11-A); the loss is **deletion, distributed,
direction-specific, no-cheap-repair** (W14) and the forgetting/install carriers are **entangled**
(W15, no separable freeze subspace). W13 (sparse APD/SPD): **INCONCLUSIVE**.

**Dispositional program (Gemma-2) — manifest vs latent.** The deletion is **real**, not a metric
artifact and not shallow suppression (W16: `metric-induced (graded)` margin is dispersion, not signal;
`H_deletion stands` against zero-gradient probes). But the capability is **latent** — it **re-learns
cheaply** (W17: `H_savings`, content not erased); **FAIRSCRATCH (2026-06-23) closes W17's M2 confound
— given its own fair, blind-frozen recipe a scale-matched from-scratch decoder still recovers chance
(sealed ΔS_A 0.64, 4× δ_eq, 3 adapter seeds × 2 decoder draws), so the +0.64 survives its strongest
control: warm-start buys *reachability*, not just compute (`H_construction`; frozen verdict
INDETERMINATE-untrainable / `all-admissible-unsafe` — the random decoder fits the labels harder than
pg yet generalizes to chance, and only via instrument-degrading recipes).** Incidental forgetting
sits **deeper than engineered unlearning**, on the data axis (W18). SHARP refinements: the **trained re-entry channel is rank ≤ 64**
(distinct from the ~512 data-free graft cliff — different channels), and the robot-policy substrate is
**re-priced, not destroyed** (SHARP-2). Plan + journal: [`paligemma2/research/2026-06-09_dispositional_program_spec.md`](paligemma2/research/2026-06-09_dispositional_program_spec.md),
[`…_dispositional_program_journal.md`](paligemma2/research/2026-06-09_dispositional_program_journal.md).

**Gemma-1 lineage (verdict-only vs PG2).** π0 **extends** PG1's weight directions, uniquely among 24
same-init siblings (E2b/N5C — geometry only). The PG2 raw-ΔW structural verdict **replicates**
cross-generation while the behavioural deletion is **incomplete** on PG1 (XGEN, `H_retain` — a
qualified replication, *not* a boundary). Free-standing text reasoning is **GENUINELY
DELETED in the deployed π0/π0.5 policy.** VLAT's base-embed read was INCONCLUSIVE (cannot tell
*deleted* from *co-adapted-away-from-base-embed*); **OWN-EMBED** resolved it (read under each policy's
own co-adapted embedding, π0/π0.5 ≈ floor → genuine, not a base-embed artifact); and **PCR** confirmed
it on the **cloze *content* readout** REPRICE showed could read "deleted" while content survives —
policy cloze sits at the floor too (π0 clean; π0.5 a small knowledge-specific residual; readout-hardness
+ own-vs-base-embed interface artifact both controlled), a **single-hop-vs-deployed dissociation**
(REPRICE's Gemma-2 single hop retained ~85% cloze; the deployed policy retains ~0%). **⚠️ RFP
(read-from-passage, 2026-06-21) qualifies the deployed claim: the SAME own-embed shell also floors a
no-stored-fact READING task (base 99.6%; π0 25.1% at floor → H_reader-dead robust on all 3 splits;
π0.5 31.1% → weak H_partial-reader), so the deployed "erasure" is NOT knowledge-specific — reading and
recall die together (H_reader-intact FALSIFIED). It holds only as "no free-standing text ability survives
in the backbone-as-text-model"; the text-shell scope-limit binds PCR equally. Diagnostic/guardrail, not a
predictive∧novel∧practical win.** *Separately* —
a distinct recoverability axis, not current readability — the latent text capability is **re-learnable /
storage-conserved**: consumed to the 16k-radius floor after the robot hop but re-priceable beyond it
(SAV-A + SHARP-2), and **representation overlap predicts latent relearnability** between regimes
(SAV-B, DISCOVERY). Index:
[`paligemma1-pi0/research/2026-06-07_gemma1_lineage_program.md`](paligemma1-pi0/research/2026-06-07_gemma1_lineage_program.md).

**TESSERA (2026-08-03) — the deepest instruments, pointed at the lineage flagships, then repaired.**

| code | one line | authoritative doc |
|---|---|---|
| **TESSERA** ✅ | The FT-consensus q/k core **survives** the VLA writes and they enter it at **0.388×** the matched-random rate (same-base control). At feature grain, **π0 is the only unit that loses features** and **install the only one that adds them** — both REAL against a sibling-pair band that *could* have failed — yet π0 retains 93–98% of PG1's features while performing at chance, so erasure does not explain the collapse. **"Erasure" is unlicensed** (N4's positive control fails), **"the lineage writes avoid each other" is not supported** (hop writes are measurably flatter than FT writes), **K1 is INSTRUMENT-SUSPECT** (N3 fired at 82%), and **PG2's W4 verdict is re-scoped to UNMEASURED** (its shuffle null could not fire). IFF bar not earned: map-completion + instrument result. | `paligemma1-pi0/research/2026-08-02_tessera_result.md` · `2026-08-03_tessera_fix_result.md` |
| **CORE-PROVENANCE** ✅ | The untouched q/k core is **INHERITED** — load-bearing in `gemma-2b` itself (**+4.509** ppl vs **+0.086** matched-random, **52.6×**, PG1 positive control valid at 50.9×), with transport across the install hop shown well-posed (36/36, overlap 0.911 vs 0.033). The install-write leg is **census-only** — its band failed the base-matrix control — so the verdict rests on the causal leg alone. Kills *same-parent* on the universality ladder; rungs 1/3/4 remain unfunded, so the core is still not shown universal. | `paligemma1-pi0/research/2026-08-03_core_provenance_result.md` · `2026-08-04_core_provenance_reconciliation.md` |
| **GESTALT** ✅ | the geometry seed made falsifiable — three arms, one spine (every claim vs a moment-matched Gaussian twin). **Arm S: certified beyond-second-moment shape content at L9** — splat-swap (MPPCA K≤64, r=2, frozen reconstruction rule) preserves VQA per-seed up to 0.24 at K=64 (unswapped 0.553) while EVERY twin-fit atlas preserves 0.000 — scope per critic: the twin is a CONSTRUCTIONAL floor (its fit is K near-copies of the global Gaussian), so the member p ≤ 7.0e-4 (BH) certifies real≫0; corroborating two-sided contrast: K=1→64 LL gain **417.07 vs 95.08 nats/pt**. **L14: rule-formal H_no-shape, disclosed vacuous** (the whole family floors, real ≤0.009 — instrument healthy, no range). **Arm D: the sealed present-but-unread-made-geometric prediction REFUTED** — π0 atlas survival **0.000** ×4 pairs at the band-valid site (S_norm 0 for any ceiling); π0.5 gradation **VOID-degenerate** (both units exactly at floor; strict statistic cannot fire); L9 correspondence **VOID 16/16 band-inverted** (τ_move 9.2e5 ≫ τ_chance — heavy-tail Bures cost, no ceiling; the ordering guard fired as designed); context: ft-aokvqa-da (behavior-preserving) keeps S_norm mean 0.405 while ft-refcoco-seg keeps 0.008 — correspondence tracks behavioral survival, flagged not confirmed. **Arm F (exact geometry): the U3c/U3 action-expert fields CONVERGE over training (D_rel 0.481→0.302) yet the endpoint gap exceeds the within-model drift null** (0.3025 [0.2963,0.3086] vs 0.2614; p ≤ 5.0e-4 BH; post-hoc split-half band 0.00037; P5 own-integrator bitwise-exact ×3) — co-training measurably shapes the field; **F2: no behavior-certified compression** on a 5-rung ridge ladder reaching 2.2% of the 5.78e8-param expert (231× gate miss; ratio NOT computed — ladder-relative). 26-entry defect ledger (D1–D26; 4 critic-caught post-measurement), **0 wrong measurements banked**; 12 offline-gate runs + a standalone d=2048 P1 gate; sealed predictions predate every Arm-D artifact by 6h13m (critic-verified); different-model critic: 24 findings, ALL folded, aggregate+figures regenerated. IFF bar: predictive∧novel (twin-certified shape; field-develops), **practical NOT earned**. | `2026-08-04_gestalt_result.md` (POST-CRITIC) · journal `2026-08-04_gestalt_journal.md` · spec `2026-08-04_gestalt_program_spec.md` |
| **PRAGNANZ** ✅ | POST-CRITIC (28 findings, 2 FATAL, 4 grid rows changed). Ladder primary **VOID at K=32 (no range** — above-floor window 0.022 ≈ 1 SE, max power ≤29%); K=16: ft-max arrangement readable all-4 pairings (worst p 0.0019). The frozen sign criterion **AGREES** across instruments; the joint-permutation control bounds the co-occurrence-specific cost at **≈+0.02–0.03** (the 0.33 BSF contrast was ~90% cross-row mixing). Restore NULL; transport worse than none (p 0.0027). **H_mean-cancel dead** (RoR 1.16/1.32, p=1.0). DOME-core alignment 0.51–0.72 vs 0.125 isotropic, core-specific (actPCA 0.0725) but 24-draw-floored formally. In-core gradient share 0.8% (VLM scope). M4 A/B **no resolution** (all crossings inside the baseline's 750-step seed spread; P4 anchor digit-for-digit). M5: no ordering; exploratory **in-core rank-32 endpoint +0.11..0.14 both seeds**. PZ-D1..D5+PZ-FR; 22.5 GPU-h. IFF bar NOT cleared — boundary/instrument program. | `paligemma1-pi0/research/2026-08-06_pragnanz_result.md` (POST-CRITIC) · journal `2026-08-05_pragnanz_journal.md` · spec `2026-08-05_pragnanz_program_spec.md` |
| **TENANT** ✅ | POST-CRITIC (32 findings, 4 FATAL, 5 rows changed). MDE: **underpowered non-replication** of the PRAGNANZ anomaly on cococap (corrected power 0.30 at BH; 9.4% live items; both frozen tie-branches fire); Wing P closed. Q5: capture is **leverage-borne** (0.40 > core 0.26 ≫ Haar) with zero conversion. **Mechanism: Adam-suppression stands on converged controls** (16× in / 0.2× out under Adam; SGD disp rises to the gradient ratio 16.3/22.3); take-revert KILLED by the measured null (in-core ≡ random at 0.902); qk product interaction ≈ zero. A-TENANT-1: Adam leaks any subspace-seeded adapter off-span — PRAGNANZ M5 arms were gradient-confined (bit-exact P2). TN-E1..E12. ≈8.3 GPU-h. IFF bar NOT cleared. | `paligemma1-pi0/research/2026-08-06_tenant_result.md` (POST-CRITIC) · journal `2026-08-06_tenant_journal.md` · spec `2026-08-06_tenant_program_spec.md` |
| **REFEREE** ✅ | POST-CRITIC (15 findings, 2 FATAL; the pre-critic VOID verdict retracted in full, ladder branch executed). The motion Adam suppresses in the inherited core is **NOT inert** (registered lean refuted): a delivered dose ladder (1.1×/4.0×/22× Adam's own out-of-core motion) gives **+0.02 task at low dose** and destroys the model at high dose — a measured trade, not H_signal. **H_guardian refuted: collateral damage follows ppl ∝ motion^1.42, with subspace identity only second-order** (the leverage cells bracket the core's curve, 0.50–2.50×, no consistent sign). Instrument finding: **gradient-scaled doses are not dose-matched across subspaces** — match REALIZED motion, not nominal λ. R1 (TENANT's VOID, redone): frozen-v releases only ×1.45–1.50 — the suppression is established early. RF-E1..E8; ≈22.6 GPU-h. IFF bar not cleared. | `paligemma1-pi0/research/2026-08-06_referee_result.md` (POST-CRITIC) · journal `2026-08-06_referee_journal.md` · spec `2026-08-06_referee_program_spec.md` |

**Registry rows this ledger did not cover** (surfaced 2026-08-03 by the Arm G consistency gate,
`infra/aws_pg/jobs/tessera_consistency.py` G2 — each has a `RESEARCH_INDEX.md` row and was invisible
here, which is exactly the drift the gate exists to catch):

| code | one line | why it belongs in the ledger |
|---|---|---|
| **GATE3** | frozen-backbone out-of-span side-adapter recovers no better than in-span/random across 2 severities → **NO WIN; cheap-backbone reuse DEAD** | a *practical* verdict, and a negative one — the kind most easily lost |
| **XGEN-FPERP** ✅ | cross-gen carrier structure is **generation-SHARED**; install-carrier out-of-span replicates on Gemma-1, ~6.5× attenuated; first dim-count-null test | the cross-generation leg of the carrier story |
| **invariant_core-TRIV** | the untouched subspace is **neither dead-weight nor most-used** — a layer-local, q/k-shared, moderately-low-σ residual band | the triviality control for the very subspace TESSERA Result 3 measures |
| **N5** · **N5c** | escalation chain: E2b geometry → N5c (`OUTSIDE_candidate_special` → GO N5a) → N5a function | the parent prereg + its geometry-only escalation |

## Master documents (start here)

- **Conceptual master** — [`paligemma2/research/2026-05-31_conceptual_lessons.md`](paligemma2/research/2026-05-31_conceptual_lessons.md):
  the measurement stack + the three disambiguation axes a bare "capability" needs (**level**,
  **budget** = manifest/latent, **interface** = task @ readout).
- **Dispositional program** — [spec](paligemma2/research/2026-06-09_dispositional_program_spec.md) +
  [journal](paligemma2/research/2026-06-09_dispositional_program_journal.md) (W16–W18 + SAV + SHARP, the §1 verdict grid).
- **Gemma-1 lineage index** — [`paligemma1-pi0/research/2026-06-07_gemma1_lineage_program.md`](paligemma1-pi0/research/2026-06-07_gemma1_lineage_program.md) (XGEN + VLAT).
- **Per-study status tables** — [`paligemma2/README.md`](paligemma2/README.md) · [`paligemma1-pi0/README.md`](paligemma1-pi0/README.md).

## Current frontier (next, not yet run)

The program located a boundary and built a gauge (representation overlap predicts latent relearnability).
**SAV-C (2026-06-24) BOUNDED that gauge:** adding 5 PG1 fine-tunes to fill the empty overlap gap, the gauge
**robustly separates regimes** (full-pool ρ=+0.711, ΔLOO-R²=+0.857, p=0.003 — replicates SAV-B at n=18) but
a usable **WITHIN-family resolution is not robustly demonstrated** (`H_between-regime-only`: overlap-only LOO
+0.614, Spearman p=0.054, fails the bootstrap-CI gate; rides on 3 single-seed gap-fillers, the near-task
cluster still saturated ρ=0.12). So the cheap gauge triages REGIMES, not siblings — the practical
fine-triage that would clear the bar is **not supported at this power**
([`paligemma1-pi0/research/2026-06-24_savc_result.md`](paligemma1-pi0/research/2026-06-24_savc_result.md)).
**LATMECH (2026-06-26) executed the mechanism question on the Gemma-2 single hop** — *what sets re-entry
cost when a deleted capability is re-learnable: content vs basin vs data?* A content-ablation × shrink-perturb
MDE on the sealed half (n=7453 × 3 seeds) returns **H_store by the §6 rule** (Δ=RF(emrand)−RF(content)
+0.85/+0.86/+0.93) **but a top-σ de-confound collapses the claim**: removing the top-σ principal directions
(no content gradient) reproduces the re-entry crater identically, while a **random σ-matched** removal (and
the low-σ tail, and a magnitude-matched basin perturbation) all RECOVER. So *re-learnability is scaffolded by
the top-σ PRINCIPAL subspace, not cloze-content specifically* (content↔top-σ overlap 0.35) — the energy-matched
null never controlled the σ-profile (W12 *energy≠function*). **Diagnostic, not predictive∧novel∧practical.**
([`paligemma2/research/2026-06-26_latent_mechanism_journal.md`](paligemma2/research/2026-06-26_latent_mechanism_journal.md) RESULT §.)

**RELAW (2026-06-27) closed the predictive-law track that LATMECH opened — DEFLATIONARY.** It asked the
program-bar question: does a cheap static weight read — **principal-subspace survival** R_prin (base→FT
top-σ overlap) — PREDICT measured re-learnability, and is the top-σ substrate a CAUSAL insulation lever?
**(Q2 predictive) H-probe:** across the banked SAV-18 fine-tune family, R_prin is a near-perfect monotone
image of weight-distance (**corr −0.987**) — it measures *how big the fine-tune was*, not re-learnability;
ΔLOO-R²(R_prin\|R_dist)=−1.05 (perm-p 0.95), no rank in {8..512} significant; the near-task family is
substrate-saturated; R_ovl shows only a one-point-driven, non-LOO-stable between-regime signal (SAV-C
replicated). **(Q1 mechanism) top-σ SUFFICIENCY** (Arm-1, 3 seeds, σ-rank-matched): content ablation ≈
the same-rank top-σ ablation (both floor re-entry) ⇒ content-specificity is *not necessary* and is
unobservable (floor-limited) — the corrected claim is *top-σ removal is sufficient*, not "generic". **(Q3
practical) INSULATION-NULL** (Arm-3): protecting the top-σ subspace during fine-tuning does not preserve
re-entry (off−standard/anti CIs bracket 0) — because re-entry is robust to gradient *perturbation* of the
scaffold and fragile only to its *ablation* (the LATMECH crater). **A clean negative + a perturbation-vs-
removal refinement; the cheap reuse-triage and the insulation recipe both fail.** Critic-audited (the
genericity over-claim was caught and scoped). ([`paligemma2/research/2026-06-27_relearnability_law_journal.md`](paligemma2/research/2026-06-27_relearnability_law_journal.md) RESULT §.)

**TRAINSCAFFOLD (2026-06-28) corrected what the LATMECH crater MEANS — DIAGNOSTIC.** LATMECH/RELAW had
called the top-σ subspace a "re-learnability scaffold" (ablating it craters MMLU *re-entry* to floor; an
energy/σ-matched-random removal recovers). The successor asked whether that crater is *re-acquisition-
specific* or a general lobotomy. The pre-registered novel-task plasticity arm proved **non-identifiable at
2B** (a frozen-backbone adapter memorizes regardless of substrate — dead-backbone R train-loss→0.37; cross-
rendering generalization infeasible, B floors at 0.27; the full-FT severance instrument failed its own
positive control, non-ablated RF≈0.14) — the learning mechanism's capacity confounds the read, so the
pre-registered instrument-validity gates correctly fired **INSTRUMENT-NULL/ABORT**. The clean answer came
from the **eval-only collateral**: in-distribution recognition on **untouched** MMLU subjects (4-way cloze,
chance≈25) collapses to **chance under top-σ ablation (24.1%)** but stays above under the matched-energy
random removal (**emrand 30.7%**, deleted 35.1, healthy 43.0) — a top-σ-direction-specific break of the
**general forward pass**, not a re-acquisition-specific scaffold. So the LATMECH re-entry crater is largely
a broken-model side effect (graded, not binary). **Methodological takeaway:** "can-it-still-learn" probes
are not identifiable when the learner (adapter) can memorize independent of the substrate; eval-only
collateral is the clean route. Critic-audited (a ppl/OOD over-reach and an unmeasured specificity control
were caught and folded). ([`paligemma2/research/2026-06-28_trainability_scaffold_journal.md`](paligemma2/research/2026-06-28_trainability_scaffold_journal.md) RESULT §.)

**LATLOC (2026-06-29) located the Gemma-2 deletion CAUSALLY — a NOVEL mid-stack functional locus.** Where
LATMECH/RELAW/TRAINSCAFFOLD characterized the deletion by *weight-space statistics*, LATLOC localized it
*forward* by cross-model residual patching (intact→deleted, depth-resolved; item-specific
**ΔRF(L) = RF(correct-donor) − RF(wrong-donor)** at matched depth, 5-seed null, stable-onset adjudicator).
Pre-registered (blind) prediction: a late/trivial readout-collapse onset. **Confirmed on the sealed half:
a MID-STACK locus L16/26** (ΔRF 0.365, CI-lower **0.331 > δ=0.20**) — the surprising/novel branch, not the
predicted late one. The corruption it installs is **generic + saturating** (any deleted residual at L16 →
chance; corrupt-patch FLOOR), **collapses the MCQ readout while CONTENT is retained** (Arm-4 cloze
RF 0.57 vs MCQ RF≈0), is **NOT weight-exploitable** (Arm-2 localized weight-restore null, RF 0.008 ≤
random 0.053), and the **latent (PG2 mid) vs erased (π0 final-trivial) distinction holds** (Arm-3,
by-analogy, firewall labels only). Clears **predictive ∧ novel**; the **practical leg is a null**
(weight-restore). The full §6 H_localized verdict is **NOT formally declared** — its corrupt-patch
directionality leg saturated (floor effect; frozen rule not swapped). Mechanism: *generic mid-stack
corruption + item-specific recovery* — "measure is not the mechanism," sharpened (ΔW distributed, function
localizes). ([`paligemma2/research/2026-06-28_latent_locus_result.md`](paligemma2/research/2026-06-28_latent_locus_result.md) · figs `paligemma2/research/figs/latloc_F{1,3,4,7}_*`.)

**LATABLATE (2026-06-29) tested whether the LATLOC L16 deletion is a LOW-RANK REMOVABLE direction — it is
NOT (clean H_distributed).** Pre-registered (frozen `5cc4272`): estimate V_k = top-k SVD of (deleted−intact)
L16 last-token residuals; ablate span(V_k) from the *deleted* forward via a fixed rank-k projector
(input-independent, no intact model, no retraining; fp32 — audit B2); sweep k∈{0,1,2,4,8,16,32};
**RF(k) = (acc_ablate−floor)/(intact−floor)** vs equal-k random-direction null (artifact gate) + shuffle +
energy-matched nulls; V banked on discovery, **loaded** on confirmation (audit B1). **Result:** the
(deleted−intact) difference is a near-**rank-1 constant shift** (top-1 singular energy **0.782**, mean-diff
direction = top SVD direction at |cos|=**1.000**), **yet projecting it out at ANY k≤32 recovers ~nothing** —
discovery max RF **0.031 @ k=2**, never beating random by δ=0.20, never clearing τ=0.50 → **k\*=None**;
**sealed-half confirmation RF(k=2) = −0.002, CI [−0.016, +0.012]** → **verdict_H_lowrank=False**. The
projector is **content-safe** (cloze 0.340→0.334, retained) — readout-targeted but non-restorative. **Novel
dissociation: low-rank-in-difference-geometry ≠ removable** — the disabling shift is entangled with the MCQ
readout signal, so subtraction removes signal too (only *replacement* — the LATLOC intact patch — restores).
Clears **predictive ∧ novel**; **practical = NULL** (no cheap fixed-projector fix; the leg LATLOC left open
stays open). A clean full result that closes the "single removable direction" hypothesis.
([`paligemma2/research/2026-06-29_latloc_ablate_result.md`](paligemma2/research/2026-06-29_latloc_ablate_result.md)
· figs `paligemma2/research/figs/latablate_F{1,2,3,4}_*` · runs `results/latablate_{disc,confirm}`.)

**FLENS (2026-06-30) put the LINEAR LENS ITSELF on trial — does swapping to the network's OWN (SAE feature)
basis reveal the L16 deletion as structured where every LINEAR instrument saw nothing? NO (H_irreducible,
OOD-bounded).** Pre-registered (frozen `f5504b2`), the MDE patches the top-K (intact−deleted)-differing Gemma
Scope SAE features to their intact per-item values at L16 and sweeps RF(K) on blank-image MMLU-MCQ, vs TWO
linear basis controls — raw AND a massive-activation-robust **whitened** SVD-component patch (the lens claim
gated by a paired-bootstrap CI of RF_feature−RF_svd > δ_lens=0.20, after a pre-freeze audit caught the bare
point-compare as a favorite-hypothesis). **Result (sealed n=7453, K=64):** RF 0.028 CI[−0.004,0.060] (no
restoration); even K=full restores nothing (ceiling 0.010); the feature patch beats both SVD controls by only
~0.04 (CI-lo ~0.012, **~15× below δ_lens**) → **verdict_H_sparse=False**, every grid cell matching the blind
prediction committed pre-confirmation. The functional lens localizes the deletion **no better than the linear
lens** — reinforcing, not breaking, the *instruments-blind → irreducible* leg. **Bounded by a VERIFIED
limitation:** the text-trained Gemma Scope SAE is OOD on the PaliGemma2 blank-image multimodal forward
(in-dist text L16 EV **+0.55** → multimodal EV<0, yet cosine 0.90 and the MCQ readout survives a round-trip),
so the null is ambiguous (genuinely un-localizable vs invisible-to-this-lens). The transferable banked finding
is **methodological** (Gemma Scope SAEs need a behavior/cosine gate, not variance-EV, on multimodal Gemma-2
derivatives); plus descriptors (positive control fires −0.149; fine-tuning lowers L16 feature activation L0
70→49; 64.5% of top differing features suppressed). Open remnant: a **forward-native** functional lens (a SAE
trained on the PG2/π0 residual) would disambiguate.
([`paligemma2/research/2026-06-29_functional_lens_result.md`](paligemma2/research/2026-06-29_functional_lens_result.md)
· figs `paligemma2/research/figs/flens_F{1,2,3,4}_*` · runs `results/flens_{disc2,confirm3}`.)

**RMASK (2026-07-01) asked the question the whole LATLOC→LATABLATE→FLENS thread left open — is the "deletion"
a READOUT MASK of preserved computation, or a genuine LOSS? — by reading the DELETED residual ALONE (every
prior study probed the deleted−intact *difference*). H_loss.** Pre-registered (frozen `2095c0d`), the MDE
fits a frozen L2-multinomial-logistic probe to predict the gold MMLU answer (4-way, chance 0.25) from the
deleted model's last-token residual, and judges it against an **identification triangle** that makes no
outcome instrument-ambiguous: an intact CEILING (+ a fail-fast preflight that must decode a known-present
signal), an early L_e=4 surface FLOOR, and a shuffled-label NULL. **Result (sealed n=7453):** the deleted
probe is **flat at chance at all 7 depths** (L2..L25 = 0.259..0.266, max 0.282) while the intact probe
**builds with depth** to 0.438@L20 (≈ the intact model's own MCQ 0.449 → the instrument reads ~all available
linear signal; the preflight pivoted the headline L16→L20 because intact-L16 CV 0.313 < chance+δ). Computation
gap **−0.00** [−0.014,0.013] (deleted sits AT the surface floor), ceiling gap **0.173** [0.159,0.188],
shuffled null 0.253 — the H_loss signature, holding at L16 too. **H_mask is falsified**: the gold answer is
not linearly present in the deleted residual for a frozen probe to recover (the masking-gap whisper of +0.033
is the deleted-MCQ sitting *below* chance, not preserved computation; the deleted probe stays at chance for
every train size 25→all). This **revises the banked "content preserved" model** → content-recognition
survives (LATLOC cloze +57%, a different readout) but **MCQ answer-selection is not linearly present by
mid-to-late stack** — exactly the pre-specified H_loss revision. LATLOC's restoration *injected* the intact
residual (ΔRF 0.365); it did not read the answer from the deleted residual, which carries none linearly.
**Scope (load-bearing):** this is *linear-readout absence at the readout position*, NOT information-theoretic
loss — a non-linear / other-position readout or sample-efficient re-learning could still recover it
(consistent-with the unlearning-recoverability line, arXiv:2410.08827). Clears **predictive ∧ novel**;
**practical = NULL** (the frozen-linear-probe reuse path is closed). This **closes the removability/presence
thread**; the live next question is the content-vs-selection dissociation (does cloze use a later /
answer-conditioned pathway; the layer-resolved death of MCQ selection).
([`paligemma2/research/2026-07-01_readout_mask_result.md`](paligemma2/research/2026-07-01_readout_mask_result.md)
· figs `paligemma2/research/figs/rmask_F{1,2,3,4}_*` · run `results/rmask`.)

Still open: **CONSUME** — a controlled *re-pricing law*: fine-tune `pt_224` factorially
(action co-training / shuffled-action / magnitude-matched VLM / KI stop-gradient), checkpoint, and
measure how re-acquisition cost grows with adaptation — dissolving the task×modality×magnitude×recipe
confound that SAV could only observe correlationally. Immediate prerequisite: a ~3 GPU-h **rank-floor
finder** (r32/r16/r8 at scale-1) to decide whether CONSUME's relearning probe needs a rank axis at
all. (The σ-profile-matched LATMECH re-do is **DONE** — RELAW Arm-1 above: content ≈ top-σ, top-σ
*sufficiency*.) Deferred: the π **Tier-2 function arm** (N5a matched-budget robot FT); Q5; P3 third 10B seed.

**GAUGE (2026-07-05) asked whether the residual labels are the OBJECT or the INSTRUMENTS — the object,
over the covered scope.** The program's biggest surprises ("distributed", "full-rank", "entangled",
"no-predictor-beyond-‖ΔW‖", "holistic") are all *negative shapes* minted by instruments coherent with
one basis/invariance family. GAUGE re-measured the 24-FT PG1 ΔW family (Gemma-1, attention scope) with
six probes carrying LARGER invariance groups. Every one came back null-or-known: P1 no basis-hidden
sparsity in an *incoherent* basis (random-K + entry flat; a real shared component exists but is the
energy-coherent one invariant_core already sees, confirmed out-of-sample by a sealed leakage test),
P2 no architecture-gauge component (γ=0), P3 the spectra are *not* an MP noise-pile (non-MP; top
subspaces reproducible = the same shared component), P4 tree-like only as a *star* around that
component, P5 the correctly-typed function-space rulers give *no LOO-stable* reachability predictor
(the RELAW deflation deepens in both spaces), P6 edit-fragility is *direction*-specific but *not*
locality-specific (QEC frame pruned). **Program tally = 0 structures hidden from the current
instruments ⇒ H_intrinsic over the covered scope**: the distributed/full-rank reading is a property of
the object across {incoherence, entry, architecture-gauge, RMT bulk/outlier, ultrametric geometry,
function-space divergence, edit-locality}, upgrading "our tools saw nothing" to "tools with these
seven invariance groups see nothing hidden." Diagnostic/explore-arm (not asserted at the bar); it
de-funds weight-space basis-hunting and keeps function-space/replacement interventions as the
frontier. `paligemma1-pi0/research/2026-07-05_gauge_results.md` · spec+journal `2026-07-04_gauge_*`.

**COMWRITE (2026-07-06) named what the common write carries — and corrected GAUGE's star reading.**
GAUGE proved every PG1 fine-tune writes into a shared ΔW component; COMWRITE defined it once
(`U_wr(L,t;k)` = top-k of the residual-facing consensus Gram, LOO discipline, the o/down output-side
variant new) and adjudicated its identity causally. Anatomy: the commons exists at all 126 decoder
matrices beyond a matched Haar band, is HIGH-dimensional (sealed out-of-sample capture still growing at
k*=128, 4.6x chance) — and **GAUGE-P4's "tree-like only as a star around the shared component" is
CORRECTED: removing the commons (LOO, per FT) leaves the family exactly as tree-like (CCC 0.902 vs
0.895, both beyond both nulls) — the hierarchy lives OUTSIDE the commons** (new exploratory object).
Origin: geometry-funneled-not-determined, and the funnel predates VL alignment (overlap identical for
W_PG1 and raw gemma-2b). The pi0 robot hop RIDES the commons above chance at every matrix type while
avoiding the conserved core U_unt (ENDOW-J3) — the anatomy's two-sided row. Identity (four-cell LOO
surgery, sealed + BH): per-donor and donor-GRADED — vqav2 H_damage_carrier CONFIRMED (the shared part
carries 69% of the fine-tune's LM-ppl damage and 80% of its task gain; base+residual keeps 58% of the
task at 9% of the damage — separable, exactly where damage exists), cococap H_shared_skill CONFIRMED
(shared ≈ the FT itself + cross-task gains; predicted-by Damirchi 2512.22511 per the lit gate), textvqa
H_mixed on sealed; NO family label (1-1-1 under the frozen ≥2 rule). Location: the damage concentrates
in the MLP-commons (attn/v-o commons nearly damage-free); removing just the MLP-commons keeps 94% of
the gain at a sixth of the damage (disc-only). The write-channel arm (constrained training into U_wr)
returned INSTRUMENT-NULL (the full-weight MMLU probe has no dynamic range on PG1; frozen pivot, arm
stopped). Blind grid: 2 hits / 4 halves / 4 misses / 1 null — every miss toward MORE structure and MORE
separability than predicted. Practical flag (not asserted): subtract-the-(MLP-)commons as a
fine-tune-without-forgetting candidate -> confirmatory successor.
`paligemma1-pi0/research/2026-07-06_comwrite_result.md` · spec/journal `2026-07-05_comwrite_*`.

**GRAIN (2026-07-09) asked whether "distributed / no compact handle" is a property of the reads or of
the GRAIN we measured at — and the answer stopped one gate earlier than the question.** GAUGE's coverage
certificate had a named hole: every sparsity scan is blind to group/block sparsity by construction, so a
concept that is a dense low-dim block, sparsely active, reads "distributed" to every instrument we had
run. GRAIN built the missing instrument — the program's first in-house featurizer, a block-sparse TopK
dictionary trained on PG1's own multimodal residual stream (m=1 reduces bit-for-bit to the house
BatchTopK SAE; 17/17 weight-free equivalence suite), grain m the single moved variable at matched active
rank. The instrument trains beautifully (FVU 0.014–0.093, cosine 0.95–0.99 at both sites — the FLENS
lesson confirmed: the OOD failure was training-distribution, not impossibility) **and then fails its own
behavioral faithfulness gates in a structured, site- and stream-dependent way**: at L0 (the sealed
S_action locus) block-grain splices damage VQA monotonically in m (−0.075→−0.233 vs a ±0.02
energy-matched band) while 1-D grain is benign; at L14 BOTH grains collapse the TEXT stream (splice
Δppl +16…+42 vs em +3–6) while staying VL-adequate. So the confirmatory block-grain adjudication of the
distributed verdicts is **UNRUN — the grain escape is neither confirmed nor closed**, but it is now
bounded: the natural constructive instrument for it fails its faithfulness precondition at this
budget/mix, and we know exactly where (block grain at the embedding layer; the text stream at
mid-stack). Two labeled instrument corrections were part of the result (the v1 splice-ppl gate was
unpassable by ANY equal-energy perturbation — the em-calibrated T3-v2 re-freeze was frozen blind and
its prediction landed). Descriptive residue for a cheap cached-bank successor: 40 grain-1 latents carry
≥ the full k=128 read-span ablation effect at L0 (no null yet), and the two independent S_action draws
agree on their top-8 aligned latents at Jaccard 0.6 against a permutation null of ~0 while agreeing only
0.55 at subspace grain — the first constructive hint that family-valuedness is partly coordinate
ambiguity inside shared structure (P7's direction, unadjudicated). Blind grid: 0 hits / 3 misses /
1 partial / 6 UNRUN. ~2.5 GPU-h.
`paligemma1-pi0/research/2026-07-09_grain_result.md` · spec/journal `2026-07-08_grain_*` ·
figures `paligemma1-pi0/research/figs/grain_F_*.png`.

**REGRAIN (2026-07-09) finished what GRAIN started, and the answer is a clean negative with a
mechanism — plus three instrument results that bound the program's own past methods.** Before writing
code it re-read GRAIN's *artifacts* (not its prose) and found six load-bearing claims in its own draft
spec that did not survive; all six became pre-freeze amendments, and a seventh came from auditing
REGRAIN's adjudicators mid-flight. **The MDE** — a sealed, nulled adjudication of the "compact handle"
lead on the sealed L0 read — returned **`H_no-atom-handle`**. B\* (25 dictionary atoms) beat
matched-count random-atom unions decisively (+0.28 uniform, +0.25 usage-matched, BH p = 0.0007) and beat
the read's *own* top-25 eigendirections by 3.5×; the verdict flipped on a single clause, `em_reproduces`,
**and that clause is broken**: energy-matching B\*'s 25 % residual-energy removal costs rank 512, which
returns RF exactly 0.0000 (a dead model), and the inequality cannot tell "the control reproduced B\*"
from "the control obliterated the network". The verdict of record stands — *no post-unblind rule swap* —
and the control the situation called for was then run on the discovery half: **union-energy-matched**
rank-25 random atom unions reach effect 0.358 against B\*'s 0.326. **B\*'s causal effect is an energy
effect.** At the embedding site the damage depends on *how much* residual energy you remove, not *which*
directions; the alignment ranking and causal screening that produced B\* bought nothing. So
`H_no-atom-handle` is right, and it was right for the wrong reason — both facts are in the record.
GRAIN's descriptive residue is thereby explained rather than merely un-reproduced: "40 latents carry the
read" was "40 high-energy latents carry a quarter of the residual's energy", and its "atoms agree,
subspaces disagree" dissociation dissolves once the two agreements are put on a common scale (Arm D, 5
disjoint draws, canonicity-matched surrogate null: **`H_subspace-explains`**). On the instrument side,
**H_sign-fix is refuted** — signed codes destroy splice faithfulness rather than restoring it (69× worse
Δppl at m=1 on identical data) — and the **distortion frontier**, measured on the *live forward* rather
than the paper's frozen probe, shows that at matched reconstruction fidelity the corruption's *geometry*
changes behavioural cost by orders of magnitude (Gaussian at R²=0.944 → +0.45 ppl; a rank-512 removal at
R²=0.723 → +33,090). **R² is not a scalar property of a forward and cannot rank featurizers** — which is
exactly the axis the BSF paper uses to place them, and the sharpest statement of why a forward-splice
behavioural gate is a necessary new criterion for this class. Two of GRAIN's own conclusions fall with the
corrected instrument: at block dimension b=4 the **Grassmannian** BSF damages VQA by −0.020 against the
rectified block-TopK's −0.180, and the best ΔVQA of all eight configs (−0.0017) belongs to a *block*
featurizer — so **"the block class is VQA-unfaithful at L0, monotone in m" was a property of GRAIN's
rectified batch-TopK instrument, not of block grain, and GAUGE's block-sparsity hole stays open.** What
remains is the *text* stream, now at L0 as well as L14. The paper's **MDL claim reproduces** on a
multimodal LM (block structure shortens the description monotonically, 1502.6 → 825.3 bits/token, by the
support term collapsing 845 → 209) though its *interior* optimum b∈[2,4] does not transfer. **Four
transferable methods results** fall out: the energy-matched random-*subspace* null is invalid for
low-rank, high-energy objects (it saturates — bounding CTRLIFACE/ENDOW/GRAIN uses of it); matching an atom
set's per-atom energy *marginal* is not matching its *union's* energy (B\*'s atoms are correlated, E/Σe =
1.139); the v2 em-calibrated splice gate's verdict rides its band's seed variance; and **that same gate
rewards a worse reconstruction** — the config with the lowest Δppl (+2.31) *fails* the ppl leg while one
with 5× the Δppl (+11.58) *passes*, because each band is energy-matched to its own error and the band's
yardstick (low-rank removal) is the most ppl-damaging geometry there is. REGRAIN also falsified its own
prediction from the paper's cone argument: with a **learned** `b_dec`, a rectified featurizer holds a
planted circle in one block, so the cone restriction is not what binds this instrument. Its own frozen
`H_tiling` rule failed too (stable rank 8.5693 > 8), and the low-dimensionality that survives is
confounded by the energy result — a count-matched Haar band cannot separate "tiled manifold" from
"dominant principal directions".
`paligemma1-pi0/research/2026-07-09_regrain_result.md` · spec/journal `2026-07-09_regrain_{spec,journal}.md`.

**The conserved primitive — named (2026-06-19, `conserved-core`).** invariant_core-FUNC found a q/k input
subspace `U_unt` that all 24 PG1 fine-tunes route around and that is load-bearing (+49 ppl). conserved-core
asked *what it computes*: ablating `U_unt` (vs an **energy-matched null** that removes the same activation
energy and costs +260 ppl) **craters position-decodability (corr 0.93→0.10 vs 0.80)** and uniquely collapses
attention onto the BOS sink — an **energy-controlled double-dissociation** ⇒ `U_unt` **preferentially carries
position / addressing**. The frozen verdict is `H_generic` (a strict-monotone false-negative — position
saturates by k=32). Honest scope: the position-vs-copy label is under-determined (the posq synthetic was
waived; the copy task leans induction), pos+sink are co-located-not-unified, and the finding is
**DIAGNOSTIC-ONLY** — no transfer win was demonstrated. Companion (`conserved-core` Tier 2): the
deployed-policy content erasure is **UNIFORM** across the 57 MMLU subjects (not structured by a
physical-vs-abstract proxy).

**Follow-up (a) DONE — the pos↔sink ordering, `sink-order` (2026-06-24).** The "co-located not unified"
caveat is resolved by reframe: inducing a BOS sink with `U_unt` **intact** craters residual
position-decodability (reproducing 94% of the ablation crater, monotone in induced mass), **but** a
**non-BOS** concentration craters it just as well, and suppressing the natural sink under ablation does not
recover it → frozen verdict **`H_generic`: it is attention CONCENTRATION (collapse onto any single token),
not the BOS sink specifically, that destroys position-decodability** — *falsifying* "the conserved
primitive's position-carrying = the attention sink"; the sink is a **non-exclusive, non-necessary**
concomitant of broken addressing (critic SOUND-WITH-CAVEATS; the matched-mass *ranking* is confounded by a
natural-vs-forced attractor asymmetry, and the "direct loss" reading is an inference, not a clean
demonstration). DIAGNOSTIC-ONLY. Still open: (b) the **practical arm** — does freezing/transplanting `U_unt`
during a fine-tune speed re-acquisition of a position task past a matched-random null (the leg that would
clear the program bar)? — though `sink-order` weakens its motivation (the position-carrying is in the q/k
geometry, and forgetting-locus already found q/k-protection unmotivated for general ppl).
[`paligemma1-pi0/research/2026-06-24_sink_order_result.md`](paligemma1-pi0/research/2026-06-24_sink_order_result.md).

## Common discipline (inherited from `paligemma2/research/2026-05-26_paligemma_before_after_interp_spec.md`)

- **Epistemics first.** No favorite hypotheses; verify load-bearing claims from artifacts not
  narratives; explore widely but claim only at the **predictive ∧ novel ∧ practical** bar; spend a
  slice of every budget on the high-leverage question that might return nothing. Full creed:
  [`../../CLAUDE.md`](../../CLAUDE.md) "Epistemics".
- **Strong inference.** Pre-register hypotheses + falsification table; report whichever way the
  result lands (no spin).
- **Control trinity.** Positive control + null/seed-diff + identity null. Effect sizes vs the
  null floors, never vs zero.
- **Discovery↔confirmation firewall.** A sha1-bucketed held-out half is used as the sealed
  confirmation set; cross-checks run there, not in-sample.
- **Provenance.** Every number reported with a freeze tag + commit SHA + UTC timestamp.
- **No SAE-as-oracle.** Frozen pre-trained SAEs (e.g. Gemma Scope) are LENSES, not adjudicators —
  any structurally-new feature is invisible to a frozen text-SAE. The thread therefore TRAINS
  its own instruments (Delta-Crosscoder, Diff-SAE) when the question is "new vs re-weighted".

### BISPEC — the susceptibility surface has three axes, and the biggest one was a mean shift (2026-07-10)

REGRAIN's frontier proved that behavioural cost is not a function of perturbation size. BISPEC asked
what it *is* a function of, proposing two coordinates: where in feature space the perturbation's power
sits, and whether it is coherent or independent across token positions. The program measured that
surface and adjudicated the two leads inside it. It found **three** coordinates, and it found that the
two it started with are not independent.

**The confirmatory result is narrow and it is clean.** On the sealed half, touched once, exactly one
cell clears: removing *one shared random subspace* at every position costs **+7.60 ppl** more than
removing an *independent subspace per token* at matched rank and per-token energy (CI-lo +5.28,
BH p = 1.2e−10). A ratio of about two. That cell is the one coherent arm that induces **no mean
shift**.

The effect that looked like the headline — coherent Gaussian noise costing **174×** the ppl of iid
noise at matched fidelity — **does not survive its own confidence interval**, on either half. Its
three draws, at identical per-token energy, give Δppl of 2624, 24 and 52. That 110× spread is not
noise: attention pooling, the mechanism the spec assigned, is *direction-blind* and predicts no spread
at all, and with the **measured** `n_eff = 3.93` it must saturate once the coherence group exceeds ~4
positions. The sweep climbs another 137.7× past that point. What scales that way is the **stream mean
shift** a shared additive draw induces, whose norm grows like √g without bound. So the "sequence axis"
is, in its loud part, a statement about the feature axis.

**And then the same mechanism was refuted where it was expected to win.** Arm A reproduced REGRAIN
R18's asymmetric direction exactly (σ₁ = 9.4337, +3σ vector norm 28.30, ΔVQA −0.4958) and tested it
against a gain-matched null — a pure per-token rescale carrying no direction information at all, the
author's own favoured explanation, given the first chance to win by design. It reproduces **0.4 %** of
the collapse. R18's direction is nearly orthogonal to the residual covariance's top eigendirection
(`|cos| = 0.1273`). Two mechanisms, two directions; the program was one measurement away from
unifying them wrongly.

Three instrument results transfer beyond this study. The **chordal Grassmann diameter cannot
adjudicate energy-matched subspace nulls** — it saturates at √k in high ambient dimension, reading
0.9962 where the energy-weighted metric reads 0.8864; the adjudicating object is the alignment of the
removed-energy operators. Measured that way, **REGRAIN R1b's energy law survives its own kill-test**:
at its operating point the level set is genuinely fat, so "direction-free at matched energy" was not a
keyhole artifact. It gains a precise domain: the law holds *within* a level set and fails *across*
them — deleting the single direction carrying 70.2 % of the trace costs 7× less perplexity than
deleting the 575 directions carrying 14.8 %. And the dispersion of any energy-matched rank-k null is a
function of `E/E_max(k)` alone *within a site* (spread ÷ range = 0.063 across a 32× rank span), so one
cheap calibration curve tells a future study, with **zero forwards**, whether its null has room to
falsify anything. That law's elegant site-free form was pre-registered with a kill condition and hit
it.

Arm W closes the triangle with two references instead of one. Against the parameter-free lazy-training
curve, the consensus write over 24 fine-tunes puts **0.0027** of its energy on the direction carrying
63 % of the input variance — lazy training is refuted on real fine-tunes. But bands 2–4 hold 2037 of
2048 dimensions, so a random ΔW puts ~99.5 % of its energy there too; measured against *that*
reference, the write is **enriched 4.5–251×** on the data's top band. Both are true, and the arm
shipped with only the first: fine-tuning writes toward the data's principal axes, and two orders of
magnitude less than theory demands.

**The uncomfortable finding is about the program, not the model.** Eight rules here could not fail or
could not mean what they said, and **five were written by this study**: a diameter that saturates at
√k; a "both frozen levels" clause whose levels were filed under different keys; a matched-null
threshold that was one-sided and unbounded above, so a null that annihilated the model (Δppl = 1e120,
every random control at VQA = 0) "reproduced the collapse"; a routing branch whose enabling
measurement was never taken; a positive-control anchor that compared a one-layer ablation to an
all-layer constant — *the very cross-object error the amendment beside it had just diagnosed*; and a
write profile with no random-ΔW reference. Four share one shape, **a floor with no ceiling**; two
share another, **a comparison across objects**. Both were named in this program's charter by REGRAIN,
three studies earlier.

The lesson is not that one must be more careful. It is that **the rule's shape decides whether care is
possible**: a threshold with no ceiling will eventually be satisfied by an instrument that has stopped
measuring, and a constant lifted from another study's table will eventually be compared to something
it never described. Every adjudicator now voids on saturation, over-shoot and dead controls; every
matched null ships beside the realized coordinate that proves it matched; the weight-free dry-run
(57/57) replays each event. Eight of twelve resolved blind predictions are misses, including the
program's own headline — and the one prediction the gate was supposed to make trivially, that the
positive control would re-detect, was right about the control and wrong about the gate.

### ATLAS — the symmetries verify, the metric they imply doesn't predict, energy does (2026-07-11)

BISPEC left a surface sampled cell by cell; ATLAS wrote the object down and made it stake sealed
predictions. The theory block registered three exact invariances and five hypotheses-to-kill; the
model family ran from an energy-only spline (M0) to a gauge-quotient banded metric (M2) plus a
boundary term (M3), all frozen — parameters and per-cell numeric predictions — before a single
sealed forward. Thirty never-run cells were then chosen *to maximize M2−M0 disagreement*.

**The incumbent won on adversarial ground.** On the 20 valid sealed cells the energy model ranks
damage at ρ_S = 0.695 while the gauge model reads 0.179 (Δρ = −0.517, CI [−0.994, −0.090]) —
`H_energy-sufficient`, the strongest form of REGRAIN R1b's law ever measured. The loss mechanism
is the finding: the gauge model carried band-1's banked full-band catastrophe onto the band's
interior sub-bands, and the interior does almost nothing — **band sensitivity does not distribute
over a band's energy shells**. Whatever carries it is direction-structure finer than any
energy-shell refinement — the same unnamed carrier as Arm K's 110× coherent-draw spread, which
ATLAS also showed is NOT the R18 boundary direction (all nine banked draws sit at
⟨δ̄,v₁⟩₊ = 0) and NOT the dormant-gate reservoir (450 strictly-dormant gates at L0, 125 flipped
by the traversal, capping them recovers 10.7 % of the collapse with an exact identity control).

The symmetries themselves are real and now live-verified: radial-outward injection is inert at
every amplitude (with a new sign-asymmetric boundary — inward motion past a token's norm inverts
the token, Δppl ~1e165); a coherent post-RoPE key shift, injected exactly as the counter-rotated
pre-RoPE vector, moves nothing. And the transport connection they imply is the study's tool win:
**conjugating an ablation through the RMSNorm Jacobian closes 95.4 % of the V1r identity gap**
(0.355 → 0.016) at 1/800th the ppl collateral — every cross-site subspace move in this lineage
now has a licensed carry. Two more scoping results: the coherence transport factor is neither
√n_eff nor a site constant (it vanishes outright at L14, ratio 0.981, while staying
pooling-ordered within L0), and mid-stack level-set dispersion curves are site-stable (L8 equals
L14 to 0.014 despite different spectra — the max-ent ensemble misses by 0.30 where the constant
site-average lands at 0.03; whatever explains the stability is a new invariant candidate). The
write law's premise verified while the law died: the data's top mode is gradient-starved
(ρ₁ ≤ 2·10⁻³ everywhere, as derived), yet λρ predicts the banked write profile no better than λ.
A9's mechanism got assigned by the curiosity slice: fine-grained error–token dependence, not
lattice landing. Eight of fourteen registered predictions missed; as in BISPEC, the misses carry
the program. Result `2026-07-11_atlas_result.md` · journal E0–E14 (critic pass
PASS-WITH-CORRECTIONS, headline recomputed exactly from the artifact).

### SPECTER — the operator itself: it predicts where energy is blind, its spikes are real and new, and the extremes belong to the boundary (2026-07-12)

Every study since GRAIN probed the susceptibility form one behavioural cell at a time; SPECTER
computed it directly — matrix-free Fisher/GGN at residual sites L0/L8/L14, resolved by sequence
mode (dc/sin1/sin4/white) and readout, Lanczos top-64 with split-half + held-out spike
discipline — and made the measurement face a sealed rematch. **The sealed headline (one
exposure, fresh `specter|` half, 20 adversarially-selected never-run cells): the measured
operator PREDICTS — Δρ = +0.649 CI [+0.341, +0.802], ρ_M4 = 0.649 (p = 0.0013) vs ρ_M0 = 0.000
— on exactly the cells where the energy law's frozen link is CONSTANT, i.e. energy carries zero
rank information (ppl leg; vqa lands `H_neither`, its operator being item-conditional with no
stable average spikes at all).** M4 has zero fitted directions: every directional claim is a
measurement (band traces, channel censuses, the 0.196 radial skip-share, the 2.3e-5-verified
key-gauge kernel). Around that win, the quadratic account is bounded on every other frozen
read: u_dc — a real, stable, causally-validated spike — does NOT carry the banked 110×
coherent-draw spread (τ ≤ 0.20; the MDE killing the author's favourite); the S3 band reversal
is wholly non-quadratic (0.56 vs the required 30×); the coherence dial over-predicts at both
sites; r_quad ≈ 0 along spikes (behavioural damage runs 0.5×–400× the quadratic predictions,
spike-dependent); and constrained ascent CONSTRUCTS the boundary — witness directions at
matched per-token energy doing 7×10²–9×10³ × Bingham-typical damage (banked). The naming
yield: L0's spikes identify with NOTHING the lineage has named (new structure; eigvec bank
shipped); L14's spikes are **band-1 objects** (3.0–4.5× Haar overlap with Σ's second energy
shell); L8 has no stable spikes at all — spikes live at the stack's ends; susceptibility
scales as a common sublinear power of data variance (F̄ ≈ Σ^0.75 at all three sites, CIs
overlapping); and CORE⟂SPIKE lands `H_core-generic` — the conserved core is only weakly
stiffness-enriched (q̄ 0.601 vs band [0.459, 0.541]) while **fine-tuning's consensus WRITE
subspaces are strongly stiff (q̄ 0.75–0.80)** — curvature does not explain conservation, and
K-FAC's independence approximation fails outright here (ρ = 0.103; de-scoped as
pre-specified). Instrument results banked for every successor: the bf16 KL-differencing floor
(certify wiring at fp32), obliteration-as-measurement (mean-NLL readout),
guard-clean link corpora, ρ(constant) := 0, the exact-p=0 BH boundary. 6 of 14 registered
predictions hit; the misses carry the mechanism story, as usual. Spec
`2026-07-11_specter_spec.md` (frozen @ 90dfba4, tags `specter-freeze-*-2026-07-12`) · journal
`2026-07-11_specter_journal.md` (E1–E14, critic fold E14) · result
`2026-07-12_specter_result.md` · code `infra/pg/specter_core.py` + `infra/aws_pg/jobs/specter_*`
· D-suite 21/21 · banks `results/specter_{gate0,o,o_l8l14,c,k,s,h,m_fit,m_sealed,m_unblind,b,figures}`
(operator/library/witness banks content-hashed) · ≈ 9.3 realized single-GPU-hours.

### CARRY — the write's function rides its stiff directions, which are energy-light; plus the literature-anchored controls (2026-07-13)

SPECTER measured that fine-tuning writes into stiff (high-curvature) directions and left open
whether that stiff concentration IS the adaptation or its exhaust. CARRY splits each of the 24
banked PG1 writes into its stiff (top 679/2048 eigvectors of the L0/dc/ppl operator, 50% of the
curvature trace) and flat (1369-dim complement) components, installs each alone through the
COMWRITE swap-shell, and lets the task gains say which carries. The sealed verdict is H_partial —
Δcarry = +0.113 [+0.086, +0.161] — but the finding underneath is unanimous: on all 12 scoring
fine-tunes the **stiff** component recovers MORE gain than a matched-rank random subspace while the
**flat** component recovers LESS, so the direction-specific carrying rides the stiff directions
even though they hold only chance-level write energy (median stiff_energy_fraction 0.352 vs 0.332
floor). The stiff directions are energy-light and function-heavy: this reconciles SPECTER's
"writes are stiff by direction" with "writes are chance-level stiff by energy," and it is a
same-spirit counterpoint to S10 (Dom-SGD's per-step "top-curvature carries zero function" does not
transfer to accumulated activation-space writes — related, not identical, objects). The authored
favourite (flat-carries) died at its named killer. Around that MDE, every control the 2026-07-12
literature scan mandated ran under one freeze: the operator does NOT govern structured-error
benignity (H_families-escape, ρ 0.24 — the strongest scoping of the SPECTER atlas, and exactly
S3's super-quadratic bound, quant benign / decohered-quant Lᵖ > 2 / SAE malignant all replicated);
S6's no-intruder-dimensions replicates on 24 full fine-tunes (H_full-FT-clean); the Hadamard gauge
on Gemma's (1+γ) RMSNorm is certified function-preserving to fp tolerance (rel 4e-9, S18/A4);
PG1's activations are non-isoperimetric (the massive-activation outliers break S13's premise, so
the √d worst/typical line is not binding); no PaliGemma head is a ≥90% sink (its prefix-LM is
bidirectional, so S23's collapse is untestable — measured, not assumed); S17's mean-substitution
is near-harmless and S16's sink is input-agnostic; and the κ-bridge traces S2's concentration
profile while a targeted witness installs a "yes" behaviour at matched norm. The literature
registry is verified-complete (25 identities + 4 extractions, ~140 adversarial votes, zero
refutations). §11 grid 8 hit / 6 miss / 2 void; a critic fold confirmed 13 of 13 recomputed
headlines and found the MDE survives its sharpest attack (the stiff/flat rank-asymmetry is not a
confound). IFF-bar: predictive + novel but the 679-dim stiff subspace is no compact protection
handle → DIAGNOSTIC, a genuine mechanism finding. Spec `2026-07-12_carry_spec.md` (frozen @
c7d7515b, tags `carry-freeze-*-2026-07-13`, sha `e6b78a4a…`) · journal `2026-07-12_carry_journal.md`
(E1–E16) · result `2026-07-12_carry_result.md` · critic `2026-07-12_carry_critic.md` · registry
`2026-07-12_lit_registry.md` · code `infra/pg/carry_core.py` + `infra/aws_pg/jobs/carry_*` ·
D-suite 18/18 · banks `results/carry_*` · 13-figure suite.

### HANDLE — the map is a map, not a handle: the stiff space is real and ordered, but skill is stored broadly (2026-07-14)
CARRY left a map — a 679-dim stiff subspace that carries fine-tuning's write — and one question:
does it become a *handle*? Does a small core (k≤50) inside it carry most of the skill, is the
Q-eigenvalue *ordering* load-bearing, and is that core a portable module? HANDLE answered with a
null-referenced ladder (excess_k = gain_frac(core_k) − band_k) and two matched-random bands — one
random-of-everything, one random-*within*-the-stiff-space, the control that separates "the ordering
matters" from "any stiff directions suffice." On the 12 CARRY-scored sealed fine-tunes (12/12, 0
VOID), the verdict is **H_ordered-broad**: median k_half = 350 (H_compact's pre-registered killer
fires — small cores carry almost nothing), the ordering *is* real (top-k beats random-within-stiff at
3 rungs, so it is not a set property), and CARRY re-detects (excess_679 vs band +0.143). The skill is
stored **broadly and graded** across the ordered stiff map — **there is no compact handle.** Arm T
confirmed it: the K*=20 cores are one shared backbone (cross-overlap 0.83 ≫ Haar 0.03) but not
portable modules (diagonal dominance 1/30, deletion non-selective) and not U_wr/U_unt. Around the MDE,
the four hunts: **the benignity carrier escapes all four candidate properties** (H_none-ranks; the
δ-dependence dose-response is real, τ=−1.0, but not cleanly direction-specific); **a latent structure
NAMED** — the coherent-spread carrier, unnamed after four programs, is the top-8-spike-subspace energy
(spike_p8, τ 0.611, p 0.012; thin, held with caveats); **the L0 spikes are a genuinely new object**
(escape both the weight- and vision-side libraries); **the worst-case witness set is generic scatter**,
not a control surface, and installability *anti*-tracks it; and on a second model (PG2/Gemma-2) the
**two-regime energy law lands-elsewhere** (first cross-model boundary) while the operator laws hit an
honest, richly-diagnosed instrument-scoping VOID (the SPECTER analytic operator does not certify on
Gemma-2). The §11 grid is miss-dominated as pre-registered — the author's H_compact favourite killed,
several priors corrected — every miss a banked correction. IFF-bar: predictive + novel (an
ordered-but-broad storage law, a named structure, a new object, a cross-model boundary), but the
bar-clearing "handle" is killed → the practical leg is a redirection (no compact-core strategy; the
graded profile is the successor's object) → DIAGNOSTIC on the strict handle bar, a genuine mechanism
result. Six driver-level wiring bugs caught + fixed mid-run (spec unchanged throughout, R-W2). Spec
`2026-07-13_handle_spec.md` (frozen @ c5875f7, tags `handle-freeze-*-2026-07-13`, sha `501fe64c…`) ·
journal `2026-07-13_handle_journal.md` · result `2026-07-14_handle_result.md` · code
`infra/pg/handle_core.py` + `infra/aws_pg/jobs/handle_*` · D-suite 27/27 + offline gate (stiff-cell
energy rel_err 7e-9) · banks `results/handle_*` · 15-figure suite.

### CONFLUX — the shared backbone is the consensus write, not the sensitive subspace (2026-07-14)
HANDLE found a shared backbone every fine-tune routes through, and SPECTER measured, on the frozen
base with no labels, the subspace the model is most sensitive in. CONFLUX asked the one question that
would either snap them (plus CARRY) into one object or draw a boundary: **is the backbone `U_bb` the
sensitive subspace `U_sus`, beyond shared energy?** It is a single cached-weights overlap on CPU — but
the design carried a confound that two independent surveys and HANDLE's own R8 flagged: HANDLE's
backbone census is built by *projecting ΔW onto Q's top-20 eigvectors*, so using it would make
`o(U_bb,U_sus)` circular; and CARRY had shown the shared stiff shell is a **curvature** phenomenon
holding only chance-level ΔW-energy, so the spec's activation-energy null controls the wrong axis. Two
pre-freeze amendments fixed it: `U_bb` is the **raw** mean-projector of the 24 FTs' top-r left-SVD
o_proj ΔW (no Q-projection — non-circular), and the decisive null is the **within-stiff** matched-rank
draw (does `U_bb` align with the *top* of the stiff shell vs a random stiff direction). The preflight
reproduced HANDLE's `haar_p95` bit-exact (Δ 3.5e-18). Sealed verdict at r*=5: **`H_shell_top_ambiguous`**
(seed-stable). `o(U_bb,U_sus)`=**0.057** beats the Haar floor (excess CI [+.011,+.053]) and the
within-stiff null (excess CI [+.011,+.052], surviving the sink quotient +.056), so the backbone *does*
lean weakly toward the top-few sensitive directions (consistent with CARRY's "writes are stiff") — but
`o(U_bb,U_wr)`=**0.44** ≫ 0.057, so **the backbone is the consensus write**, not the sensitive subspace.
The elegant `H_identity` unification is disconfirmed by the very null built to test it. The result also
**clarifies HANDLE's "distinct backbone"**: its overlap-0.037 with U_wr was an artifact of the
Q-projection (which strips the write-aligned energy → circular with U_sus and artificially orthogonal to
U_wr); the raw shared write is simply U_wr, moderately stiff and weakly top-leaning, not a new third
structure. Arms: U_bb is not the coherent-damage carrier (0.065; U_sus partly is, 0.40); its off-U_sus
residual is write-shaped, not sink-shaped (9%); off-U_bb energy tracks the banked gain slightly better
than off-U_sus (ρ −0.42 vs −0.25, n=12, suggestive). 7/8 pre-registered predictions exact (r* landed
lower — 5, not 20/50). IFF-bar not cleared → a clean boundary, a win of the measurement. Spec
`2026-07-14_conflux_spec.md` · journal `2026-07-14_conflux_journal.md` (amendments A1–A4) · result
`2026-07-14_conflux_result.md` · branch `science/conflux` · code `infra/pg/conflux_core.py` +
`test_conflux_core.py` + `infra/aws_pg/jobs/conflux_{disc,conf,figures}.py` · banks `results/conflux_*`
· 6-figure suite · CPU-only, no GPU.

### RATION — the susceptibility map predicts damage but cannot spend a budget; energy does (2026-07-14)

The first **causal** test of the two-regime law. SPECTER showed the susceptibility operator Q predicts
behavioral damage *where energy is flat* (a diagnostic). RATION asks whether that map can spend a real
resource — compression bits — better than the energy axis everyone uses. At layer L0 the residual is
replaced by a quantised reconstruction `x̂ = R·Q_b(Rᵀx)`; only the pair (basis R, importance w) differs
between policies, so the quantiser, budget, and eval are identical and the map's contribution is
isolated. Forward-only, PG1, one GPU, sealed 50/50 split, nothing trained.

**Answer: it cannot — anywhere.** On the sealed half at the frozen (L0, b̄*=2), allocating by
susceptibility preserves *less* behavior than the strong energy rival (item-paired excess
E(susc−sink-aware) = **−6.17**, CI **[−6.24, −6.10]**; it loses to naive variance too, −6.23). The
mirror positive control HOLDS — variance is MSE-optimal (susc MSE 21103 ≫ var MSE 2121) — so behavior
*and* reconstruction both favor energy, and the two-regime *dissociation* (susceptibility wins behavior
while losing MSE) appears nowhere. The mechanism is exact: Q's high-sensitivity directions carry LOW
energy (Q ⊥ energy — the very content of SPECTER's "predicts where energy is blind"), so a Q-informed
budget starves the high-energy directions → 10× worse reconstruction → behavior dies. Compression
creates *large, unmatched* perturbations, which the local quadratic susceptibility does not govern —
reconstruction (energy) does. Corroboration: susceptibility loses at **all 18 layers** (Arm L); even a
*measured-damage* oracle starves energy and is catastrophic at moderate budgets (Arm O, ppl-loss 45 at
b̄=4) — so *no* importance axis beats energy for compression; and the quantiser machinery reaches the
KV cache, where energy (variance) again dominates (Arm K). The VQA transfer leg's frozen b̄*=8 landed
in the clip-dominated regime (mirror invalid → `halt-miswired`), disclosed as a selection-rule
limitation; its allocation signal is in the rate–distortion curve (variance wins at b̄=4). Sealed
reproduces discovery to the digit. **The two-regime susceptibility operator is a diagnostic of
matched-perturbation damage, not a prescription for allocating a budget.** IFF-bar not cleared → a
precise, mechanistically-explained boundary — a win of the measurement (`feedback_truth_is_the_win`).
Spec `2026-07-14_ration_spec.md` · journal `2026-07-14_ration_journal.md` (amendments A-RATION-1..5) ·
result `2026-07-14_ration_result.md` · branch `science/ration` · code `infra/pg/ration_core.py` +
`infra/aws_pg/jobs/ration_{disc,conf,layer,kv,figures,dryrun,offline}.py` + `_ration_shared.py` · banks
`results/ration_{disc,run}` · 6-figure suite · one GPU (L40S), forward-only.

## How studies are organized

Each per-model study folder contains research artifacts only (`research/` for docs + preregs +
results + critic, `figures/` for the figure suite, LFS-tracked). The code lives where Python
wants it (`infra/pg/`, `infra/modal_pg_*.py`, `infra/aws_pg/`) — each study's `README.md` indexes
the relevant code paths and reproduction commands.
