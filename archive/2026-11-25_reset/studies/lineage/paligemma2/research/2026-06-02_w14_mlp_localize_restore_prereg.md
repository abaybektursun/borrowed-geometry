# Pre-Registration — W14: PaliGemma2 Fine-Tuning Localization & Restoration (Three-Arm Study)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **Workstream:** W14 (next after W13 APD/SPD) · **Study:** `studies/lineage/paligemma2/` · **Identity:** PaliGemma 2 · Gemma-**2** LM · base `google/gemma-2-2b` · **26 decoder layers**.
> **Generation firewall:** Gemma-**2** (26L) — **never diff weights/features against the `paligemma1-pi0/` sibling** (Gemma-1, 18L); jobs assert `n_layers==26`.
> **Where it slots (canonical paths, per `paligemma2/README.md`):** prereg = this file · run JSONs → S3 `results/w14_*/out/` then mirror to committed `studies/lineage/paligemma2/results/w14_*/` · figures → `figures/w14_figures/` (LFS) · result/critic → `research/<date>_w14_*_result.md` + `_critic.json` + `_metrics.json` · orchestration code → `infra/aws_pg/jobs/w14_*.py`, pure science → `infra/pg/`. On completion, update the `paligemma2/README.md` registry ("Latest: W14") and headline-findings.
> **Parent spec (discipline inherited):** `research/2026-05-26_paligemma_before_after_interp_spec.md` (control-trinity, sha1-bucketed sealed confirmation half, provenance freeze-tag+SHA+UTC).

**The unifying question.** PaliGemma2 fine-tuning destroys free-standing text knowledge while preserving grounded multimodal capability (W11-A: MMLU collapses toward chance under the in-distribution forward; recompute). **Where** in the decoder does that loss live (Arm 2); **must the *installing* change occupy a specific learned subspace or merely enough rank** (Arm 1); and **what is the cheapest targeted edit that gives the knowledge back** (Arm 3)? The single project-level **Minimum Decisive Experiment** is the Arm-2 weight-reset dissociation: reset only MLP decoder keys (gate/up/down) to base vs reset only attention keys (q/k/v/o) to base, measured on MMLU. It is the cheapest of the three, requires no training, and alone answers the localization question; Arms 1 and 3 flank it.

> **[2026-06-02 red-team amendment — pre-freeze, no confirmatory weight added]** Three changes the red-team pass (42 papers verified) requires, none of which alter the existing arms' confirmatory structure:
> 1. **Arm 3 restore ≠ unmasking (Kotha 2309.10105; "Unlearning Isn't Deletion" 2505.16831).** A recovered MMLU score can be an un-suppressed output mode, not restored capability. Arm 3's `R_restore` is scored **additionally under the W14-R bounded format/conjugate transform set** (`2026-06-02_w14_recovery_gate_prereg.md`) and on a **held-out knowledge set**, and **Arm 3 is gated on W14-R returning H_deletion** — if the capability returns from a prompt alone, "cheapest restoring *edit*" is the wrong question. **Run W14-R first** (inference-only, cheapest; the true project gate ahead of even the Arm-2 reset).
> 2. **Arm 2 is weight-side (scope honesty).** The MLP-vs-attn reset localizes the loss **in the weights**; it does **not** address the representation-preserved claim (the "energy-biased instruments" circularity, red-team C1). Do not let Arm 2 be read as evidence that the *representation* is preserved — that needs the separate function-aware probe (DAS / causal-scrubbing), out of scope here.
> 3. **Second-ΔW generality (n=1).** Pre-state an escalation gate: the locus (Arm 2), the subspace-vs-rank verdict (Arm 1), and the restore (Arm 3) must reproduce on a second ΔW (10B-seed via A1-10b, or a different fine-tune) before any claim reads "our task fine-tunes" rather than "this one."
> Framing: this study supports the **scoped** thesis (blog §8, retitled "The measure is not the mechanism") — "the cheap checks read preserved while the capability is gone, localized to specific decoder weights" — **not** a global "energy ≠ function" principle (dropped) and **not** "capability is full-rank" (install onsets ~512 ≈ 0.36 of eff-rank; the corrected language is already in Arm 1's recompute).

---

## §0 — Status & Provenance

**Document class.** Pre-registration (confirmatory). All thresholds, decision rules, discovery/confirmation splits, and prediction grids are frozen *before* any unblinded contrast is computed. Any observation added after freeze carries a dated `[POST-FREEZE EXPLORATORY]` tag and zero confirmatory weight.

**Freeze coordinates (set at freeze).**
- Freeze tag: `w14-localize-restore-prereg` *(to be created)*
- Freeze commit SHA: `__________` · Freeze UTC: `__________`
- Working base at drafting: `b1c0dcf` (branch `main`, 2026-06-02). Work proceeds in a per-agent worktree (`../ntm-frozen-gemma-{name}`), never on shared `main`.

**Entity provenance (recompute; verify the loaded SHA at run time).** Source of record: `studies/lineage/paligemma2/results/manifest/g0_entities.json`.

| Entity | repo_id | sha (assert at load) |
|---|---|---|
| PG (`after`) | `google/paligemma2-3b-pt-224` | `96eeb174…c36420` |
| L0 (base decoder, `before` source) | `google/gemma-2-2b` | `c5ebcd40…692655cf` |
| PG_mix (preflight only) | `google/paligemma2-3b-mix-224` | `8e40ab4c…62ee78` |
| PG_10b (external-validity only) | `google/paligemma2-10b-pt-224` | `86f23f04…2f7dc6f` |

Every job asserts loaded SHA == manifest SHA (fail-loud, no `try/except`).

**Parent documents (read for context; do NOT quote their numbers).** Freeze SHAs/tags verified in git at drafting:
- **W11 behavioral-closure** prereg + result + harness — freeze tag `w11-behavioral-prereg` @ `3374082`. Supplies the MMLU/wikitext harness, the `before`/`after`/`floor` construction (`infra/pg/contrast_a1.py:_lm_swap_state_dict`, lines 275–317), and the S_text estimand. **Every section of this document cites this same W11 freeze (`w11-behavioral-prereg` @ `3374082`); no section cites a W11 *result-doc* number.**
- **W12 gain/routing** — tag `w12-gain-routing-prereg` @ `0f4d81b`. Identifies routing as the forgetting-carrying component; does not localize to module/layer.
- **W13 APD/SPD** — `studies/lineage/paligemma2/research/2026-06-01_w13_apd_spd_prereg.md`. Supplies sparse/low-rank decomposition machinery and the τ*-style capability gate, **scored on grounding only, never on MMLU.**
- **EQ1 trained-adapter exploit** — frozen tag `graftlm-trained-exploit-prereg` @ `25d8dd5`. Supplies the install ladder and trained-adapter recipe (Arm 1 parent).
- **W1 magnitude/eff-rank** — `studies/lineage/paligemma2/results/w1_real_dw/w1_real_dw_summary.json`. Supplies eff-rank (→ N_sparse/N_dense) and per-module-type ΔW magnitude.

**Provenance rule (binding, MANDATORY — repo `CLAUDE.md` baseline discipline).** Every number that gates a decision is a `run_id + path + json-key + code-commit` pointer, **recomputed from its canonical source at analysis time** — never transcribed from prose, memory, a prior report, or this document's narrative. This document **states no MMLU, perplexity, R_cap, install-onset, or ΔW-magnitude magnitude in prose.** In particular:
- The W11-A `before`/`floor` MMLU controls are **re-frozen for this study** (cross-cutting §9 Step 2) and read from the freshly written `legA_controls.json`; they are NOT reused verbatim from W11's frozen file and NOT transcribed from the W11 result doc (pre/post-PR#20 best-checkpoint boundary). Pre-PR#20 textual numbers are inadmissible regardless of any "orientation only" label.
- The EQ1 verdict, onset rank, and seed-512 R_cap are **recomputed at analysis time** from the EQ1 artifacts; this prose states no EQ1 magnitude and no EQ1 verdict.
- `Π_full` (full-decoder parameter count) and eff-rank are recomputed from `w1_real_dw_summary.json` (regenerate + hash first) and the live model `state_dict`.

Before any baseline comparison: `python scripts/compute_baselines.py > docs/BASELINES.md`; record its commit SHA in the unblinding log.

---

## §1 — Mission Tie-In, Project Falsification Table, Project MDE

**Mission.** Understand what fine-tuning preserves vs changes, and the mechanism, in service of *reusing* pretrained weights. IFF success bar (all three): **predictive** AND **novel/surprising** AND **practical** (less compute/data, or higher score). Diagnostic-only does not count. This study targets all three: it localizes the lost capability (predictive), tests whether localization predicts restoration against the Hase null where it standardly does not (novel/surprising), and converts the locus into a minimal cheap edit (practical).

**Competing hypotheses (cross-arm).**
- **H_MLP** — MMLU loss carried by MLP weight change (Geva 2021 [2012.14913]; ROME [2202.05262]; MEMIT [2210.07229]).
- **H_attn** — MMLU loss carried by attention weight change / gradient interference (Imanov 2026 [2601.18699]).
- **H_distributed** — neither single-module reset recovers a majority of the gap; the two recoveries sum sub-additively to ≪ full-decoder recovery.
- **H_subspace** (Arm 1) — install requires the *specific* learned ΔW change-subspace; rank alone is insufficient.
- **H_rank** (Arm 1) — install is a function of rank/degrees-of-freedom alone; any rank-matched in-span subspace installs.
- **H_loc→edit** (Arm 3) — the Arm-2 locus *predicts* the cheapest restoring edit: a targeted graft beats matched-random and approaches full-decoder recovery at a fraction of params.
- **H_Hase** (Arm 3 null-of-record, per Hase et al. [2301.04213]) — localization does **not** inform editing; the targeted graft fails to beat matched-random even though the locus is real. This negates the engineering bridge, not the Arm-2 locus.

**Project-level falsification table.** Primary readout for Arm 2/3 is **fraction-of-gap MMLU recovery** `R_mmlu = (acc_arm − acc_floor)/(acc_before − acc_floor)`, paired bootstrap over the 14 042 items; for Arm 1 it is **R_cap** on RefCOCO acc@0.5, paired bootstrap over N≈1975. BH-FDR q=0.05 across each arm's pre-declared family (the three arms are **separate FDR families**). SESOIs (δ_mod, δ_edit, additivity bound, δ for Arm 1) are control-anchored in each arm's §6, never chosen after the contrast.

| # | Hypothesis | Arm | Killed if (frozen observation) |
|---|---|---|---|
| 1 | H_MLP | 2 | MLP-only reset R_mmlu does **not** exceed attn-only by > δ_mod (CI overlap/reversal), OR its CI fails τ_loc. |
| 2 | H_attn | 2 | attn-only reset R_mmlu does **not** exceed MLP-only by > δ_mod, OR its CI fails τ_loc. |
| 3 | H_distributed | 2 | either single-module reset alone clears τ_loc, OR the two recoveries are additive-to-full within CI (no super-additivity). |
| 4 | H_subspace | 1 | random-in-span at matched rank reaches R_cap CI-overlapping top-k (rank suffices). |
| 5 | H_rank | 1 | random-in-span at matched rank stays at floor (R_cap CI excludes top-k and overlaps out-of-span). |
| 6 | H_loc→edit | 3 | targeted-locus graft R_mmlu does **not** exceed matched-random by > δ_edit, OR is non-monotone in dose. |
| 7 | H_Hase | 3 | targeted-locus graft CI-exceeds matched-random with monotone dose (localization *did* inform editing). |

Rows 4–5 cannot both survive (Arm 1 forces subspace-vs-rank); rows 6–7 cannot both survive (Arm 3 forces a localization-informs-editing verdict against the Hase null). Row 3 is the genuine "no clean locus" exit, reportable as a null.

**Project Minimum Decisive Experiment (named once, here).** The **Arm-2 whole-decoder module reset on MMLU**: all-layers MLP-only vs all-layers attn-only vs full-decoder reset (positive control) vs matched-numel random edit (null), on the primary forward condition. It is inference-only (~20 GPU-min for the 4 arms), runs first, and alone discriminates H_MLP / H_attn / H_distributed via opposite orderings. Arm 1 and Arm 3 each name an arm-local MDE; the *project* MDE is this one.

**Primary forward condition (binding across ALL arms).** **Blank-image (gray 224², image tokens present)** is the single primary forward condition for every MMLU readout in this study — Arm 2 R_mmlu, Arm 3 R_restore, and the Arm-1 MMLU cross-check. Justification: PG was trained with 256 image tokens always present, so text-only is OOD; W11-A's diagnostic rejected the text-only confound (recompute from `legA_diagnostic.json`). Text-only is **secondary/sensitivity everywhere**, never the binding readout. Because Arm 2 (localization) and Arm 3 (restoration) share the same `R_mmlu` denominator and the same primary forward condition, the localization→restoration bridge is measured in one regime.

---

# ARM 1 — Install-Ladder Remainder: Rank-Threshold Stability + Subspace Privilege

## A1.0 — Status, scope, provenance

- **Status.** Pre-registration (confirmatory). Parent: EQ1, frozen `graftlm-trained-exploit-prereg` @ `25d8dd5`. This section is the **remainder** of EQ1: the two questions left open after the EQ1 ladder, inheriting EQ1's measurement spine unchanged.
- **What is NOT re-spec'd here (already confirmatory in EQ1; do not repeat and do not state its verdict in this prose).** The EQ1 **frozen confirmatory grid** is **top-k init ONLY × ranks {8, 32, 128, 256, 512} × seeds {0, 1}**, with hypotheses H_topk (k*≤128) / H_threshold (128<k*≤512) / H_floor (none install ≤512) on the install-onset `k*`. The PEFT-random arm was **demoted out of EQ1 confirmatory** ("all 3 random-init PCs failed to install") — it is EQ1-exploratory, not an established negative result. The rank-1024 run was a **separate positive-control / exploit run, NOT part of the confirmatory ladder.** **The EQ1 ladder verdict, the install-onset rank, and the seed-512 R_cap are recomputed at analysis time** from `eq1_r{8,32,128,256,512}_topk_s{0,1}` (read `init_eval`, `trained_eval` keys); this document asserts no EQ1 verdict and no "robust by 1024."
- **Provenance.** FLOOR/CEILING, the no-retrain R_cap curve, and any EQ1 reference points are recomputed from their S3/repo artifacts at analysis time, cited by `run-id + path + json-key`. No magnitude appears in this prose.

## A1.1 — Two open questions, hypotheses, falsification table

**Q1 (rank-threshold stability).** EQ1's install-onset rank is reported (at analysis time) to be **seed-sensitive** near its onset: recompute the per-seed `trained_eval.refcoco.R_cap` and `.emit` from `eq1_r512_topk_s0` vs `eq1_r512_topk_s1` rather than stating the values here. With only n=2 seeds we cannot distinguish a true threshold with high training-noise from a seed-lucky artifact. **Estimand: the install-onset rank r\*** (§A1.6).

**Q2 (subspace privilege — the crucial experiment).** EQ1's only randomness control was the **PEFT-random-init** adapter (`init="random"`: A=0 / B~N(0,1/in) per `eq1_trained_adapter.py:137`, so dW=0 at init = FLOOR), which lets the optimizer search the *full* weight space and is **not rank-confined to a defined subspace**. It conflates "wrong subspace" with "unconstrained search." It cannot answer whether install is a function of (i) **rank alone** or (ii) **the specific learned ΔW change-subspace**. Q2 introduces two genuinely new, **rank-confined** constructions never run in EQ1 (verified: `--init` currently accepts only `topk`/`random`): a **random-in-span** adapter and an **out-of-span** adapter, both confined to the same rank r and trained with the same frozen recipe.

| Hypothesis | Mechanistic claim | Predicted ordering of trained R_cap at matched rank r |
|---|---|---|
| **H_rank-sufficient** (=H_rank) | install needs only enough adaptive DOF; specific directions are learnable from any rank-r confined subspace | top-k ≈ in-span ≈ out-of-span, all **> FLOOR + δ** |
| **H_subspace-privileged** (=H_subspace) | install requires the specific learned ΔW change-subspace | top-k > in-span+δ AND top-k > out-of-span+δ; in-span, out-of-span ≈ FLOOR |
| **H_span-but-not-topk** | install needs the ΔW *span* but not its top-k ordering | top-k ≈ in-span, both > out-of-span+δ; out-of-span ≈ FLOOR |

**Falsification table as a mutually-exclusive partition of the sign-vector** `(s₁, s₂, s₃) = (sign(top-k − in-span − δ), sign(in-span − FLOOR − δ), sign(out-of-span − FLOOR − δ))`. Every observed sign-vector maps to exactly one verdict cell:

| Verdict | (top-k − in-span) | (in-span − FLOOR) | (out-of-span − FLOOR) |
|---|---|---|---|
| **H_subspace-privileged** | > +δ | ≤ +δ | ≤ +δ |
| **H_rank-sufficient** | ≤ +δ (within ±δ) | > +δ | > +δ |
| **H_span-but-not-topk** | ≤ +δ (within ±δ) | > +δ | ≤ +δ |
| **redundant-subspace (all install)** | ≤ +δ | > +δ | > +δ **AND** top-k − out-of-span ≤ +δ |
| **rank-too-low (none install at r\*)** | n/a | ≤ +δ | ≤ +δ **AND** top-k − FLOOR ≤ +δ → re-run at 1024 |
| **other** | any pattern not above (e.g. only top-k installs but out-of-span > in-span) | — | reported verbatim, no forced label |

H_rank-sufficient and H_subspace-privileged make **opposite** predictions on the top-k vs in-span contrast at matched rank — the Platt crucial cut. The EQ1 PEFT-random arm is **not** the Q2 null (it was non-confirmatory and not rank-confined); the **rank-confined out-of-span arm is the correct matched-rank null**.

## A1.2 — Estimand (ICH E9)

**Q1 — onset rank r\*.** Population: RefCOCO `testA`, frozen N≈1975, content-hash-disjoint from the install corpus (RefCOCO `val`). Contrast: trained top-k-init rank-k adapter (182 decoder matrices) vs the no-retrain rank-k SVD edit, across the onset bracket × ≥5 seeds. Variable: per-example acc@0.5 and the `<loc>`-emission indicator (`_decode_loc_box`). Intercurrent: diverged run (non-finite loss, `assert torch.isfinite(loss)`) scored R_cap=0, never retried; OOM re-launched at the same seed (seed defines init). Summary: r\* = smallest grid rank where per-seed-median trained R_cap clears the install bar (§A1.6) AND across-seed flip-rate ≥ 0.8, with bootstrap CI on R_cap and binomial CI on flip-rate.

**Q2 — subspace privilege.** Population: RefCOCO `testA` (primary); blank-image MMLU (cross-capability check). Contrast: {top-k, random-in-span, out-of-span} trained rank-r adapters at matched rank r = r\* (default 1024 if no stable ≤512 onset). Pairwise: (top-k − in-span), (top-k − out-of-span), (in-span − FLOOR), (out-of-span − FLOOR). Variable: RefCOCO acc@0.5 R_cap + `<loc>`-emission (primary); blank-image MMLU accuracy (cross-check). Summary: ΔR_cap per pairwise contrast, paired-bootstrap 95% CI (B=2000, seed 1337), BH-FDR over the Q2 **rank-family** (seeds aggregated first; §A1.7); binomial CI per arm for emission.

## A1.3 — Design, the new constructions, the arm MDE

**Inherited spine (reused verbatim).** `build_pair("base-pt")`; `_decoder_keys()` 182 matrices; `RankKAdapter` (`base + scale·A@B`); KL(teacher‖student) suffix-token distil; RefCOCO install corpus with `_img_hash` content-hash split audit; `_generate` + `battery_tasks` scorers; FLOOR/CEILING in-run. **Frozen recipe (do not retune):** lr 1e-5, 1500 steps, batch 4, AdamW + cosine, warmup 0.03, decoder adapter only. The frozen recipe is what makes Q2 a clean subspace test: identical optimization, only the initial subspace construction differs.

**The three rank-confined arms at matched rank r (only init differs; `_attach_adapters` gains two NEW init branches — flagged as new code in §A1.12).**
1. **top-k** (existing, `init="topk"`): A,B from rank-r SVD of ΔW=W_after−W_before, scale=1 — at init = the no-retrain rank-r edit.
2. **random-in-span** (NEW, `init="inspan"`): per matrix, take the SVD basis U (out), V (in) truncated to the matrix effective rank R_eff (recompute, not assume); draw a Haar-random rotation of an r-subset of those R_eff vectors on each side; set A = Ũ_r·diag(σ̃), B = diag(σ̃)·Ṽ_rᵀ with σ̃ matched to ΔW's spectral scale at rank r. **A initialised non-zero** (unlike PEFT-random's A=0) so the arm starts *in the span*, rank-confined throughout.
3. **out-of-span** (NEW, `init="oospan"`): identical, but vectors drawn from the **orthogonal complement** of ΔW's top-R_eff span (project random normals onto U_⊥, V_⊥, orthonormalise to rank r), matched-norm.

Both new arms are matched-norm to top-k at init (‖A@B‖_F equal, ±1e-3) so the contrast is subspace identity, not magnitude.

**Cross-capability check (blank-image MMLU; secondary/exploratory).** For the Q2 arms at rank r, also score blank-image MMLU to test whether the install subspace is orthogonal to the forgetting subspace. W12 (recompute from `s3://pg-lineage-769063704696/results/w12_unblind/out/unblind_base-pt.json`) established forgetting is routing-carried and in-span. Prediction: the out-of-span install arm (if it installs) should perturb MMLU **less** than the in-span arm. **This does not gate the Q2 verdict** (RefCOCO is decisive); it is a descriptive install↔forget map.

**Arm-1 MDE.** At r = r\* (default 1024), one seed, three adapters {top-k, in-span, out-of-span}, RefCOCO R_cap + emission. The top-k vs in-span contrast alone falsifies H_rank-sufficient or H_subspace-privileged.

## A1.4 — Data, construction-correctness gate, parity

- **Eval:** RefCOCO `testA` N≈1975 (frozen, seed-1337 selection, overlays the no-retrain curve). Install: RefCOCO `val`, content-hash-disjoint; `split_audit.json` must report `overlap_total == 0` (HALT otherwise).
- **Construction-correctness gate (pre-training, blocks the run; writes `construction_audit.json`, HALT on failure, no try/except):**
  - in-span: every initialised A column projects onto ΔW's top-R_eff column-space with residual norm < 1e-5 (B rows onto row-space); Gram−I Frobenius < 1e-5.
  - out-of-span: every A column projects onto the complement (residual on the top-R_eff space < 1e-5); orthonormal as above.
  - matched-norm: ‖A@B‖_F (in-span), (out-of-span) each = ‖top-k A@B‖_F within ±1e-3.
- **Forward parity:** RefCOCO multimodal forward; MMLU blank-image (primary forward condition, §1); same processor/prompt/padding/RoPE. Adapter is the only varying weight.

## A1.5 — Controls

| Control | Construction | Gates | Pass |
|---|---|---|---|
| **Positive** | top-k rank-1024 trained adapter, frozen recipe | recipe still installs | R_cap ≈ CEILING and emission ≥ 50% (recompute, do not transcribe `eq1_pc3b`) |
| **Null / FLOOR** | base decoder, no adapter | dynamic range | R_cap = 0 (recompute in-run) |
| **Null / no-retrain SVD@r** | frozen sweep edit at rank r | training (not rank) installs | trained top-k − no-retrain > δ |
| **Null / out-of-span** | the out-of-span arm | subspace privilege (matched-rank random null EQ1 lacked) | out-of-span ≈ FLOOR ⇒ install is subspace-specific |
| **Shuffle** | adapter distilled to a label-permuted teacher (**NEW flag `--shuffle-teacher`; new code, §A1.12 — NOT inherited; `eq1_trained_adapter.py` exposes only `--init/--rank/--seed/--steps/--rand-scale/--depth-mask/--eval-n`**) | recovery is real install, not capacity | R_cap(shuffle) ≈ FLOOR; every install claim beats shuffle by δ |
| **Width/seed** | ≥5 seeds at onset bracket; ≥2 per Q2 arm | seed-stability estimand | seed-spread reported; flip ⇒ "seed-unstable" |

## A1.6 — Metrics & frozen decision rules

Inherited frozen constants: **δ = 0.10**; **emission flip = 50%**; **bootstrap B=2000, seed 1337**; **BH-FDR q=0.05**.

- **σ_seed from CONTROL data only (set before unblinding).** σ_seed = across-seed SD of trained R_cap at the **rank-1024 positive control** (non-confirmatory for Q1) and/or a held-out positive-control seed-replication — **NOT** the onset-bracket runs (those are the Q1 confirmatory data; deriving the Q1 bar from them is circular). The Q1 onset bar and Q2 δ are gated to exceed **2·σ_seed**. If σ_seed alone exceeds δ at the onset bracket, the onset is declared intrinsically seed-unstable and r\* is reported as a CI band.
- **Q1 — onset rank r\*:** smallest grid rank where (a) per-seed-median (trained − no-retrain) paired-bootstrap CI lies above +max(δ, 2·σ_seed) under BH-FDR over the **ranks family**, AND (b) across-seed emission flip-rate ≥ 0.8 (binomial LB > 0.5). If no rank ≤512 qualifies: report "onset ≥1024, seed-unstable at 512" and run Q2 at 1024.
- **Q2 — subspace verdict:** apply the §A1.1 sign-vector partition; every sign-vector maps to exactly one cell.
- **Near-threshold inconclusive:** R_cap > 0 with emission in [45%,55%] flagged inconclusive, not rounded.

## A1.7 — Statistical analysis plan

- Paired bootstrap (B=2000, seed 1337) over the N≈1975 RefCOCO indices, resampled jointly across arms/FLOOR/CEILING. Binomial CI for emission. Token-weighted bootstrap for the MMLU cross-check.
- **Multiplicity (corrected).** **Seeds are replications, not hypotheses — aggregate across seeds FIRST (per-seed median / mixed-effect), then BH-FDR across the {ranks} family only** (Q1) and across the **Q2 pairwise-contrast family** {(top-k−in-span), (top-k−oos), (in-span−FLOOR), (oos−FLOOR)} (Q2). Seeds enter via the CI/seed-spread, never the FDR count. Arm 1's families are corrected separately from Arm 2 and Arm 3.
- Seeds: Q1 ≥5 at the onset bracket {256, 512, 768}; Q2 ≥2 per arm at r. Flip-between-seeds ⇒ "seed-unstable."
- Every install claim = trained − no-retrain > δ AND trained − shuffle > δ AND the Q2 sign-rule. Never "beats zero."

## A1.8 — Threats-to-validity

| Threat | Effect | Mitigation |
|---|---|---|
| in/out-of-span construction wrong | invalidates Q2 | construction gate (§A1.4): residual < 1e-5, Gram−I < 1e-5, matched-norm ±1e-3, HALT on fail |
| matched-rank, mismatched norm | top-k win is magnitude | matched-norm init, gated |
| seed instability swamps the effect | r\* unresolvable | σ_seed on **controls only**; Q1 bar = max(δ, 2·σ_seed); ≥5 seeds; CI band if σ_seed > δ |
| PEFT-random mis-borrowed as Q2 null | conflates search with subspace | out-of-span is the correct matched-rank null; PEFT-random NOT used as a baseline number here |
| recipe tuned on top-k under-trains random arms | false H_subspace-privileged | recipe frozen; positive control gates that recipe installs; same lr/steps/warmup; disclose if a KL loss plateaus far above top-k (do not retune mid-experiment) |
| R_eff wrong truncation for "the span" | in/out-span leak | R_eff recomputed per matrix from fp64 SVD; residual gate catches mis-truncation |
| `<loc>` parse brittleness | spurious flip | identical `_decode_loc_box`; 20-gen spot audit; 50% threshold |
| install↔eval leakage | inflated R_cap | `_img_hash` disjointness + `split_audit` HALT |
| bf16/fp32 numerics | edit approx | headline matched-rank top-k cell re-run fp32 |

## A1.9 — Blind runbook (strict order; fail-fast preflight first)

1. **Fail-fast preflight (GATE).** `w11_preflight.py`; require `PREFLIGHT_OK=true` (base gemma-2-2b MMLU within tol of the value RE-READ from the re-frozen `legA_controls.json` — not from prose; split nonzero; finite logits). HALT otherwise.
2. **Recompute baselines** (RefCOCO + blank-image MMLU FLOOR/CEILING, no-retrain R_cap@r curve, σ_seed inputs from the **positive-control** seed-spread); write `controls.json`; record SHAs + `docs/BASELINES.md` SHA.
3. **Construction smoke + gate** (all three adapters, `--smoke`); `construction_audit.json` passes; `split_audit overlap_total==0`.
4. **Positive control** (top-k rank-1024 installs; recompute, do not assume cached).
5. **Set σ_seed on controls** (positive-control seed-spread); freeze Q1 bar = max(δ, 2·σ_seed) and Q2 δ **before** any Q2 arm is scored. Q2 eval unseen here.
6. **FREEZE** (tag + SHA + UTC): onset bracket, constructions, bars, seeds, manifests, rules.
7. **Run Q1**; compute r\* + per-seed-median R_cap + flip-rate + CIs (BH-FDR over ranks).
8. **Run Q2** at r=r\* (or 1024): {top-k, in-span, out-of-span} × ≥2 seeds, RefCOCO R_cap + emission (primary) + blank-image MMLU (cross-check); pairwise ΔR_cap (BH-FDR); apply sign-rule; fill the Q2 grid once.
9. **Critic pass** before belief.

## A1.10 — Artifacts & figures

Per-run JSONs (S3 `results/arm1_<q1|q2>_<arm>_r<r>_s<seed>/out/`): `eq1_trained_adapter.json` extended with `construction_audit` and `init ∈ {topk,inspan,oospan}`; `split_audit.json`; `controls.json`; `run.log`; `events.jsonl`; full provenance block. `metrics.json` + artifact registry (each figure → script + input hash + DISCOVERY/CONFIRMATORY tag). Figures: (1) headline subspace-privilege bar {top-k, in-span, out-of-span, FLOOR, no-retrain} with CIs; (2) Q1 onset stability (R_cap vs rank per seed + band + 50% flip); (3) `<loc>`-emission by arm; (4) MMLU cross-check (exploratory, tagged). Colourblind-safe, PNG + PDF, provenance footer, critic-reviewed.

## A1.11 — Prediction grid (filled once at unblinding)

| Cell | top-k | in-span | out-of-span | FLOOR | no-retrain |
|---|---|---|---|---|---|
| RefCOCO R_cap @ r=r\* [CI] | __ | __ | __ | __ | __ |
| `<loc>`-emission @ r=r\* [CI] | __ | __ | __ | 0 | ~0 |
| ΔMMLU vs FLOOR [CI] (exploratory) | __ | __ | __ | 0 | __ |
| **Q2 verdict:** ☐ subspace-privileged ☐ rank-sufficient ☐ span-but-not-topk ☐ redundant ☐ rank-too-low ☐ other |
| **Q1 verdict:** r\* = ____ ☐ seed-stable (flip ≥0.8) ☐ seed-unstable (CI band) ☐ onset ≥1024 |

## A1.12 — Compute & reuse ledger

- **REUSED (recompute, do not transcribe):** EQ1 top-k ladder + seed-512 stability + positive control (`eq1_r{8,32,128,256,512}_topk_s{0,1}`, `eq1_pc3b`); the no-retrain curve (`e4_capreadout_sweep`); W12 MMLU forgetting axis (`w12_unblind`). Frozen recipe + δ/emission/bootstrap/FDR constants.
- **NEW code/runs:** the `inspan`/`oospan` init branches in `_attach_adapters` (verified absent — `--init` is `topk`/`random` only); the construction-correctness gate; the `--shuffle-teacher` flag (verified absent — must be written); the σ_seed SESOI derivation; the rank-768 onset-bracket point; the per-arm blank-image-MMLU cross-capability path. **The rank-confined in-span/out-of-span constructions are the genuinely new science** — EQ1 ran only PEFT-random unconstrained-search init.
- **Runs:** Q1 = 3 ranks × ≥5 seeds ≈ 15 distil+eval; Q2 = 3 arms × ≥2 seeds ≈ 6 (+ positive control + shuffle). Compute → AWS `pg` (`pg run infra.aws_pg.jobs.eq1_trained_adapter … --type p5.4xlarge,g6e.8xlarge`), p5 for training VRAM. GPU-h / run-count only.

---

# ARM 2 — Localizing the MMLU loss: MLP vs attention

## A2.0 — Status

Pre-registration (confirmatory). Repo at draft `b1c0dcf`. Arm-2 is the project MDE and the locus experiment for the W11-A forgetting axis. Parent: W11 (`w11-behavioral-prereg` @ `3374082`) for the harness, controls, and `_lm_swap_state_dict` mechanic; W13 (`2026-06-01_w13_apd_spd_prereg.md`) for the component machinery reused in §A2.3c. Baseline discipline (§0) binding: no MMLU magnitude in this prose; denominators recomputed live from the **re-frozen** `legA_controls.json` (cross-cutting §9 Step 2).

## A2.1 — Question, hypotheses, falsification table

**Question.** Which decoder weights, when reset from adapted PG2-pt back to base gemma-2-2b, **restore** free-standing MMLU competence — MLP (gate/up/down), attention (q/k/v/o), both, or neither in isolation?

**Recovery-by-restoration framing (Hase, T1).** A module/layer/component is "load-bearing for the loss" iff resetting *only* it to base recovers a pre-specified fraction of the gap. This is a causal intervention on the *exact weights that changed* — categorically distinct from causal-tracing-then-edit, which Hase et al. 2023 [2301.04213] showed is uncorrelated with edit-site efficacy. **Arm 2 never infers an Arm-3 edit site; it pre-commits that its localization does not license an Arm-3 edit-site prediction without Arm 3's own intervention.**

| Hyp. | Mechanism | Prediction on `R_mmlu` (reset-only-to-base) |
|---|---|---|
| **H_MLP** | knowledge = MLP key-value memories (Geva/ROME/MEMIT) | MLP-only ≫ attn-only; MLP-only CI clears τ_loc; attn-only ≈ null |
| **H_attn** | loss = attention re-routing / head disruption (Imanov 2026) | attn-only ≫ MLP-only; attn-only clears τ_loc; MLP-only ≈ null |
| **H_distributed** | jointly carried; neither alone suffices | both single-module CIs below τ_loc; only full reset restores; sub-additive |
| **H_norm** (nuisance) | apparent module effect carried by co-reset RMSNorm | norms-only vs matrices-only dissociate; norms-only ≈ module ⇒ confound |

| Hypothesis | Killed if… |
|---|---|
| H_MLP | MLP-only CI fails τ_loc, OR attn-only ≥ MLP-only |
| H_attn | attn-only CI fails τ_loc, OR MLP-only ≥ attn-only |
| H_distributed | either single-module clears τ_loc, OR the two recoveries are additive-to-full within CI |
| H_norm | matrices-only ≈ full-module AND norms-only ≈ null ⇒ H_norm rejected; norms-only ≈ module ⇒ confound flagged |

H_MLP and H_attn give opposite single-module orderings; H_distributed predicts both fail — no outcome fits all three.

## A2.2 — Estimand (ICH E9)

- **Population.** W11-A MMLU 5-shot items (`cais/mmlu` `all` test, n=14 042, 5 dev exemplars/subject, single-token-answer ▁A/▁B/▁C/▁D, greedy argmax, deterministic). Item set + order pinned by the re-frozen `legA_controls.json` item-hash list; HALT on hash misalignment. **Forward regime: blank-image (gray 224²) — PRIMARY (binding, §1). Text-only logged as a secondary sensitivity regime.**
- **Treatment/contrast.** A weight reset on PG2-pt's `language_model`: a specified decoder-key subset reset to base gemma-2-2b; all else (PG extended-vocab embed/lm_head, vision, projector) held at PG. Arms: `none` (=adapted, gap source), `mlp_only` (78 matrix keys), `attn_only` (104 matrix keys), `full` (all 287 decoder keys = base decoder, positive control). No training; subset-aware `_lm_swap_state_dict` (§A2.3), `strict=True` per the verified code.
- **Variable.** Per-item correctness; `R_mmlu(arm) = (acc_arm − acc_floor)/(acc_before − acc_floor)`. By construction `R_mmlu(none) ≈ 0`, `R_mmlu(full) ≈ 1` (both verified as controls). Secondary: wikitext-2-raw ppl ratio (fluency, never binding — GraftLM lesson).
- **Intercurrent.** (i) tokenizer/vocab divergence → letter-token-id parity assert across arms, non-parity items excluded + disclosed (expected 0); (ii) non-finite logits → HALT (no silent skip); (iii) denom degeneracy → `denom_ok` gate (acc_before − acc_floor > 0.05), else HALT and fall back to raw Δacc with disclosure; (iv) forward-regime fixed to blank-image primary, text-only sensitivity.
- **Summary.** Per arm: mean acc and R_mmlu, **paired nonparametric bootstrap over the items** (resample once, recompute all arms on the same draw — paired; `_boot_S`, n_boot=2000, seed=1337), 95% percentile CI. Module-ordering claims use the paired bootstrap of `R_mmlu(mlp) − R_mmlu(attn)`; the claim holds only if that difference-CI excludes 0.

## A2.3 — Design, the project MDE, what each piece adds

**Shared instrument.** A subset-aware extension of `_lm_swap_state_dict` (verified lines 275–317: full swap = **287 decoder keys** = 182 matrices [104 attn q/k/v/o×26 + 78 MLP gate/up/down×26] + 105 norms; PG embed/lm_head KEPT; consumer load is `strict=True`, lines 400). The extension takes a key-filter predicate (matrix-type and/or layer) and **asserts** (a) every targeted key shape-matched and present in base (existing fail-loud `RuntimeError`), (b) swapped-key count == predicate's expected count, (c) untouched keys bitwise-identical to PG. No try/except. Inference-only ablation (~5 GPU-min/MMLU eval).

**(a) Crucial experiment — the module contrast = project MDE.** Four arms on **blank-image MMLU**: `none`, `mlp_only`, `attn_only`, `full`. Alone discriminates H_MLP/H_attn/H_distributed. **Norm handling — single frozen choice (no OR):** single-module arms reset **matrices only**, **norms held at PG**; `full` resets everything (=base, ceiling). A `mlp_only+norms` / `attn_only+norms` pair is a **labeled sensitivity arm**, not the primary.

**(b) Per-layer / depth-band sweep.** Given the winning module M, sweep `reset-M-at-layer-L` for L∈{0..25} and cumulative early→late / late→early. Locates the load-bearing band; tests Imanov-2026 (lower-layer) vs ROME/MEMIT (mid-layer MLP) **without assuming either**. Confirmatory only for the pre-declared band on the sealed half. Required input to Arm 3's `arm2_layer_rank`.

**(c) Within-MLP component necessity, scored on MMLU (the W13 gap).** If (a) localizes to MLP, decompose the MLP ΔW into (i) low-rank (top-k SVD) and (ii) sparse-dictionary (APD/SPD) bases, **re-derived on MMLU** (never reused from W13's grounding-derived set). Restoration graft: `W = W_PG − P_N(ΔW)` (remove top-N component directions from the adapted weights). Necessity gap = `R_mmlu(top-N) − R_mmlu(random-N)`, CI > 0. Per-component validation: one-at-a-time atom ablation with monotone dose-response vs matched-random (W13 §6C); the reported `N_behav^MMLU` is the **ablation-validated** count. Caveat: W13 necessity sign-flipped by task (RefCOCO +/TextVQA −); MMLU may flip again — reported whichever way it lands.

**Project MDE (named).** Part (a): the 4-arm module contrast on blank-image MMLU, n=14 042, paired bootstrap (~20 GPU-min). It decisively orders the three primary hypotheses and **is run once, post-freeze, never previewed in discovery** (cross-cutting §9 Step 5).

## A2.4 — Data, splits, parity, contamination

- **Weights.** PG2-pt `language_model` (AFTER) + base gemma-2-2b decoder (reset source), `repo@revision` from `g0_entities.json` (HALT on SHA mismatch). PG embed/lm_head/vision/projector untouched in all arms.
- **MMLU items.** Full test n=14 042; per-item hash list + order frozen in the **re-frozen** `legA_controls.json`; HALT on misalignment. Loaded via `hf_online_setup()` before any transformers/datasets import (offline-cache gotcha).
- **Discovery/confirmation split.** **Items:** 14 042 split into discovery half + sealed confirmation half (disjoint, frozen by item-hash parity). **Layers (for 3b/3c):** discovery = odd layers {L1..L25}; confirmation = even {L0..L24}. **The module contrast (3a) is the MDE: it is NOT run on the full decoder during discovery — it is a sealed single test, run ONCE post-freeze.** Its pipeline is validated only on the per-layer discovery sweep; the MDE itself is never previewed. Promotion rule FIXED (no arg-max): confirmatory family = (i) 4 module arms + MLP−attn difference; (ii) one pre-declared depth band; (iii) 2 component-basis necessity-gap cells. Discovery values are exploratory generators.
- **Parity.** Identical prompts, 5-shot exemplars, left-pad/RoPE, blank-image forward, precision, `W_before` shell across arms; only the reset key-subset differs.
- **Contamination (disclosed, not "cancels").** PG2-pt MMLU contamination is unquantified. Because `before` = base-gemma-2-2b decoder and `after` = PG2-pt decoder have **different pretraining corpora, contamination is asymmetric across the contrast** — it does **not** cancel in the ratio. Disclosure: (i) **contamination cannot manufacture an MLP-vs-attn ordering** (the module dissociation is structurally robust to a symmetric inflation), but **it can bias the absolute R_mmlu magnitude** — both stated; (ii) the per-subject breakdown + post-cutoff subset are **REQUIRED diagnostics**, not optional; (iii) for the W11 forgetting *direction*, contamination of `after` works *against* H_forget (conservative), but this does NOT transfer to the module-ordering claim.

## A2.5 — Controls

| Control | Construction | Gates | Pass |
|---|---|---|---|
| **Positive** | `full` reset (287 keys → base) = BEFORE | instrument can restore; denom real | R_mmlu(full) ≈ 1, acc(full) ≈ base-decoder MMLU (recompute from `legA_controls.json`); HALT if full does not recover |
| **Null / matched-numel** | reset a random key-subset matching the arm's **parameter numel** (GQA-asymmetric: k/v_proj have smaller out-dim than q_proj — the null matches **Σ numel**, NOT key-count), ≥5 seeds | recovery must beat random matched-numel | module R_mmlu − random-matched-numel difference-CI > 0; τ_loc set above the random CI upper bound on the discovery half |
| **Shuffle** | within each reset matrix, permute the (PG−base) delta entries (structure-destroyed, identical Frobenius) | recovery depends on specific structure, not magnitude | shuffled-reset R_mmlu ≪ true reset |
| **Norm-only** (H_norm) | reset only RMSNorm weights; complement = matrices-only | disentangle matrices from co-reset norms | norms-only ≈ null AND matrices-only ≈ full-module ⇒ H_norm rejected; norms-only ≈ module ⇒ confound flagged |
| **Component-shuffle** (for 3c) | **structure-destroying shuffle at matched-N: permute WHICH atoms/singular-directions are restored within the retained subspace** (not the module-level delta-entry shuffle) | the component-necessity claim must beat BOTH random-N AND structure-shuffled-N | top-N necessity gap CI > 0 over **both** nulls |
| **Width/seed** | module + depth arms across ≥3 eval seeds (batch-order) + both forward regimes | a flipping verdict is inconclusive | MLP-vs-attn ordering stable across seeds & regimes |
| **Identity** | reset ∅ = `none` | pipeline sanity | R_mmlu(none) ≈ 0, acc(none) ≈ AFTER |

All thresholds (τ_loc; depth ΔR_mmlu cut; component τ*) frozen on discovery half + controls before any confirmation read, anchored above the matched-numel null CI upper bound (controls-beat-null, never beat-zero).

## A2.6 — Metrics & frozen decision rules

- **6A — module verdict.** Δ = R_mmlu(mlp_only) − R_mmlu(attn_only). **H_MLP** iff R_mmlu(mlp_only) LB ≥ τ_loc AND Δ-CI > 0. **H_attn** iff R_mmlu(attn_only) LB ≥ τ_loc AND Δ-CI < 0. **H_distributed** iff neither single-module LB reaches τ_loc AND `R_mmlu(mlp) + R_mmlu(attn) < R_mmlu(full)` outside CI. Otherwise inconclusive. τ_loc = max(0.5, matched-numel-null CI upper + margin), committed numerically at freeze.
- **6B — depth band.** Contiguous layer set whose cumulative R_mmlu first crosses 0.5·R_mmlu(full-module) and whose per-layer marginal ΔR_mmlu CI > 0 vs random-single-layer reset (BH-FDR over the **13 confirmation layers**). Order-dependence reported; non-order-stable band is descriptive only.
- **6C — within-MLP component necessity (scored on MMLU).** `N_behav^MMLU(τ*)` = smallest top-N (SVD) / active-atom count (sparse) whose restoration graft gives R_mmlu ≥ τ*=0.9 AND necessity gap > 0 over **both** random-N **and** structure-shuffled-N (BH-FDR over component cells). N_sparse = min(64, 0.1·eff-rank), N_dense = 0.5·eff-rank; **eff-rank recomputed at analysis time from `w1_real_dw_summary.json`** (LM mlp `eff_rank_mean`, key `lm.by_module_type.mlp.eff_rank_mean`). Per-component dose-response gates the count.
- **Secondary (never binding).** wikitext-2 ppl ratio per arm; a capability/fluency dissociation IS a finding, not averaged away.
- **Multiplicity.** BH-FDR q=0.05 within each Arm-2 confirmatory family; **the module-cell family, the depth-band family, and the component family are corrected separately** (Arm 2 is one arm's FDR scope, distinct from Arm 1 and Arm 3).

## A2.7 — Statistical analysis plan

Paired item-resample bootstrap (n_boot=2000, seed 1337; `_boot_S`); all arms on the same draw (paired difference CIs valid). Every module/depth/component claim = gap vs its matched null with a difference-CI, never raw-vs-zero. BH-FDR per family (§A2.6). Ordering + band reported across ≥3 seeds and both regimes; non-stable ⇒ inconclusive. MMLU argmax deterministic (base-vs-base eval-noise = 0); the bootstrap captures item-sampling variance; a non-trivial seed spread is itself a flagged anomaly.

## A2.8 — Threats-to-validity

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| T1 | Hase: localization ≠ editing | reset-locus ≠ Arm-3 edit site | recovery-by-restoration framing; no Arm-3 site inferred; Arm 3 runs its own intervention |
| T2 | Imanov: lower-layer susceptibility | band misassigned to mid-layers | depth sweep unconstrained, both directions; band from discovery, confirmed on sealed half |
| T3 | knowledge-storage transfer (Geva/ROME on text LMs, not VLMs) | H_MLP may not transfer | H_MLP is a prediction under test; falsification table lets H_attn/H_distributed win |
| T4 | norm confound | matrix attribution invalid | norm-only + matrices-only controls; matrices-only is the primary module arm |
| T5 | **MMLU contamination (asymmetric across before/after corpora)** | **biases absolute R_mmlu magnitude (does NOT cancel)** | **cannot manufacture the module ordering; per-subject + post-cutoff REQUIRED diagnostics; disclose magnitude bias** |
| T6 | tokenizer/vocab divergence | spurious gaps | letter-token-id parity assert; HALT |
| T7 | text-only OOD | OOD confound | primary = blank-image (W11 diagnostic rejected OOD); text-only secondary |
| T8 | KL/ppl ≠ capability | ppl read as knowledge | MMLU acc sole decision variable; ppl non-binding |
| T9 | strict swap silent leak | mistyped filter | swapped-count == expected, untouched bitwise-identical, all targets present in base |
| T10 | denom degeneracy | R_mmlu unstable | `denom_ok` > 0.05; recompute floor/ceiling live; HALT + raw Δacc fallback |
| T11 | W13 task sign-flip | MMLU component sign differs | component basis re-derived on MMLU; report whichever sign |
| T12 | GQA per-matrix numel asymmetry | matched-random mis-matched | **null matches Σ numel (real tensor numel), NOT key-count; matrix-granularity only — no per-head confirmatory claim (GQA grouping + RoPE phase)** |
| T13 | external validity (n=1) | scoped to PG2-3b-pt vs gemma-2-2b | replicate winning module on PG_10b if a verdict fires |

Report `value ± stat(bootstrap) ± syst(seed/regime)`.

## A2.9 — Blind runbook (strict order; fail-fast; unblind once)

1. **Fail-fast preflight (GATE).** `w11_preflight.py`; `PREFLIGHT_OK=true` — base gemma-2-2b MMLU within tol of the value **RE-READ from the re-frozen `legA_controls.json`** (not prose; recompute, not transcribe), `enforce_split` n_disc>0 & n_conf>0, entity SHAs == `g0_entities.json`. HALT on any failure. (No `before≈base` equality gate is asserted: the W11 BEFORE is a decoder-reset chimera, not standalone-base MMLU; an `|before−base|≤2pt` gate is unregistered and may be false-by-design — it is NOT used.)
2. **Reload re-frozen controls.** Read `legA_controls.json` (`CONTROLS_OK`); recompute base-decoder/FLOOR/item-hash list live; assert identity arms (`none ≈ AFTER`, `full ≈ base-decoder`).
3. **Develop on discovery half + controls only.** Calibrate τ_loc, depth-band cut, τ* on the discovery item-half + random/shuffle/norm/component-shuffle controls. Freeze every threshold numerically.
4. **Adversarial harness critic** (different model) audits subset-swap correctness, bootstrap pairing, blind-tightening, Hase framing.
5. **FREEZE.** Tag `arm2-locus-prereg` @ SHA; UTC; record discovery-derived thresholds.
6. **Controls-live gate.** positive/null/shuffle/norm/component-shuffle/identity all pass §A2.5. HALT otherwise.
7. **UNBLIND ONCE.** Run the **project MDE** (4-arm module contrast) + depth band (confirmation layer-half) + component necessity, on the sealed confirmation item-half. Apply §A2.6 rules once.
8. **Result critic** before belief.
9. **Fold;** report the full map whichever way it lands; nulls reported. No try/except.

## A2.10 — Artifacts & figures

Per-arm tables (per-item correctness, per-subject acc, R_mmlu+CI, swapped-key manifest); `metrics.json`, `controls.json`, `run.log`, `events.jsonl`, GPU-min/arm; artifact registry (figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag + run-id + SHA). Output JSONs (S3 `results/arm2_*/out/`): `arm2_module_contrast.json`, `arm2_depth_sweep.json`, `arm2_mlp_component_necessity.json`, `arm2_controls.json` (cite as `…:R_mmlu_mlp`, never transcribe). Figures: (A) headline R_mmlu none/mlp/attn/full + matched-numel null band; (B) per-layer marginal ΔR_mmlu + random-single-layer band + declared band; (C) component-necessity curve vs N with random-N + structure-shuffled-N bands, `N_behav^MMLU`/N_sparse/N_dense; (D) control panel. Colourblind-safe, PNG + PDF, provenance footer, critic-reviewed.

## A2.11 — Prediction grid (filled at unblinding)

| Cell | H_MLP | H_attn | H_distributed | Observed (confirmation) |
|---|---|---|---|---|
| R_mmlu(mlp_only) | ≥ τ_loc | ≈ null | < τ_loc | ___ |
| R_mmlu(attn_only) | ≈ null | ≥ τ_loc | < τ_loc | ___ |
| Δ = MLP − attn (CI) | > 0 | < 0 | ≈ 0, both low | ___ |
| R_mmlu(full) (pos. ctrl) | ≈ 1 | ≈ 1 | ≈ 1 | ___ |
| super-additivity (full − [mlp+attn]) | n/a | n/a | > 0 | ___ |
| depth band (winning module) | exists | exists | n/a | ___ |
| N_behav^MMLU (within-MLP, if MLP) | < N_dense | n/a | dense (> N_dense) | ___ |
| norm-only | ≈ null | ≈ null | ≈ null | ___ |
| shuffle-reset | ≪ true | ≪ true | ≪ true | ___ |
| component-shuffle-N | ≪ top-N | n/a | n/a | ___ |

## A2.12 — Compute & references

Inference-only weight-swap MMLU evals (~5 GPU-min/arm). (a) module contrast 4 arms + 5 matched-numel-null seeds + shuffle + 2 norm arms + identity ≈ 13 evals ≈ 1.1 GPU-h; (b) depth sweep ~52 evals + random-single-layer nulls ≈ 4–5 GPU-h; (c) component necessity (2 bases × ladder × random-N × structure-shuffled-N × dose ablations) ≈ 4–6 GPU-h; preflight ≈ 0.5. **Total ≈ 10–13 GPU-h**, 2–3 detached `pg` jobs. **MDE (part a) alone ≈ 1–2 GPU-h** and runs first. References: Geva 2021 [2012.14913], Geva 2022 [2203.14680], Dai 2022 [2104.08696], ROME [2202.05262], MEMIT [2210.07229], **Hase 2023 [2301.04213]**, Imanov 2026 [2601.18699]. Cite-verify gate: claim-level mapping verified before any citation enters the result doc.

---

# ARM 3 — Minimal targeted edit that restores MMLU; does Arm-2-informed targeting beat the untargeted graft?

## A3.0 — Status & provenance

- **Status.** Pre-registration (confirmatory); the practical-payoff arm, **gated on Arm 2**.
- **Freeze.** Tag `arm3-minimal-mmlu-edit-prereg` at the §A3.9 Step 2 commit, UTC-stamped, carrying `controls.json` SHA, the numeric thresholds (§A3.6: τ*_restore=0.50, δ_target=0.10, the cost-frontier knot grid, the 4-cell BH-FDR family), and the discovery/confirmation split — **before any real MMLU edit is grafted.**
- **Provenance (binding).** Every baseline recomputed from artifact at analysis time. The W11 `BEFORE`/`FLOOR` and `denom = BEFORE − FLOOR` are **re-read from the re-frozen `legA_controls.json`** written by this study (cross-cutting §9 Step 2) — **Arm 3 reads the NEW re-frozen file, not W11's verbatim frozen file** (best-ckpt-boundary safety). Arm 3 reuses the frozen W11 harness verbatim (`infra/pg/text_eval.py:mmlu_accuracy` 5-shot n=14 042; `clean_text_perplexity` wikitext-2-raw) but its denominators come from the re-frozen controls; **it does not state "reuses verbatim / does not recompute SESOI."**
- **Parent specs inherited.** Parent before→after spec; W11 (`w11-behavioral-prereg` @ `3374082`); W12; W13; EQ1. **Arm 2** (`arm2-locus-prereg`) supplies the locus.
- **Arm-2 dependency (binding).** Arm 3 consumes Arm-2 outputs frozen at Arm-2's unblind: `arm2_locus ∈ {mlp, attention, mixed}`; `arm2_layer_rank` (ordered layers by per-layer MMLU-restoration credit + confirmation-half CI). If `arm2_locus = mixed`, the targeting hypothesis is reported "Arm-2 locus inconclusive; targeting unfalsifiable" and Arm 3 runs the untargeted-vs-positive frontier only (Cell C), disclosed.

## A3.1 — Question, hypotheses, falsification table

**Mission tie-in.** If the lost MMLU knowledge is restorable by a small targeted edit much smaller than the full decoder restore, the mechanism is not only understood but exploitable (recover a forgotten capability with a minimal patch, no re-finetuning) — the IFF practical bar.

**Critical framing (Hase 2023 [2301.04213], the T1 anchor).** Localization from causal tracing is statistically uncorrelated with the optimal edit site. Arm 3 makes **no a-priori claim that the Arm-2 locus is the best restoration site.** The targeting hypothesis is tested by intervention. **Using `arm2_layer_rank` to ORDER the targeted layer ladder (family T) is itself the Hase-bridge under test; the U-layer (magnitude-ordered) and layer-shuffle controls are what make that import falsifiable rather than assumed.** A null here is a pre-committed, publishable outcome (H_Hase).

**Primary readout (binding forward condition = blank-image, §1).** The cost-vs-recovery frontier: `x` = parameters touched (also rank, also #layers — three frozen cost parameterizations, §A3.6B); `y = R_restore = (m(edit) − FLOOR)/(BEFORE − FLOOR)`, `m(·)` = blank-image MMLU accuracy. Decisive scalars: `Π*` (cheapest **targeted** edit reaching τ*_restore) vs `Π_untarg` (cheapest **untargeted** edit reaching τ*_restore). **R_restore is on the SAME primary forward condition as Arm-2 R_mmlu (blank-image); text-only is secondary.**

| Hypothesis | Mechanism | Pre-stated observation | Killed if |
|---|---|---|---|
| **H_targeted** (=H_loc→edit) | loss is localized-restorable; targeting needs far fewer params | `log10(Π_untarg/Π*) > 0` (CI) AND targeted reaches τ*_restore where untargeted does not | targeted needs ≥ untargeted budget (CI on log-ratio straddles/below 0) |
| **H_untargeted** (=H_Hase, Hase-consistent null) | cost set by rank/spread, not module identity; targeting buys nothing | `Π* ≥ Π_untarg` | targeted strictly cheaper at FDR |
| **H_irreducible** | no edit ≪ full-decoder reaches τ*_restore | cheapest edit touches > 0.5·Π_full | any edit ≪ full-decoder reaching τ*_restore ⇒ cheap restoration exists |

H_targeted vs H_untargeted: opposite predictions on `Π* vs Π_untarg` (Platt). H_irreducible vs (H_targeted ∨ H_untargeted): the orthogonal payoff cut.

**Prior (direction only, recomputed pointer — no inline magnitude).** W1 (recompute from `studies/lineage/paligemma2/results/w1_real_dw/w1_real_dw_summary.json`, keys `lm.by_module_type.mlp.{rel_frob_mean,eff_rank_mean}` vs `lm.by_module_type.attention.{…}`; `lm.summary.eff_rank_mean`) reports MLP carries the larger fine-tuning change `[recomputed-verified @ b1c0dcf]`. This sets the expected *sign* of `log10(Π_untarg/Π*)` if Arm 2 returns `mlp`; it sets no threshold. W13's cited eff-rank and W1's LM eff-rank-mean are the same number — **cite ONE source (W1)**.

## A3.2 — Estimand (ICH E9)

1. **Population.** Re-frozen W11 MMLU items (`cais/mmlu` `all` test, n=14 042, single-token-answer), in the frozen item-hash order of the re-frozen `legA_controls.json`. Secondary fluency: wikitext-2-raw, 2048-tok windows. **Forward condition: blank-image PG2 forward (PRIMARY, §1); text-only secondary.** Kernel parity (sdpa).
2. **Treatment/contrast.** A weight edit restoring base into PG2-pt's decoder. Families: **(T)** targeted layer-restore (Arm-2 module's matrices at top-L `arm2_layer_rank` layers, L∈{1,2,4,8,16,26}); **(T-lr)** targeted rank-k SVD-truncated restore confined to the Arm-2 module (`_decoder_delta_svd`, fp64 full SVD, `dW_k` of `W_before − W_after`); **(U)** untargeted full-decoder rank-k ladder (all 287 keys); **(U-layer)** untargeted layer-restore by descending |ΔW| rel-Frob (W1-ranked). Decisive contrast: `Π*` vs `Π_untarg` + full frontier. Embed/lm_head bit-identical across all edits (kept PG); asserted in preflight.
3. **Variable (primary).** `R_restore(E) = (m(edit) − FLOOR)/(BEFORE − FLOOR)`, FLOOR/BEFORE re-read from re-frozen `legA_controls.json`. Confirmatory scalars: `Π*` (min params s.t. targeted R_restore ≥ τ*_restore — see monotone definition §A3.6B), `Π_untarg` (min params, untargeted), `R_restore(full) ≡ 1`.
4. **Intercurrent.** (a) τ*_restore unreachable by sub-full untargeted → `Π_untarg` = full-decoder count (287 keys). (b) Targeted never reaches τ*_restore → `Π*` undefined; H_targeted falsified for that family (no silent fold to H_untargeted). (c) R_restore < 0 → clamp to 0 for plotting, flag. (d) R_restore > 1 → winsorize at 1.0 for threshold logic, report raw + flag. (e) dead edit (k > min(in,out) or empty layer set) → inactive, excluded. (f) same `W_before`/`W_after` checkpoints (SHA-asserted).
5. **Summary.** **τ*_restore = 0.50 frozen NOW** (recover ≥ half the gap), not control-anchored. Primary summary: paired-bootstrap CI on `log10(Π_untarg/Π*)` (confirmation half); targeting wins iff CI entirely above 0. Secondary: the full frontier `R_restore(Π)` with bootstrap bands (descriptive). Robustness sweep τ_restore∈{0.25,0.50,0.75} (does not move the verdict).

## A3.3 — Design, the four families, the arm MDE

All edits are weight-swap / SVD-truncation grafts, **no training**. (T)/(U-layer) extend `_lm_swap_state_dict` to a filtered subset swap (`strict=True`, fail-loud). (T-lr)/(U) reuse `_decoder_delta_svd` (verified lines 95–112) with `dW_k` of `(W_before − W_after)` (restore direction), grafted `W_after + dW_k`; fp64 full `torch.linalg.svd` (not `svd_lowrank`) for faithful eff-rank tail; fp64→deployed-precision agreement asserted on the positive control.

What each adds: (T) the payoff arm; (U) the "what you'd do without Arm-2" baseline → `Π_untarg`; (T-lr) does confining to the Arm-2 module lower the *rank* (Cell D); (U-layer) the **discriminating control** — if T beats U-layer, Arm-2 causal credit beats raw-magnitude targeting; if T ≈ U-layer, the win narrows to "magnitude localizes restoration" (reported honestly).

**Arm-3 MDE.** (i) full-decoder restore = positive control (R_restore ≡ 1); (ii) the (T) Arm-2-module layer ladder L∈{1,2,4,8,16,26}; (iii) the (U) untargeted rank ladder; each scored once on confirmation-half blank-image MMLU. The single `Π* vs Π_untarg` comparison at τ*_restore answers the payoff question.

## A3.4 — Data, splits, parity

- **Manifest.** `cais/mmlu` `all` test (n=14 042) + dev (5-shot), streamed (`hf_online_setup` first). Per-item hash order MUST match the re-frozen `legA_controls.json` (assert at preflight; HALT). Wikitext-2-raw secondary. Checkpoints SHA-asserted vs `g0_entities.json`.
- **Discovery/confirmation split.** **Items:** discovery half + sealed confirmation half, **frozen by an item-hash partition INDEPENDENT of the layer-parity split used in Arm 2** (state this independence so the two splits do not correlate). The analyst tuning edit-construction sees only discovery + controls; `Π* vs Π_untarg` computed once on the sealed half. **Layers:** the targeted family uses the **frozen `arm2_layer_rank`**; Arm 3 does NOT re-rank layers on MMLU (would leak); only the count L is swept.
- **Confirmation family (FIXED, 4 cells):** A `log10(Π_untarg/Π*) > 0` (T vs U); B `R_restore(T@Π*) − R_restore(null@Π*) > δ_target` (vs matched-numel random); C `Π*_any = min(Π*, Π_untarg) < 0.5·Π_full` (payoff existence); D `log10(k*_untarg/k*_targeted) > 0` (T-lr vs U rank). **BH-FDR q=0.05 over exactly these 4 cells** (Arm 3's own family, separate from Arm 1 and Arm 2).
- **Parity.** Identical blank-image forward / prompt / mask / pad / sdpa across edits and controls. Text-only logged as secondary.

## A3.5 — Controls (trinity)

- **Positive.** Full-decoder restore = W11 BEFORE; `R_restore ≡ 1.0` by construction. **Gate:** harness must reproduce R_restore(full) = 1.0 ± CI (re-reading BEFORE from re-frozen `legA_controls.json`); else HALT (wiring proof).
- **Null (never zero).** For every reported edit at budget Π, a **matched-numel random edit** (random decoder matrices/columns touching the same Σ numel — GQA-asymmetric, matches numel not key-count), or for low-rank a **rank-k random-in-span** edit (random orthonormal directions of matched rank within the ΔW row space). **Gate (Cell B):** R_restore(targeted) − R_restore(random-matched) > δ_target = 0.10, CI > 0 at FDR.
- **Shuffle.** **Layer-label shuffle** (same module, same L, shuffled layers) for the T family; **PLUS a within-subspace direction-shuffle for the T-lr family** (permute which retained singular directions are restored at matched rank) so the rank claim (Cell D) has its own structure-destroying null. Arm-2 ranking is load-bearing only if top-L Arm-2 layers beat shuffled-L at FDR with monotone dose in L.
- **Width/seed.** Null + shuffle each ≥10 seeds/budget; targeted edit deterministic; `Π*`/`Π_untarg` stability across the bootstrap required.
- **Magnitude-targeting (U-layer).** W1-rel-Frob-ranked layer-restore at matched L separates Arm-2 causal targeting from biggest-ΔW targeting.

## A3.6 — Metrics & FROZEN decision rules

Decision variable = MMLU accuracy (never perplexity; GraftLM lesson). ppl is secondary/non-binding (§A3.6D).

**6A — restoration target.** `m(edit)` = re-frozen W11 blank-image MMLU 5-shot (deterministic argmax). FLOOR/BEFORE re-read from re-frozen `legA_controls.json`; `denom = BEFORE − FLOOR` recomputed, assert > 0.05. `R_restore` winsorized at 1.0 for threshold logic. **τ*_restore = 0.50, frozen now, unconditional.**

**6B — cost axis (three frozen units).** `Π_params` (primary) = Σ numel of modified decoder weights (GQA-asymmetric, real tensor numel — for layer-restore Σ numel over selected keys; for rank-k Σ k·(in+out)). `Π_rank` = k. `Π_layers` = L. Cross-family `Π* vs Π_untarg` on `Π_params`. **`Π*` definition (monotone-crossing):** the smallest budget AT AND ABOVE WHICH R_restore stays ≥ τ*_restore (not merely the first crossing); any non-monotonicity is a flagged anomaly tied to the §A3.7 monotone-dose gate.

**6C — decisive rules (4 cells, BH-FDR q=0.05).** **Cell A:** paired-bootstrap CI on `log10(Π_untarg/Π*) > 0` AND Cell B passes → H_targeted confirmed. Straddles/below 0 → H_untargeted upheld (pre-committed null, Hase-in-regime). **Cell B (required for any targeting claim):** R_restore(T@Π*) − R_restore(random-matched@Π*) CI > δ_target. **Cell C:** `min(Π*, Π_untarg) < 0.5·Π_full` (Π_full recomputed) → cheap restoration exists; false → H_irreducible. **Cell D:** `log10(k*_untarg/k*_targeted) > 0` → targeting lowers the rank (exploratory-supporting).

**6D — secondary fluency (diagnostic).** `R_ppl` for cheapest targeted + positive control with window-bootstrap CI. A capability/fluency dissociation is stated explicitly; decides nothing.

**Honest-scope line (mandatory).** State on both axes: targeting = {actionable / no savings (Hase-in-regime) / Arm-2 inconclusive} with the log-ratio CI; payoff = {cheap edit exists / H_irreducible} with the Π*_any CI — never a raw Π or R_restore as a standalone finding.

## A3.7 — Statistical analysis plan

Paired item-resample bootstrap (n_boot=2000, seed 1337; paired across edit/random-null/shuffle/positive-control) on every `m`, `R_restore(Π)`, the Cell-B gap, shuffle gap, and the two ratio scalars; the `Π*`/`Π_untarg` crossing point is itself bootstrapped (monotone-crossing definition) so frontier noise propagates — no bare point estimates. Nulls run forward (grafted + scored per draw, ≥10 seeds/budget), never analytic. BH-FDR q=0.05 over exactly the 4 cells. No discovery-based promotion. The targeting claim requires (i) Cell A ratio CI > 0, (ii) Cell B gap CI > δ_target, AND (iii) **monotone dose-response** of R_restore in L that the shuffle does not exhibit; else inconclusive. MMLU argmax deterministic; fixed batch order/seed asserted in preflight. fp64 SVD; fp64↔deployed agreement asserted on the positive control.

## A3.8 — Threats-to-validity

| Threat | Effect | Mitigation |
|---|---|---|
| **Hase: localization ≠ edit site** | Arm-2 locus may not be optimal → false H_untargeted | targeting tested by intervention; H_untargeted is a pre-committed publishable null; **using `arm2_layer_rank` to order T is the Hase-bridge under test — U-layer + shuffle make it falsifiable** (stated at the hypothesis, §A3.1) |
| **MMLU contamination (asymmetric across before/after corpora)** | **biases R_restore magnitude (does NOT cancel — base & PG corpora differ; a contaminated item inflates whichever decoder saw it)** | downgraded from "cancels" to **residual confound on the gap magnitude**; **per-subject breakdown + post-cutoff subset are REQUIRED**; wikitext non-MMLU axis (§A3.6D); contamination cannot manufacture the targeting ordering but can bias absolute R_restore (disclose) |
| text-only OOD | restored edit recovers only OOD-robustness | **primary = blank-image (in-distribution); text-only secondary**; gray-image diagnostic on cheapest targeted + positive control |
| Frobenius/KL ≠ capability | low-rank graft closes ppl, MMLU at floor | capability sole binding variable; ppl secondary; every Π* re-certified on R_restore |
| matched-null mis-construction | random edit restores / zero-ablation off-distribution | matched-**numel** random / random-in-span, never zero-ablation; ≥10 seeds; Cell B at δ_target |
| winner's curse | discovery cheapest budget optimistic | discovery/confirmation split; Π*/Π_untarg read once on sealed half; crossing-point bootstrapped |
| Arm-2 `mixed` locus | targeting undefined | §A3.0 pre-commit: report unfalsifiable, run untargeted-vs-positive only; no HARKed claim |
| restoration ≠ install asymmetry | sign-flipped ΔW vs EQ1 | low-rank uses `(W_before − W_after)` (restore); T-lr vs U within-direction; cross-ref EQ1 descriptively only |
| embed/lm_head confound | kept PG embed/head aids/limits | bit-identical across all edits; decoder-only by construction; bit-identity gate in preflight |
| eff-rank/param-count drift | stale Π_full flips Cell C | Π_full + eff-rank recomputed from `w1_real_dw_summary.json` (regenerate + hash) + live state_dict |
| single tower (n=1) | scoped | replicate cheapest-targeted on PG_10b if H_targeted fires |
| degenerate denom | R_restore ill-scaled | re-assert `denom_ok` (> 0.05); HALT otherwise |

Report `value ± stat ± syst`.

## A3.9 — Blind runbook (strict order; fail-fast; unblind once)

All thresholds frozen in §A3.5/§A3.6 now. Analyst reads frontier *shapes* on discovery + controls only; confirmation-half `Π*`/`Π_untarg` + 4 cells computed once.

1. **Fail-fast preflight (GATE — first step).** `PREFLIGHT_OK=true`: (1a) harness reproduces base gemma-2-2b MMLU within W11 tol (|Δ|≤3pct of the value **RE-READ from re-frozen `legA_controls.json`**, not prose); tokenizer ▁A..▁D single-token id-identical; per-item hash order matches `legA_controls.json`; HALT on mismatch. (1b) positive-control identity: `m(full restore) = BEFORE` → R_restore(full)=1.0±CI; HALT otherwise (wiring proof). (1c) fp64↔deployed agreement on full restore. (1d) embed/lm_head bit-identical between every edit and PG2-pt. (1e) `BEFORE − FLOOR > 0.05`. (1f) entity SHAs. (1g) Arm-2 input gate: `arm2_locus` + `arm2_layer_rank` present with confirmation-half CIs; `mixed` → untargeted-only protocol.
2. **Freeze.** Tag `arm3-minimal-mmlu-edit-prereg`; commit `controls.json` + SHA + UTC; record W1 regeneration hash, recomputed Π_full/eff-rank.
3. **Discovery pass (discovery half + controls).** Construct all four families; read frontier shapes; verify nulls (matched-numel near FLOOR-fraction, shuffle dose-flat). No confirmation read; no threshold change (frozen).
4. **Confirmation pass (sealed half, ONCE).** Π* (T), Π_untarg (U), Cell-B gap, Cell C, Cell D; paired bootstrap; BH-FDR over 4 cells; L-dose monotonicity + shuffle gate.
5. **Diagnostics.** Gray-image is already primary; **text-only sensitivity** on cheapest targeted + positive control; R_ppl (§A3.6D); per-subject R_restore; U-layer comparison.
6. **Unblind-once → fill §A3.11 → critic review → (conditional) 10B replication.** Split audit `overlap_total = 0` asserted before any confirmation read. Fail-loud throughout; no try/except.

## A3.10 — Artifacts & figures

`metrics.json` (every figure number + CI; Π*, Π_untarg, k*_*, the 4 cell ratios + FDR-adjusted p; the BEFORE/FLOOR/denom re-read values with re-frozen-controls path + SHA; Π_full; eff-rank); `controls.json`; per-edit tables; `arm2_input.json` (consumed locus + layer-rank + Arm-2 freeze SHA); `split_audit.json` (overlap_total=0), `preflight.json`, `run.log`, `events.jsonl`, GPU-h/stage, entity SHAs, code hash, torch version, GPU model; artifact registry. Figures: (1) headline cost-vs-recovery frontier (x=Π_params log, y=R_restore, per family + matched-numel null band + τ*_restore line + Π*/Π_untarg markers + log-ratio CI + positive control at 1.0); (2) layer dose-response (T vs shuffled-layer null); (3) targeting-vs-magnitude (T vs U-layer); (4) rank cliff (T-lr vs U, Cell D); (5) payoff-existence + Frobenius-trap (R_restore vs R_ppl); (6) per-subject R_restore (contamination/heterogeneity). Colourblind-safe, PNG + PDF, critic-reviewed.

## A3.11 — Prediction grid (filled at unblinding)

| Cell | Quantity | H_targeted | H_untargeted | H_irreducible | Observed |
|---|---|---|---|---|---|
| A | `log10(Π_untarg/Π*)` CI | > 0 | ≤ 0 | n/a | ☐ |
| B | R_restore(T@Π*) − R_restore(null@Π*) | > δ_target | > δ_target or ≤ | ≤ δ_target | ☐ |
| C | Π*_any < 0.5·Π_full | true | true | **false** | ☐ |
| D | `log10(k*_untarg/k*_targeted)` CI | > 0 | ≤ 0 | n/a | ☐ |
| — | R_restore(full restore) (pos. ctrl) | 1.0 | 1.0 | 1.0 | ☐ |
| — | R_restore(cheapest targeted) + Π* | ≥ 0.50 at small Π* | n/a | < 0.50 ∀ Π < 0.5Π_full | ☐ |
| — | text-only R_restore (sensitivity) | agrees | agrees | n/a | ☐ |
| — | R_ppl vs R_restore | report | report | report | ☐ |

Honest-scope line: targeting = {actionable / no savings / Arm-2-inconclusive}; payoff = {cheap edit exists / H_irreducible}; with confirmation-half CIs.

## A3.12 — Compute & references

Weight-swap / SVD-graft, no training; per-edit blank-image MMLU 5-shot (n=14 042, batch ~4) ~minutes on one GPU. Edits: (T) 6 budgets + (U) ~9-rank + (T-lr) ~9-rank + (U-layer) 6 + nulls/shuffle (≥10 seeds × budgets) + positive control + text-only sensitivity. ~150–250 evals → a single detached `pg` run of order hours (`g6e.8xlarge` default, `p5.4xlarge` tier-2); CPU-only SVD pre-pass for Π_full/eff-rank on the r-family Standard quota. AWS `pg` (Modal credits exhausted). References: Geva 2021 [2012.14913], Geva 2022 [2203.14680], Dai 2022 [2104.08696], ROME [2202.05262], MEMIT [2210.07229], **Hase 2023 [2301.04213] (null-of-record)**, Imanov 2026 [2601.18699], LoRA [2106.09685], Eckart–Young. Cite-verify gate applies.

---

# CROSS-CUTTING SECTIONS

## §4 — Data (shared manifest)

### 4.1 Manifest

| Dataset | Role | Arm | Split | N | Forward (PRIMARY) | Content-hash |
|---|---|---|---|---|---|---|
| `cais/mmlu` `all` | knowledge probe | 2, 3 | test, 5-shot | 14 042 | **blank-image (primary)**; text-only (secondary) | `mmlu_test_hash=__` |
| `cais/mmlu` `all` | few-shot exemplars | 2, 3 | dev | 5/subj | — | `mmlu_dev_hash=__` |
| `wikitext-2-raw-v1` | fluency (secondary) | 2, 3 | test | ≤120k tok | text-only | `wikitext2_hash=__` |
| RefCOCO | grounding install/eval | 1 | testA (eval) | ~1975 | multimodal | `refcoco_testA_hash=__` |
| RefCOCO | distil corpus | 1 | val | (install) | multimodal | `refcoco_val_hash=__` |
| TextVQA | recipe-mix control | 1 | train | (install) | multimodal | `textvqa_train_hash=__` |

Sizes/hashes filled by the build step and asserted equal at every consuming job (fail-loud). MMLU letter-token ids re-verified id-identical across PG and base at preflight (HALT on mismatch).

### 4.2 Discovery/confirmation split

- **Item split (Arm 2/3).** 14 042 → discovery + sealed confirmation, frozen by item-hash parity. **Arm 3's item split is INDEPENDENT of (uncorrelated with) the layer-parity split** so the two do not co-vary (stated in Arm 3 §A3.4).
- **Layer split (depth/component, Arm 2).** discovery = odd {L1..L25}, confirmation = even {L0..L24}, sealed.
- **The project MDE (Arm-2 module reset, all layers) is a sealed single test, run ONCE post-freeze** (§9 Step 5) — it is never run on the full decoder during discovery, so no confirmation-half information leaks into pipeline tuning. Its pipeline is validated only on the per-layer discovery sweep.
- Promotion rule FIXED (no arg-max); discovery magnitudes are generators (winner's curse).

### 4.3 Forward-condition parity & contamination

- **Parity.** `before`/`after`/`floor`/every edit-arm evaluated under bitwise-identical preprocessing, prompt, left-pad, RoPE `position_ids`, sdpa, batch order; per-item hash alignment asserted (HALT on misalignment).
- **Primary forward condition = blank-image (gray 224²), binding across all arms (§1).** Text-only is a secondary sensitivity regime everywhere. Robustness reported in both; divergence disclosed, not averaged.
- **MMLU contamination (asymmetric — does NOT cancel).** PG2-pt cutoff is not itemized. `before` (base-gemma-2-2b decoder) and `after` (PG2-pt decoder) have **different pretraining corpora**, so contamination is **asymmetric across the contrast and does not cancel in `R_mmlu`/`R_restore`**. Required diagnostics (not optional): per-subject breakdown + post-cutoff/held-out subset; a `contamination_disclosure` field in `metrics.json`. Stated bounds: contamination **cannot manufacture the MLP-vs-attn module ordering (Arm 2) or the targeting ordering (Arm 3)**, but **can bias the absolute R_mmlu/R_restore magnitude**. For the W11 forgetting *direction* only, contamination of `after` is conservative (works against H_forget); this does NOT transfer to the ordering claims.

## §8 — Threats-to-Validity Budget (project-level)

Report each headline as `value ± stat (bootstrap CI) ± syst (named threat)`. Un-runnable mitigations are disclosed as limitations, not hidden.

| # | Threat | Arm(s) | Effect | Mitigation/disclosure |
|---|---|---|---|---|
| T1 | **MMLU contamination — asymmetric across before/after corpora** | 2, 3 | **biases absolute R_mmlu/R_restore (does NOT cancel)** | cannot manufacture the module/targeting ordering; **per-subject + post-cutoff REQUIRED**; `contamination_disclosure`; W11-direction conservative only |
| T2 | Hase: localization ≠ editing | 3 (+2→3 bridge) | locus ≠ optimal edit site | Arm 2 = mechanism (recovery-by-restoration); Arm 3 = the test; H_Hase the null-of-record; Arm-2-rank-orders-T is the bridge-under-test (U-layer + shuffle falsify it) |
| T3 | GQA + RoPE per-head reasoning | 1, 2 | per-head attribution artifactual | **matrix granularity (q/k/v/o whole tensors) for ALL confirmatory attention claims; no per-head claim in confirmation**; matched-random nulls match Σ numel (GQA-asymmetric), not key-count; head-level analysis `[EXPLORATORY]` only |
| T4 | **seed instability** (EQ1 onset seed-sensitive) | 1 | single-seed threshold seed-lucky | ≥5 seeds at onset; σ_seed on **controls only** (not the confirmatory onset runs); verdict mean ± seed-spread; subspace gap must hold across seeds. Arm-2 swaps deterministic (FLOOR seed only, ≥3) |
| T5 | multiplicity across layers/components | 1, 2, 3 | inflated FPs | pre-declared families; BH-FDR q=0.05 **separately per arm**; **seeds aggregated before FDR (Arm 1), never FDR-corrected across seeds**; MDE a single pre-registered test outside the sweep family |
| T6 | swap-leak / partial-swap corruption | 2, 3 | wrong locus | swapped-key set == intended (count + name diff + per-tensor `allclose`); untouched bitwise-identical to source; vision/projector/embed/lm_head bitwise-identical to PG; HALT on deviation |
| T7 | winner's curse | 2, 3 | discovery magnitudes biased | headline = confirmation-half; discovery DISCOVERY-tagged generators |
| T8 | KL/ppl ≠ capability | 1, 3 | distributional closeness misread | primary = capability (MMLU acc / RefCOCO acc@0.5); KL/ppl secondary |
| T9 | RefCOCO testA↔val image overlap | 1 | inflated R_cap | `_img_hash` dedup; `overlap_total = 0` (HALT) |
| T10 | in/out-of-span construction error | 1 | invalid subspace test | QR projection-residual < 1e-6, Gram orthonormality < 1e-6, written to `controls.json` before train |
| T11 | bf16 numerics | 1, 2, 3 | argmax/KL shift | headline cell re-run fp32; fp64 SVD; deployed-precision stability gate |
| T12 | external validity (n=1) | all | scoped to PG2-3b-pt vs gemma-2-2b | replicate the Arm-2 module dissociation on PG_10b if a verdict fires |
| T13 | FLOOR re-convergence / denom sign | 2, 3 | R_mmlu denom degenerates | `denom_ok` (before − floor > 0.05); ≥3 FLOOR seeds; HALT if collapses |

## §9 — Blind Protocol & Execution Runbook (project-level)

The analyst freezes all thresholds on control data, then executes in strict order. The real (confirmation) contrast is computed exactly **once**.

**Step 1 — FAIL-FAST PREFLIGHT (go/no-go GATE).** Run `infra/aws_pg/jobs/w11_preflight.py`. Reproduce the cached harness self-check: base gemma-2-2b 5-shot MMLU recomputed within tolerance of the value **RE-READ from the freshly re-frozen `legA_controls.json`** (gate |Δ|≤3 pt; **no number transcribed from prose; no `before≈base` equality gate** — the W11 BEFORE is a decoder-reset chimera, not standalone-base MMLU). Gate also: tokenizer/letter-token parity, `enforce_split` nonzero, finite logits blank-image AND text-only. `PREFLIGHT_OK ≠ true` → HALT. No arm evaluation proceeds until this passes.

**Step 2 — Re-freeze controls (denominators).** Run the W11 controls job to write a **fresh `legA_controls.json`** for this study (`before`, `floor` ≥3 seeds, base wikitext ppl, item-hash list). Assert `extraction_ok`, `floor_ok`, `denom_ok`. **These re-frozen denominators are the binding source for R_mmlu (Arm 2) and R_restore (Arm 3); Arm 3 reads THIS file, not W11's verbatim frozen file.** Recompute Arm-1 RefCOCO FLOOR/CEILING into an Arm-1 `controls.json`. Seal.

**Step 3 — Split audit.** Arm 1: RefCOCO install-vs-eval `overlap_total = 0`. Arm 2/3: MMLU per-item hashes align across all variants; the Arm-3 item split is independent of the Arm-2 layer-parity split. HALT on any failure.

**Step 4 — Discovery phase.** Exploratory layer-sweeps, Arm-3 frontier-shape reads, Arm-1 in/out-span construction verification, σ_seed on the positive control, positive-control knee checks. Lock the pipeline. **No confirmation-half data read.** No threshold change (all frozen).

**Step 5 — Project MDE (whole-decoder dissociation), run ONCE, post-freeze, never previewed.** All-layers MLP-only vs all-layers attn-only vs full-decoder reset (positive control) vs matched-numel random edit (null) — blank-image MMLU primary, text-only sensitivity, paired bootstrap. Answers the unifying question.

**Step 6 — Confirmation phase, UNBLIND ONCE.** Apply the frozen pipeline to the sealed halves: Arm-2 layer-sweep loci + component necessity, Arm-3 minimal edits, Arm-1 subspace arms at the onset rank across ≥5/≥2 seeds. Compute all falsification-table verdicts under BH-FDR q=0.05 (separate families per arm; seeds aggregated before FDR). Single unblind; no threshold/metric/selection change after this.

**Step 7 — fp32 / precision stability.** Re-run the winning cells (Arm-2 winning module; Arm-1 onset seed0) in fp32; confirm verdicts stable.

**Step 8 — Critic-before-belief.** Adversarial reviewer (different model/person) audits each result + figure against §8. Fail-loud throughout; no try/except, no synthetic fallback, no null spun as "promising."

**Step 9 — External-validity replication.** If any verdict fires, replicate the Arm-2 module dissociation on PG_10b before note-fold.

## §10 — Artifacts & Figure Suite (project-level registry)

| Artifact | Path (`results/w14_<arm>/out/`) | Contents | Tag |
|---|---|---|---|
| `preflight.json` | `w14_preflight/out/` | `PREFLIGHT_OK`, base-MMLU re-read, parity, split gates | gate |
| `legA_controls.json` (re-frozen) | `w14_arm23_controls/out/` | `before`/`floor`/base-ppl, validity gates, item hashes | control |
| `arm1_controls.json` | `w14_arm1_controls/out/` | RefCOCO FLOOR/CEILING, in/out-span QR gate, split audit, σ_seed | control |
| `arm1_subspace.json` | `w14_arm1_subspace/out/` | R_cap, emit per {top-k, in-span, out-of-span} × ≥2 seeds × rank | CONFIRMATORY |
| `arm2_module_reset.json` | `w14_arm2_module/out/` | R_mmlu MLP/attn/full/random, blank-image primary + text-only | CONFIRMATORY |
| `arm2_layer_sweep.json` | `w14_arm2_layers/out/` | per-confirmation-layer R_mmlu, BH-FDR | CONFIRMATORY |
| `arm2_within_mlp.json` | `w14_arm2_withinmlp/out/` | W13 top-N components scored on MMLU, necessity gap vs random-N + structure-shuffled-N | CONFIRMATORY |
| `arm3_minimal_edit.json` | `w14_arm3_edit/out/` | R_restore vs Π, dose curve, vs matched-numel random | CONFIRMATORY |
| `metrics.json` / `controls.json` / `run.log` / `events.jsonl` | per job | every cited number; seeds; structured events | — |
| **per-unit tables** (`*.parquet`) | per job | machine-readable per-unit rows: per-MMLU-item correct/logit (n=14 042), per-layer R_mmlu, per-edit (Π, R_restore), per-(subspace×seed×rank) R_cap — so every CI/bootstrap is reproducible from raw units | — |
| **figure_index.json** | `figures/w14_figures/` | the repo figure-registry schema (see `figures/w8_figures/figure_index.json`, `eq1_figs/fig_index.json`): one entry per figure = `{stem, tag, claim, backing_number, ci, null, source, caption}` | registry |

Every JSON carries the provenance block: `run_id, s3_prefix, code_hash, torch_version, device_name, entities{PG,L0 sha}, n_items, metric_name, timestamp_utc`. The artifact registry (`figure_index.json`) maps each figure/number → generating script + input hashes + DISCOVERY/CONFIRMATORY tag; no figure or number is reported without an entry.

**Project figure suite** — rendered to `figures/w14_figures/` (LFS), each as PNG (review) + PDF (paper). Every figure: backed by a number + CI + null with a `figure_index.json` entry; **the title states the plain-language finding**, a one-line **"how to read"** sits under it, the **null/floor/ceiling is overlaid**, error bars/CI bands shown, colourblind-safe palette, `bbox_inches="tight"`, a provenance footer (`run id · commit SHA · input hash · DISCOVERY/CONFIRMATORY`), and is critic-reviewed before entering synthesis. Lead with the headline (the one that answers the question):
1. **HEADLINE — MMLU-recovery-by-module bar** (Arm 2 MDE): R_mmlu {MLP-only, attn-only, full (pos ctrl), matched-numel random (null)}, `before`(=100%)/`floor`(=0%) lines, paired-bootstrap CI, blank-image primary + text-only sensitivity panels.
2. **Per-layer recovery curve** (Arm 2): confirmation-half per-layer R_mmlu, BH-FDR-significant layers marked, matched-numel band.
3. **Cost-vs-recovery frontier** (Arm 3): Π-touched vs R_mmlu; targeted vs untargeted vs full-decoder anchor; monotone-dose annotation; Hase-null band.
4. **Subspace-privilege bars** (Arm 1): R_cap at onset rank {top-k, in-span, out-of-span, floor}, seed-spread, floor/ceiling lines.

## §11 — Pre-Registered Prediction Grid (project-level; filled once at unblinding)

Direction column is the pre-committed expectation; it carries no verdict weight — the §1 falsification table does. Primary forward = blank-image throughout; text-only rows are sensitivity.

| Arm | Contrast | Readout | Forward | Direction | Value | CI | Null | FDR? | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 2 | MLP-only vs attn-only | R_mmlu | blank-image (P) | MLP > attn (H_MLP) | ☐ | ☐ | random matched-numel | ☐ | ☐ |
| 2 | MLP-only vs attn-only | R_mmlu | text-only (S) | MLP > attn | ☐ | ☐ | random matched-numel | ☐ | ☐ |
| 2 | full reset (pos ctrl) | R_mmlu | both | ≈ 1.0 | ☐ | ☐ | — | n/a | ☐ |
| 2 | matched-numel random (null) | R_mmlu | both | ≈ 0.0 | ☐ | ☐ | — | n/a | ☐ |
| 2 | additivity (MLP+attn vs full) | ΣR_mmlu vs R_full | blank-image | sub-additive (¬H_distributed) | ☐ | ☐ | — | ☐ | ☐ |
| 2 | per-layer winning-module sweep | R_mmlu(layer) | blank-image | band concentration | ☐ | ☐ | random-layer | ☐ | ☐ |
| 2 | within-MLP top-N on MMLU | necessity gap | blank-image | gap > 0 | ☐ | ☐ | random-N + struct-shuffled-N | ☐ | ☐ |
| 1 | top-k vs random-in-span (onset) | R_cap | multimodal | top-k > in-span (H_subspace) | ☐ | ☐ | floor | ☐ | ☐ |
| 1 | in-span vs out-of-span | R_cap | multimodal | in-span ≥ out-of-span | ☐ | ☐ | floor | ☐ | ☐ |
| 1 | onset-rank seed stability (≥5) | R_cap mean±spread | multimodal | spread within tol | ☐ | ☐ | — | n/a | ☐ |
| 3 | targeted vs matched-numel random | R_restore | blank-image (P) | targeted > random (H_targeted) | ☐ | ☐ | matched-numel random | ☐ | ☐ |
| 3 | dose-response (param ladder) | R_restore(dose) | blank-image | monotone ↑ | ☐ | ☐ | matched-numel random | ☐ | ☐ |
| 3 | cheapest edit at 50%-gap | Π-touched | blank-image | ≪ full decoder | ☐ | ☐ | full-decoder | ☐ | ☐ |
| 2/12 | PG_10b module dissociation | R_mmlu | both | replicates Arm-2 sign | ☐ | ☐ | random matched-numel | ☐ | ☐ |

## §12 — Compute Budget (run-count / GPU-h on `pg`)

GPU-h / run-count only; no engineering-time estimates. All compute on AWS `pg` (Modal credits exhausted): `pg run infra.aws_pg.jobs.<module> --type p5.4xlarge,g6e.8xlarge --budget-min <m> --s3-prefix results/w14_<arm>/<name>`. p5 (1× H100-80GB) for training; g6e (1× L40S) for inference-only swaps. Weights sync from S3 (~3–4 min) + code tarball; self-terminating (EventBridge reaper + trap teardown, zero idle).

| Phase | Job(s) | Runs | GPU-h | Type |
|---|---|---|---|---|
| Preflight | `w11_preflight` | 1 | ~0.5 | g6e/p5 |
| Re-freeze controls | W11 controls (≥3 FLOOR seeds) + Arm-1 FLOOR/CEILING | 2 | ~1.5 | g6e |
| **Arm 2 (swap, no training) — project MDE first** | module reset (MLP/attn/full/random-numel) × 2 forward; layer sweep 13 conf-layers; within-MLP top-N on MMLU + struct-shuffle | ~30 swap-evals | ~4–6 | g6e |
| **Arm 1 (trained adapter)** | {top-k, in-span, out-of-span} × onset rank × ≥2 seeds + onset bracket ≥5 seeds + positive control + shuffle | ~21 train+eval | ~8–10 | p5 |
| **Arm 3 (graft, mostly no training)** | targeted-locus ladder + matched-numel + dose + T-lr/U/U-layer + direction-shuffle | ~10–15 graft-evals | ~4–6 | g6e (p5 if any train) |
| fp32 stability | winning cells | 2 | ~1.5 | p5 |
| External validity | PG_10b module dissociation | 2 | ~2 | p5 |
| **Total** | | **~60–70 runs** | **~22–28 GPU-h** | mixed |

**Arm 2 is the cheapest and is the project MDE — it runs first and alone answers the unifying question.**

---

**References (cite-verify gate: claim-level mapping verified, not just arXiv id).** Geva 2021 [2012.14913] (FFN key-value memories) · Geva 2022 [2203.14680] (FFN vocab-space concept promotion) · Dai 2022 [2104.08696] (knowledge neurons) · Meng 2022 ROME [2202.05262] (mid-layer MLP factual recall) · Meng 2023 MEMIT [2210.07229] (mass MLP editing) · **Hase 2023 [2301.04213] (localization ≠ editing — Arm-3 null-of-record)** · Imanov 2026 [2601.18699] (forgetting mechanisms: attention gradient interference, lower-layer susceptibility — H_attn prior; **⚠ UNVERIFIED — post-cutoff arXiv id surfaced by agent web-search; the H_attn prior does NOT depend on it, and it must pass the claim-level cite-verify gate (read the paper, confirm it says this) before it enters the result doc, or be dropped**) · LoRA [2106.09685] · Eckart–Young (SVD-truncation optimality). No citation enters any result doc without a claim-level verification pass.