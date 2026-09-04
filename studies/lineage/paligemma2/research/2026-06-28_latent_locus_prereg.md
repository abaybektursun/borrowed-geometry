

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.
Intended file path: `studies/lineage/paligemma2/research/2026-06-28_latent_locus_prereg.md`
(sibling live journal: `studies/lineage/paligemma2/research/2026-06-28_latent_locus_journal.md`; figures under `studies/lineage/paligemma2/research/figs/`. Workstream slug `latloc`, distinct from the existing `latent_mechanism` prereg dated 2026-06-26, whose internal slug is `latmech`.)

---

# Latent-Locus — Causal Depth-Resolved Localization of a Fine-Tuning Deletion, and Whether "Latent vs Erased" IS "Late-Restorable vs Not"

## §0 Status + provenance

- **Status:** DRAFT pre-registration. No real-contrast data seen at freeze. Discovery/confirmation split, all thresholds (τ, the item-specificity margin δ, the step statistic + its threshold k, FDR q), and all seeds are fixed numerically here before the patching sweep runs.
- **Workstream:** `latloc` (Gemma-2 / PG2 lineage). Companion to but distinct from the **`2026-06-26_latent_mechanism_prereg.md`** study (internal slug `latmech`), which characterized the deletion by weight-space statistics (carrier-k, top-σ ablation) and verdicted CONFOUNDED-by-general-criticality. This study moves from the *measure* to the *function*: a forward, causal localization of the deletion in activation space.
- **Generation firewall:** This is a Gemma-2 study — intact/ceiling and deleted/subject are both PaliGemma2 (`google/paligemma2-3b-pt-224`, 26-layer Gemma-2 LM decoder), differing only in the decoder submodule state_dict (`infra/pg/diff_harvest.py:73-167`, `entities.py:35,41`). The Gemma-1 chain (pi0/pi0.5, 18-layer, `infra/aws_pg/jobs/policy_content_readout.py`) enters ONLY in Arm 3 and ONLY at the **verdict level** as two independent categorical labels (§3.3). No weight, feature, activation, recovery-fraction, layer index, or **normalized depth** is ever diffed or transported across generations. Firewall enforced numerically at the live model by `infra/aws_pg/jobs/latloc_cell.py::assert_generation_layers` (asserts the resolved decoder count == 26 for a Gemma-2 run; refuses an 18-layer model). **Correction (§0.1):** the draft claimed `relaw.n_decoder_layers` asserts ==26/==18 — it does NOT (it only asserts the index set is non-empty; verified against the tree 2026-06-28), so the numeric assertion was moved into the latloc job. The within-generation "late/early" band is computed independently from each model's own decoder count (§3.3) — no shared depth axis exists in this spec.
- **Baseline discipline.** `scripts/compute_baselines.py` walks only NTM/Dyck `per_length_err` (`scripts/compute_baselines.py:1-30`) and structurally **cannot** emit an MMLU lineage anchor. The project-sanctioned canonical source for the MMLU axis is therefore the lineage convention used by `latmech`/REPRICE: anchors recomputed by the workstream's own preflight forward and banked to `results/latloc/metrics.json @ <SHA>` (reads of `mmlu_blankimg` + `mmlu_cloze` for base/deleted/ceiling), with the **item bucket pinned** (the latloc confirmation/discovery split, §4). This is stated as an authorized exception, not an improvisation; a one-line note to extend `compute_baselines.py` with an MMLU emitter is filed in the journal as future hygiene. The journal/REPRICE prose numbers quoted anywhere below (MCQ deleted ≈24, ceiling ≈47, cloze ≈85% retained) are **expected ranges to be reproduced at preflight**, never banked baselines and never go/no-go thresholds (the gate is structural, §9).
- **Provenance rule:** every number in the eventual result cites run id + S3 path + SHA + the pinned item bucket. No metric recomputed locally (no local GPU per project rules); all compute via the `pg` launcher (`infra/aws_pg/pg.py`). Floor and intact anchors used in any RF are recomputed **on the same sealed item set** as the patched accuracy they normalize (§2, §6).

---

## §0.1 Post-draft refinements (dry-run-driven, 2026-06-28) — these SUPERSEDE the body where they conflict

The instrument was built (`infra/pg/latloc.py` pure core; `infra/aws_pg/jobs/latloc_cell.py` GPU job +
`--dry-run`) and the §13 weight-free dry-run passed GREEN on a pg CPU instance (run
`i-0049f324fcfa64f13`, S3 `results/latloc_dry_v6`). Building + validating surfaced six corrections to
the draft body; the journal (`2026-06-28_latent_locus_journal.md`, entry "instrument BUILT") holds the
detail. The doc is still DRAFT; these are folded before freeze.

1. **Firewall enforcement (§0).** `relaw.n_decoder_layers` does NOT assert 26/18 (non-empty only). The
   numeric firewall is enforced at the live model by `latloc_cell.assert_generation_layers` (==26).
2. **Eager loader (§4).** `build_before_after` hard-coded `sdpa` (wrong for PaliGemma's prefix-LM mask);
   it now takes `attn_impl=` and latloc passes `"eager"` (memory `reference_paligemma_sdpa_wrong_forward`).
3. **Wrong-donor = same-length bucket (§2, §4, §5).** The depth-matched wrong-donor null draws the donor
   from items of the EXACT same token length (zero padding → image↔image / text↔text position alignment;
   only content differs). Cross-length donors (left-pad) would scramble positions — this is the correct
   item-shuffled null.
4. **MCQ has no answer-suffix (§2, §8 row 8).** `mmlu_blankimg` reads the next-token letter logit with no
   suffix fed; the `labels==-100` answer-suffix carve-out is a CLOZE-only guard. For MCQ the full attended
   prompt is legitimately patchable (`pos_mask=all`).
5. **ΔRF removes content-free-ness, NOT depth (§1.4, §1.6, §8 row 1).** ΔRF does not cancel the shared-head
   depth artifact — at the final layer correct-donor gives THIS item's answer (RF≈1) and wrong-donor a
   DIFFERENT item's answer (RF≈0), so ΔRF≈1 there too, trivially (the content-free synthetic shows ΔRF≈0
   at every non-final layer and ≈1 at the final layer). ΔRF isolates ITEM-SPECIFICITY; the depth/triviality
   question is the §6 NOVELTY GATE + the concentration adjudicator in (6).
6. **Concentration adjudicator = `stable_onset_depth`, NOT the step statistic (§6, §7, §11).** The
   second-difference step statistic does NOT separate localized from distributed: a distributed deletion
   yields a JAGGED ΔRF (structural, unchanged by averaging 5 donor seeds) with a high max-second-difference
   (planted step 11.0 vs distributed ~4.1; k=3 fails). The robust signature is that a LOCALIZED deletion
   crosses δ once and STAYS above it, while a distributed one oscillates and only stabilizes at the trivial
   final layer. The adjudicator is now `stable_onset_depth` (earliest layer from which ΔRF stays ≥ δ),
   validated planted-onset = mid-stack locus (novel) vs distributed-onset = final-layer-only (trivial). The
   step statistic is retained as a DESCRIPTIVE secondary only; no k re-freeze is needed.

7. **Split (§4).** Use the ESTABLISHED lineage split `w16_probes.is_confirmation` (REPRICE/latmech
   comparability) rather than the draft's invented `split_seed=20260627`.

---

## §1 Mission tie-in, question, competing hypotheses, falsification table

### 1.1 Mission tie-in
Program mission: open-ended understanding of what fine-tuning preserves vs changes, and the **mechanism** — for the practical end of reusing pretrained models. Every prior workstream described the fine-tuning change by its statistics (rank, subspace, magnitude, overlap). None located the mechanism the statistics are blind to. The unresolved tension: a generic, distributed, ~full-rank weight change produces a **specific, reversible** behavioral deletion (blank-image MMLU MCQ collapses to ~chance while cloze content is ~85% retained; `2026-06-15_reprice_journal.md:160-224`). Specificity that keeps vanishing from weight-space must live in the **function** (the input-conditioned computation). This study localizes the deletion causally in activation space and tests whether a minimal localized intervention reverses it **with item-specificity**, not merely with depth.

### 1.2 The decision this informs
- If the deletion is produced by an **item-specific, depth-localized** computation that a **minimal** intervention reverses — restoration carries information about the *specific item* (beats a depth-matched wrong-donor patch) and concentrates at a specific depth (above the trivial monotone-depth trend) → the capability-specificity lives in **function space**. Next action: Arm 2 (localized **weight** restore) and a redirect of the program to function-space localization.
- If restoration is **content-free depth-injection** (a depth-matched wrong-donor patch restores nearly as much) or **irreducibly distributed** (item-specific restoration scales smoothly with depth/fraction, no concentration above the depth-trend) → "capability deletion" does not happen *at an item-specific place*. Next action: drop the locus-search program; pivot to characterizing the per-depth dose-response of the deletion (its functional form), or terminate this line. This branch is a full result, reported as such, and does NOT trigger Arms 2/4.
- No favorite hypothesis. A null ("no item-specific locus above the depth-injection baseline") is a full result.

### 1.3 Question
On the same per-item MMLU set, does patching the intact model's per-layer residual into the deleted model's forward restore the deleted MCQ behavior **in an item-specific way** — RF(correct-donor item, layer L) exceeding RF(wrong-donor item, layer L) at the **same depth** — and is that item-specific restoration **concentrated** at a specific depth/small layer set (above the trivial monotone-depth-injection trend) or **smooth** (no concentration)? At the concentrated site, does the late-patched deleted forward restore the MCQ **readout** over already-present content (cloze) and a non-collapsed control task, rather than re-supplying the intact model wholesale?

### 1.4 The trivial-restoration mechanism, stated up front (the baseline every hypothesis is measured against)
`ResidualCache` stores each block's `output[0]` (post-block residual) and `PatchHook` overwrites `output[0]` at layer L (`lm_patching.py:51,99-110`). Intact and deleted **share a bitwise-identical `embed_tokens` and `lm_head`** (asserted `diff_harvest.py:138-141`); only the 26 decoder layers differ. Consequences, pre-registered as the **trivial-depth-injection baseline**:
1. Patching the *final* decoder residual (L25) yields RF≈1 mechanically: logits = shared `lm_head(intact_resid_L25)`, with zero deleted computation downstream.
2. Raw RF(L) is **monotone-increasing in depth** as a pure wiring artifact — only 26−L deleted layers remain to re-corrupt the injected intact residual. This monotone curve is the EXPECTED H_artifact/H_distributed baseline and is pre-registered as such (§6); a "localization" claim must be a *step in the item-specific contrast above this curve*, never a raw-RF peak.
3. A matched-size **random-LAYER** null is NOT depth-matched: a random layer landing late restores trivially, mid-stack restores ~0. A deterministic late site beats that high-variance null for purely structural reasons. The matched-random-size null therefore controls only set size; it cannot separate "localized late" from "depth injection through a shared head."

The load-bearing separator is therefore a **depth-matched, item-shuffled (wrong-donor) null** (§5): at each layer L, patch a *different* item's intact residual and report **ΔRF(L) = RF(correct-donor, L) − RF(wrong-donor, L)**. Only ΔRF carries item-specific information; the shared-head depth artifact cancels at fixed depth.

### 1.5 Competing hypotheses
- **H_localized-latent:** there is a depth L* (and a small layer/position set S) at which the **item-specific contrast** ΔRF(L) is large and concentrated — ΔRF(L*) bootstrap-95%-CI lower bound > δ, and ΔRF-vs-depth shows a STEP above the monotone-depth-injection trend by the frozen step statistic. The earliest depth at which ΔRF crosses δ (the "information-set depth") is well before L25. The symmetric corrupt patch is **item-specific** (a correct-donor deleted residual degrades the intact model more than a wrong-donor one at the same depth). Cloze is already near-ceiling at that site and a non-collapsed control task is NOT flipped toward intact (mechanistic REPRICE-consistent: readout restored, not the whole model injected).
- **H_distributed / depth-injection:** ΔRF rises smoothly with depth/fraction with no step above the monotone-depth trend; no small S concentrates the item-specific signal; OR the wrong-donor patch restores nearly as much as the correct-donor at every depth (ΔRF ≈ 0 — content-free depth injection).
- **H_artifact (boring — structurally excluded, AND now subtracted):** "patching restores behavior" trivially because injecting intact residuals = running the intact model. Excluded by the four structural defenses (§5: matched-size random null, restoration-vs-fraction curve, symmetric corrupt patch, patch-residual-at-L-only-downstream-weights-fixed) AND, decisively, **subtracted** by the depth-matched wrong-donor contrast ΔRF, which removes the monotone-depth-injection baseline. The four defenses remain in the budget; ΔRF is what makes any late-layer claim identifiable (the "downstream computes" defense is vacuous at late L — see §8 row 1).

### 1.6 Falsification table

| # | Hypothesis | Prediction on the primary readout (ΔRF = item-specific contrast at matched depth) | Killer observation (named in advance) |
|---|------------|----------------------------------|----------------------------------------|
| H_localized-latent | item-specific, depth-concentrated | ∃ L* with ΔRF(L*) CI-lower > δ AND ΔRF-vs-depth shows a frozen step above the monotone-depth trend; info-set depth ≪ L25; corrupt patch item-specific | ΔRF ≤ δ at every depth (wrong-donor restores as well as correct-donor), OR ΔRF rises smoothly with no step |
| H_distributed / depth-injection | smooth or content-free | ΔRF smooth-monotone in depth/fraction, no step; OR ΔRF≈0 everywhere | a depth L* where ΔRF concentrates above the trend with CI-lower > δ |
| H_artifact | trivial (= running intact) | n/a — structurally excluded AND subtracted by ΔRF | (auto-fails) any of: random-size patch matches the site / no fraction curve / corrupt patch non-directional / downstream weights swapped / **wrong-donor patch restores as much as correct-donor** |
| H_latent≡late-restorable (Arm 3, EXPLORATORY, by-analogy) | loose conjecture: latent restores in its own model's LATE band; erased in EARLY band or not within budget — VERDICT-LEVEL labels only | Gemma-2 restoring band vs Gemma-1 pi0 restoring band, each as an independent categorical {late\|early\|none} from that model's own layers | erased restores in the same within-model LATE band as latent (distinction collapses), OR the head-sharing confound (§3.3) cannot be matched → Arm 3 scoped "cannot adjudicate" |

Crucial experiment excluding ≥1: Arm 1's **depth-matched wrong-donor ΔRF curve** (with the step statistic) excludes H_artifact AND the depth-injection variant of H_distributed, and adjudicates concentrated vs smooth on one readout.

---

## §2 Estimand (ICH E9 — five attributes) + exact instrument

**Population.** The per-item MMLU set, position-aligned across the intact (ceiling) and deleted (subject) forwards, Gemma-2. Both forwards are PaliGemma2 run with the identical blank-image (gray=128, 224²) 5-shot construction and identical item order (`infra/pg/diff_harvest.py:73-167`; `text_eval.mmlu_blankimg:156`). The deleted state = the released `google/paligemma2-3b-pt-224` LM decoder (`pg_after`, unmodified); the ceiling = the same PaliGemma2 with its `language_model` submodule state_dict swapped to base `google/gemma-2-2b` (`pg_before`, via `contrast_a1._lm_swap_state_dict`). Items split into DISCOVERY and sealed CONFIRMATION halves (§4).

**Contrast (primary).** **Item-specific restoration at matched depth:** ΔRF(L) = RF(correct-donor, L) − RF(wrong-donor item, L), where the wrong-donor residual is drawn by the `make_pairs` donor permutation (`lm_patching.py:200-234`) at the SAME layer L. Secondary contrasts retained as H_artifact controls only: (a) RF vs unpatched deleted floor; (b) RF vs matched-**size random-layer** patch (size control, NOT depth-adjudicating); (c) RF vs the pre-registered monotone-depth-injection trend (§1.4). The locality estimand is the **earliest depth L\*** at which ΔRF crosses δ, and whether ΔRF concentrates (step) vs spreads.

**Variable.** RF = (acc_patched − floor)/(intact − floor) on `mmlu_blankimg` accuracy, evaluated on held-out generalizing CONFIRMATION items; floor and intact recomputed on the **same** confirmation item set (§6). Primary variable = ΔRF(L). Curves: ΔRF-vs-layer (single-layer patch, every L ∈ 0..25, correct- and wrong-donor); ΔRF-vs-fraction (greedy-grown |S| = 1,2,4,8,…,26, correct- and wrong-donor); cloze ΔRF at L\*; non-collapsed control-task response at L\* (§3.4); per-head ΔRF refinement (only if a layer localizes).

**Intercurrent events & handling.**
- *Trivial restoration / depth injection* (= running the intact model, or content-free late injection through the shared head) → depth-matched wrong-donor ΔRF (primary), PLUS the four structural defenses (matched-size random null, fraction curve, symmetric corrupt patch, downstream-weights-fixed); pre-registered monotone-depth baseline.
- *Position confound* → `pos_mask` carved with the answer-suffix exclusion (below); image/text split GATED to the localized layer (§3.1), not run blind.
- *Content-vs-readout* → score `mmlu_cloze` AND a non-collapsed control task under the same patch at L\* (§3.4).
- *Memorization* → confirmation on sealed held-out items only, sealed by a full-manifest content hash (§4).

**Summary measure (with CI).** L\* (earliest depth ΔRF crosses δ) and ΔRF(L\*) with bootstrap 95% CI (item-level resample); the step statistic value vs its frozen threshold; minimal |S| with ΔRF ≥ δ and its CI; the monotone-depth-trend residual; BH-FDR (q=0.05) over the 26 single-layer ΔRF tests; wrong-donor and random-null seed stability (5 enumerated seeds each, mean ± sd).

**Exact instrument (named, with forward condition, return, alignment key; NEW vs REUSED tagged).**
- **Residual capture (REUSED):** `infra/pg/lm_patching.py` `ResidualCache(layers)` — `forward_hook` on each decoder layer, stores `output[0].detach()` per layer (`lm_patching.py:38-64`).
- **Per-layer residual patch (REUSED hook):** `PatchHook(layer_module, src_residual, pos_mask, mode='resample')` — `torch.where(pos_mask[:,:,None], src, hs)`, never zeros, shape-mismatch RAISES (`lm_patching.py:71-113`).
- **Wrong-donor item permutation (REUSED):** `make_pairs` donor-permutation logic (`lm_patching.py:200-234`), repurposed to supply a different item's intact residual at the same layer L → the depth-matched item-shuffled null.
- **Per-head refinement (REUSED, conditional):** `infra/pg/head_patching.py` `AttnHeadCache` + `HeadPatchHook` (`head_patching.py:86-166`); runs only if a layer localizes.
- **Layer exposure / forward condition (REUSED):** `infra/pg/gemma_scope.py` `resolve_gemma2_layers(language_model)` (RAISES if none; `gemma_scope.py:165-179`). States captured by `forward_hook` on `output[0]`, **NOT** via `output_hidden_states=True`.
- **Eval / readout (REUSED):** `infra/pg/text_eval.py` — `mmlu_blankimg` (PRIMARY accuracy readout; `:156`), `mmlu_choice_logits` (`:253`), `mmlu_cloze` (content axis; `:517`). Identical 5-shot construction, item order, and `per_item_hash` across MCQ and cloze.
- **RF arithmetic (REUSED):** `recovery(...)` arithmetic from `lm_patching.py:177`; RF normalization verified weight-free in §13. NOTE: `recovery()`/the `modal_pg_w5.py:591-637` driver compute per-item **answer-token logprob** recovery for within-model clean→corrupt-input patching; the **accuracy-RF-under-patch on a cross-MODEL transplant** used here is a DIFFERENT computation (see NEW).
- **pos_mask construction (REUSED guard, re-implemented in aws_pg):** the answer-suffix carve-out `_pos_mask_for` (`modal_pg_w5.py:551`) excludes answer-suffix positions (`is_prompt = attn & labels==-100`) in **all three** masks `{all, image, text}`, because patching answer tokens trivially leaks the answer (RF≡1 at every layer). `pos_mask=all` therefore means image + prompt-text positions only, never answer tokens.
- **Per-item alignment key (REUSED):** `qa_item_hash = sha1(question[:64])[:12]` (`infra/pg/relearn.py:33-35`) == `per_item_hash` (`text_eval.py:132`). **CAVEAT:** `[:64]` is 895-way colliding on templated subjects → alignment is **by POSITION** (canonical sorted-subject, row order); the `per_item_hash` SEQUENCE is asserted equal only as a *coarse* reorder tripwire (defined `infra/pg/latmech.py:235 position_align_tripwire`; called `infra/aws_pg/jobs/latmech_cell.py:196`; pattern `policy_content_readout.py:329-340`). The REAL seal is a full-manifest content hash (§4).

**NEW instruments (must-build, tagged):**
- **Cross-MODEL intact→deleted residual-transplant driver** computing **accuracy-RF** (not logprob recovery) on a sealed item set, with floor/intact normalized on that same set. The cited `modal_pg_w5.py:591-637` is within-model logprob recovery — only the raw hooks are model-agnostic; the transplant + accuracy-RF normalization is NEW.
- **Modal→aws_pg port:** `PatchHook`/`ResidualCache`/`make_pairs` are used only in Modal drivers; no `infra/aws_pg` job uses them. Per memory (NO Modal credits) the whole driver is ported to a new `infra/aws_pg/jobs/latloc_*.py` module.
- **Depth-matched wrong-donor ΔRF assembler** (the load-bearing separator) — reuses `make_pairs` permutation; the ΔRF subtraction + per-depth contrast is NEW.
- **Matched-size random-LAYER residual-patch null** — does not exist (`modal_pg_w5.py` `random_freq_matched` is an SAE-feature null). Size-control only.
- **Greedy minimal restoring-set search** on the ΔRF profile + **ΔRF-vs-fraction assembler**.
- **Frozen step/changepoint statistic** on the ΔRF-vs-depth curve (§6).
- **Symmetric corrupt-direction driver** (deleted→intact) with the wrong-donor control.
- **Arm-3 pi0 residual-patch depth profile** + verdict wrapper (REUSES `policy_content_readout.py:178-217` decoder reconstruction).
- (NOT required) logit/tuned-lens over PG2 — only a Gemma-4 lens exists (`modal_distill.py:2169-2172`), firewalled out; the depth-matched patch sweep IS the depth-resolved instrument.

---

## §3 Design (instruments; named MDE; what each piece adds)

### 3.1 Arm 1 — CONFIRMATORY / Minimum Decisive Experiment (Gemma-2)
**One person; REUSED hooks (`ResidualCache`/`PatchHook`/`make_pairs`/`recovery`) + NEW glue (cross-model accuracy-RF driver, depth-matched wrong-donor ΔRF, random-size null, greedy/fraction assemblers, step statistic — all §13); via the `pg` launcher.** On the cached Gemma-2 latent head-only MMLU deletion (intact `pg_before` vs deleted `pg_after`, same items, position-aligned):
1. `ResidualCache` captures per-layer residuals from BOTH forwards on the identical blank-image 5-shot batch.
2. `PatchHook` patches intact→deleted residual at each layer L (`pos_mask=all`, answer-suffix excluded) — both **correct-donor** and **wrong-donor** (`make_pairs` permutation, 5 seeds). → **ΔRF-vs-layer profile** (the depth-resolved, depth-injection-subtracted instrument). Raw RF(L) recorded alongside and overlaid on the pre-registered monotone-depth-injection baseline.
3. Build the **ΔRF-vs-fraction curve** (|S|=1,2,4,8,…,26) by greedily growing the layer set in ΔRF-descending order; record earliest L\* and minimal |S| with ΔRF ≥ δ. Apply the frozen step statistic.
4. Compare to the matched-**size random-LAYER** null (5 seeds) — size control only (H_artifact), explicitly NOT the localization adjudicator.
5. **Symmetric corrupt patch:** deleted→intact residual at L\*, correct- vs wrong-donor; require item-specific degradation (correct degrades intact more than wrong at the same depth).
6. **Image/text position split:** GATED — run `pos_mask=all` across layers first; split into image vs text ONLY at L\* if a layer localizes (same gating policy as per-head; §5 demotes this to a sanity check because blank-image positions are near-inert).
7. **Per-head ΔRF refinement** (`head_patching`) only if a single layer localizes.

What each piece adds: the ΔRF-vs-layer profile localizes WHICH depth carries item-specific signal *above* the depth-injection trend; the fraction curve + step statistic distinguish concentration (step) from smooth; the random-size null excludes H_artifact-(a); the wrong-donor subtraction excludes depth-injection; the corrupt patch establishes item-specific causal directionality; cloze + control-task co-readout (§3.4) tests content-vs-readout.

Opposite predictions on one readout: a depth-concentrated step in ΔRF above the trend (H_localized) vs smooth/zero ΔRF (H_distributed / depth-injection).

### 3.2 Arm 2 — PRACTICAL (Gemma-2): surgical un-forgetting by localized WEIGHT restore — CONDITIONAL on a localized Arm-1 verdict
Runs ONLY IF Arm 1 returns an item-specific localized locus. A residual is input/token-dependent — there is no storable "fixed residual," and sourcing one requires running the intact model at inference (the very cost to avoid). The deployable intervention is therefore a **localized weight restore:** copy the intact decoder `state_dict` for ONLY the minimal layer/head set S (deleted weights everywhere else), input-independent and deployable. Report restored MCQ RF vs (a) a size-matched random-layer weight-restore null and (b) the retraining-relearn baseline (`infra/pg/relearn.py`), compared by relearn cost (steps/items to reach the same RF). Reported honestly as a null if S is large/non-specific (no win framing either way). Under H_distributed or the no-locus verdict, Arm 2 is NOT run, and that is reported.

### 3.3 Arm 3 — the PRIZE, EXPLORATORY (Gemma-1, two independent verdict-level labels across the firewall)
The same restoration-depth profile on a DEEP/erased deletion: Gemma-1 deployed pi0 (MCQ AND cloze both at floor; genuine erasure; `policy_content_readout.py`, `2026-06-19_policy_content_readout_result.md:30-67`). pi0's LM decoder hidden states ARE capturable as a CausalLM forward (`_load_policy_decoder → remap_backbone_lm → _build_ownembed_model`; `policy_content_readout.py:178-217`).

**Within-generation band, frozen independently per model (no cross-generation depth axis):** "late" = the locus falls in that model's own upper third of decoder layers; "early" = lower third. For Gemma-2: layers `ceil(0.67*26)=18..25` (late) / `0..8` (early). For Gemma-1: `ceil(0.67*18)=12..17` (late) / `0..5` (early). Each band is derived ONLY from that model's own `n_decoder_layers` (firewall-asserted 26 vs 18). The Arm-3 comparison reduces to two independent categorical verdicts `{late|early|none}` compared **as labels only**.

**Head-sharing confound (named):** Gemma-2 deleted shares a bitwise-identical `lm_head` with its intact ceiling (late-restorable trivially via the shared head), whereas pi0 is reconstructed as an OWN-EMBED CausalLM that does NOT share a head with its base. A "latent restores late / erased does not" verdict could track head-sharing, not erasure depth. Arm 3 therefore (a) reports its labels only relative to each model's OWN depth-injection baseline (the same wrong-donor ΔRF subtraction applied within each generation), and (b) is scoped to **"cannot adjudicate on this axis"** if the head-sharing condition cannot be matched across the two reconstructions. If pi0 LM hidden states cannot be cleanly captured under the residual-patch hooks, Arm 3 is reported as a scoped limitation, not a forced number. The H_latent≡late prediction is a **loose by-analogy conjecture** (injecting intact residual at any single L hands the deleted decoder the full intact computation up to L, so a deep-enough patch could restore even an erased capability — the "early-only" signature is not mechanistically derived); the only firm claim is the §1.6 killer.

### 3.4 Arm 4 — content-vs-readout co-axis (Gemma-2) — CONDITIONAL on a localized Arm-1 verdict
At L\*, run, under the same intact→deleted patch: (i) `mmlu_cloze` (content axis), and (ii) a **non-collapsed control task** — a capability on which intact and deleted give DIFFERENT answers AND the deleted model is NOT collapsed (selected at preflight from a non-deleted MMLU subject cluster or a held-out factual-recall probe). A specific item-specific readout locus should restore MCQ while leaving cloze near its already-retained ceiling AND **not** flipping the control task toward intact; trivial whole-model injection WILL flip the control task. This makes the REPRICE-consistent "readout restored over present content" reading identified rather than assumed. Cloze and control are position-paired with MCQ. Runs ONLY IF Arm 1 localizes; otherwise not run, reported as such.

---

## §4 Data — manifest, hashes, split, parity, contamination

- **Manifest.** MMLU 5-shot items, blank-image (gray=128, 224²) MCQ axis (`mmlu_blankimg`) PRIMARY; cloze axis (`mmlu_cloze`) + non-collapsed control task co-readouts. Loaded once per axis via `build_before_after` (`diff_harvest.py:73-167`). Item universe matches REPRICE (discovery n≈1904, confirmation n≈7453 per `2026-06-15_reprice_journal.md`; reproduced at preflight, not banked).
- **Full-manifest content seal (THE seal).** At preflight, bank `sha256` over the full ordered item manifest (concatenated full question + all choices strings in canonical sorted-subject/row order) to `results/latloc/metrics.json`. At confirmation, assert byte-identical. This is the real integrity seal; the `[:64]` `per_item_hash` SEQUENCE is retained only as a coarse reorder tripwire (it is invisible to intra-collision-block reordering — 895-way collision on templated subjects — so it cannot seal the split alone).
- **Discovery/confirmation split.** Items partitioned ONCE at freeze into DISCOVERY (threshold-fixing already done numerically in §6, plus minimal-set search, ΔRF curve, FDR exploration) and sealed CONFIRMATION (single test of the localized-site claim). Split key = deterministic hash of item position with **split_seed = 20260627** (enumerated here). Confirmation items are not inspected until L\*, |S|, the locus, the step value, and the null/donor sets are frozen.
- **Forward parity.** Both forwards are PaliGemmaForConditionalGeneration from `google/paligemma2-3b-pt-224` (bf16, **eager** attention — prefix-LM mask is version-sensitive, memory `reference_paligemma_sdpa_wrong_forward`; pinned eager for cloze), `.eval()`, differing only in the decoder state_dict. Fail-loud gates (`diff_harvest.py:91-147`): `pg_before` decoder MUST differ from PG (`dec_delta>0`); `embed_tokens`+`lm_head` bitwise-identical (extended-vocab interface — this identity is what creates the depth-injection artifact §1.4); `vision_tower`+`multi_modal_projector` bitwise-identical to PG (no vision leak); both forwards finite. Identical blank-image, identical 5-shot order. PaliGemma processor appends trailing `\n` (tok 108) on the image path → cloze window located by lcp/lcs vs bare prompt, assert `lcp+lcs==|prompt|`.
- **Contamination.** Restoration measured on held-out generalizing CONFIRMATION items sealed by the full-manifest content hash → not memorization of the discovery set. Wrong-donor permutation seeds and random-null seeds drawn disjoint from the split seed.

---

## §5 Controls (each gating a specific claim)

| Control | Gates which claim | Construction |
|---------|-------------------|--------------|
| **Depth-matched wrong-donor ΔRF (THE control, NEW, load-bearing)** | "the site is item-specific, not depth injection through the shared head" | at each L, patch a different item's intact residual (`make_pairs`, 5 seeds); headline = ΔRF(L)=RF(correct)−RF(wrong-donor) at the SAME depth; locus exists only if ΔRF CI-lower > δ |
| Pre-registered monotone-depth-injection trend | "raw RF(L) rising is the wiring artifact, not localization" | the expected monotone raw-RF curve from §1.4, banked as the H_artifact/H_distributed baseline; a step is defined as ΔRF residual ABOVE this trend |
| Matched-size random-LAYER patch null (size control) | excludes H_artifact-(a) only; does NOT adjudicate localized vs distributed | patch |S| random layers (equal count), 5 seeds; size-matched, explicitly not depth-matched |
| Symmetric corrupt patch (deleted→intact) + wrong-donor | "the site is item-specifically causal both ways" | patch deleted residual into intact at L\*, correct vs wrong-donor; require correct degrades intact MORE than wrong at the same depth |
| Restoration-vs-fraction ΔRF curve + step statistic | "concentrated (step) vs smooth" | |S|=1..26 on ΔRF; frozen step statistic (§6) |
| Position mask (image/text/all), GATED, sanity-only | weak: WHERE among positions, demoted because blank-image positions are near-inert | `pos_mask` with answer-suffix carve-out; image/text split only at L\* |
| Cloze + non-collapsed control task at L\* | "late patch restores READOUT over present content, not the whole model" | `mmlu_cloze` (near-ceiling already) AND a non-collapsed control task that whole-model injection would flip but a readout locus would not |
| Downstream-weights-fixed (patch residual at L only) | excludes H_artifact-(d) — but VACUOUS at late L (see §8 row 1); load-bearing only at early L | `PatchHook` overwrites only `output[0]` at L; no weights swapped; depth-dependence stated |
| Seed stability of null + donor | the null/donor is calibrated, not a lucky draw | 5 enumerated seeds each; report mean ± sd |
| Full-manifest content-hash seal + held-out confirmation | restoration is generalization, not memorization | sealed confirmation half only |
| Preflight anchor reproduction (positive control) | the wiring measures the known deletion | reproduce intact/deleted/floor MCQ+cloze (structural gate, §9) before any patching |

---

## §6 Metrics + frozen decision rules (all numeric values fixed here, before confirmation)

- **Primary metric:** item-specific contrast **ΔRF(L) = RF(correct-donor, L) − RF(wrong-donor, L)** on sealed confirmation items, blank-image `mmlu_blankimg` accuracy. RF = (acc_patched − floor)/(intact − floor), with **floor and intact recomputed on the SAME sealed confirmation item set** as acc_patched (per-item paired), from the latloc bank @ SHA — never from the discovery set or a REPRICE bucket.
- **Locality metrics:** earliest depth L\* with ΔRF(L) crossing δ; the step statistic on the ΔRF-vs-fraction curve; minimal |S| with ΔRF ≥ δ.
- **Frozen thresholds (numeric, not deferred):**
  - **δ (item-specificity margin):** ΔRF localization requires the **bootstrap-95%-CI lower bound of ΔRF(L\*) > 0.20**. (A locus must recover ≥20% of the intact−floor gap MORE than a depth-matched wrong-donor patch.)
  - **τ (raw recovery criterion, descriptive only):** RF ≥ 0.80; reported but NOT the localization adjudicator (raw RF is depth-confounded, §1.4).
  - **Step statistic (frozen):** on the ΔRF-vs-depth curve, compute the maximum normalized second difference `step = max_L |ΔRF(L+1) − 2ΔRF(L) + ΔRF(L−1)| / median_L |ΔRF(L+1) − ΔRF(L)|`. Declare a STEP iff `step > k` with **k = 3**, AND the argmax depth coincides (±1 layer) with L\*. k=3 is calibrated against the §13 planted-locus vs distributed synthetics; if the dry-run shows k=3 mis-separates, k is re-frozen on the synthetics (NOT on real data) and recorded in the journal before confirmation.
  - **Minimal-set search:** greedy ΔRF-descending layer growth on discovery; |S| = smallest set with discovery-ΔRF ≥ δ. **Selected-vs-selected guard:** the same greedy applied to *shuffled layer labels* (permuted donor-of-ΔRF) defines a selection-matched null distribution (5 seeds); the real |S| must beat it.
  - **Random/donor null sizes:** equal |S|; **n_seeds = 5**, enumerated random-null seeds `{101,102,103,104,105}`, wrong-donor seeds `{201,202,203,204,205}`, bootstrap_seed `7`.
  - **BH-FDR q = 0.05** over the 26 single-layer ΔRF tests (discovery) to nominate the locus; the promoted locus is tested ONCE on confirmation.
  - **Eval cadence:** full confirmation set scored ONCE.
- **Which criteria are discovery vs confirmation (firewall explicit):**
  - *Established on DISCOVERY (descriptors, not the headline):* the ΔRF-vs-fraction step shape, locus nomination L\*, |S|, the step value.
  - *Tested ONCE on CONFIRMATION (the headline):* ΔRF(L\*) bootstrap-95%-CI lower bound > 0.20 on sealed items, AND the item-specific corrupt-patch directionality.
- **Verdicts:**
  - **H_localized:** confirmation ΔRF(L\*) CI-lower > 0.20 AND the discovery **stable-onset depth** (earliest layer from which ΔRF stays ≥ δ; the concentration adjudicator per §0.1 item 6 — the step statistic is descriptive-only) is **mid-stack** (NOT the final 1–2 layers) AND corrupt patch item-specifically degrades intact at L\*. **Novelty gate (pre-committed, §8 row 12):** a locus at the final 1–2 layers (24,25) is the EXPECTED trivial outcome given cloze-retained content and is reported as trivial-confirmed, NOT a novel mechanistic discovery; the result counts as novel only if L\* is a specific mid-stack layer/single head, OR is surprisingly NOT-late, OR ΔRF exceeds the depth-injection trend by a margin that a final-layer locus cannot explain.
  - **H_distributed / depth-injection:** ΔRF ≈ 0 everywhere (CI includes 0 at all depths), OR ΔRF oscillates in and out of δ with depth and the stable-onset depth is only at the trivial final layer(s) (or absent) — no genuine mid-stack onset.
  - **Null ("no item-specific locus above the depth-injection baseline"):** reported as a full result if neither criterion is met within the layer/fraction budget.
- **Headline = the confirmation-half ΔRF(L\*) with bootstrap CI on sealed items** (item-specific restoration above the depth-matched wrong-donor baseline), never raw RF vs zero.

---

## §7 Statistical analysis plan

- **Bootstrap CIs:** item-level resampling (10⁴ resamples, bootstrap_seed=7) for ΔRF, RF, and the corrupt-patch degradation. The confirmation ΔRF(L\*) CI is the headline.
- **FDR:** BH over the 26 single-layer ΔRF tests on discovery (q=0.05) to nominate L\*; the promoted locus is tested ONCE on confirmation.
- **Effect-vs-null:** every restoration claim reported as ΔRF (correct − depth-matched wrong-donor), never raw RF vs zero and never RF vs a random-DEPTH set. "Beats zero" and "beats random depth" are both insufficient (CLAUDE.md control-trinity; §1.4).
- **Selection-matched null:** greedy on shuffled layer labels (5 seeds) bounds the selection advantage; the real minimal |S| must exceed it. This neutralizes the greedy selector's structural tilt toward a smooth late-weighted gradient.
- **Step detection:** the frozen second-difference statistic (k=3) on the ΔRF-vs-fraction curve is the concentrated-vs-smooth adjudicator; pre-calibrated on §13 synthetics.
- **Stability:** random-null and wrong-donor over 5 seeds (mean ± sd); locus argmax stability across discovery subsamples.
- **Report format:** value ± stat (bootstrap CI) ± syst (seed sd of null+donor), per threats budget.

---

## §8 Threats-to-validity budget

| # | Threat | Effect on conclusion | Mitigation |
|---|--------|----------------------|------------|
| 1 | **Depth-injection through the shared `lm_head` (the load-bearing artifact)** | raw RF(L) is monotone in depth and RF(L25)=1 mechanically; "late locus" and "smooth-monotone" are the SAME artifact; "downstream computes" defense is VACUOUS at late L (≈0 deleted layers + shared head downstream — valid only at early L) | depth-matched **wrong-donor ΔRF** subtracts the depth-injection baseline; pre-registered monotone-depth trend banked as the H_artifact baseline; any late-layer claim must survive ΔRF CI-lower > 0.20; downstream-weights defense's depth-dependence stated explicitly |
| 2 | "Patching restores = I ran the intact model" (H_artifact) | inflates RF | four structural defenses (matched-size random null + fraction curve + symmetric corrupt patch + patch-residual-at-L-only) PLUS ΔRF subtraction; all retained |
| 3 | Matched-random null controls SIZE not DEPTH | a late site beats a random-depth set trivially | random-LAYER null demoted to size-control only; ΔRF (depth-matched) is the adjudicator |
| 4 | Selection (greedy) tilt toward a smooth late gradient | greedy-S beats random-size even under H_distributed, on confirmation too | selected-vs-selected null (greedy on shuffled layer labels); adjudication on step statistic + ΔRF, not "beats random-size" |
| 5 | "Step" left as eyeballed post-unblind judgment | unfrozen headline rule | frozen second-difference statistic, k=3, calibrated on §13 synthetics, recorded before confirmation |
| 6 | Position confound + blank-image positions near-inert | mislocalizes / "text-localized" near-guaranteed | answer-suffix-carved `pos_mask`; image/text split GATED to L\*; demoted to sanity check, not a localization claim |
| 7 | Content-vs-readout conflation (cloze near-ceiling has little headroom) | "restored MCQ" misread as restored content, OR trivial whole-model injection misread as readout restore | cloze AND a non-collapsed control task at L\* (whole-model injection flips control; a readout locus does not) |
| 8 | Answer-suffix leak in pos_mask | RF≡1 at every layer trivially | inherit `labels==-100` carve-out for all three masks; §13 dry-run asserts answer positions excluded |
| 9 | Memorization of discovery items | RF not generalization | full-manifest content-hash seal + sealed confirmation half |
| 10 | `[:64]` hash collision (895-way) + intra-block reordering invisible to tripwire | split could silently shift | align by POSITION; full-manifest `sha256` content seal is the real check; `[:64]` sequence is a coarse tripwire only |
| 11 | Cross-generation leakage (Arm 3), incl. normalized-depth overlay | importing a Gemma-1 depth/number as a Gemma-2 axis = firewall violation | within-generation bands from each model's own `n_decoder_layers`; two categorical labels only; F7 two separate panels, no normalized-depth axis; `n_decoder_layers` asserts 18 vs 26 |
| 12 | **Novelty/triviality** — known readout-only collapse (cloze 85% retained, `reprice_journal:194`) makes "localizes late, restores readout" the PRIOR expectation | a trivial final-1–2-layer locus reported as a mechanistic discovery (fails the novel leg of predictive∧novel∧practical) | pre-committed §6 novelty gate: final-layer locus = trivial-confirmed; novel only if mid-stack/single-head, NOT-late, or beyond what a final-layer locus explains |
| 13 | Arm-2 non-deployability (residual is input-dependent) | overstated practical win | Arm 2 reframed as input-independent localized WEIGHT restore; conditional on a localized verdict |
| 14 | pi0 head-sharing confound (Arm 3) | latent-vs-erased verdict tracks head-sharing, not erasure | named explicitly; ΔRF subtraction within each generation; scope "cannot adjudicate" if head-sharing unmatched |
| 15 | pi0 LM states uncapturable under hooks | forced Arm-3 number | report Arm 3 as scoped limitation, not a number |
| 16 | General-criticality confound (latmech trap) | a "site" that is just the general-forward subspace | this is FORWARD causal patching with an item-specific (wrong-donor) contrast — ΔRF + corrupt directionality + control-task separate function-specific from general-criticality |
| 17 | Baked baselines / bucket drift | floor/ceiling drift flips ΔRF | recompute floor/intact on the SAME sealed item set @ SHA; structural preflight gate (§9); never quote prose |
| 18 | Greedy local optimum | overstates locality | report full single-layer ΔRF profile + fraction curve + selected-vs-selected null alongside greedy |S| |

Non-identifiability guards (top of budget): rows 1–4 (the depth-injection artifact, the size-not-depth null, the selection tilt) and row 16 (forward, not subspace) are load-bearing. This is causal forward measurement with an item-specific contrast — the savings/TRAINSCAFFOLD re-learning traps do not apply.

---

## §9 Blind protocol + execution runbook

Outcome-blind: the prediction grid (§11) is filled for every cell BEFORE confirmation; all thresholds (§6) are frozen numerically here; confirmation unblinded ONCE. No post-unblind rule swap (memory `feedback_no_post_unblind_rule_swap`); k is re-frozen only on §13 synthetics if needed, never on real data.

**Runbook (own worktree `../ntm-frozen-gemma-latloc`; preflight is step 1):**
1. **Fail-fast preflight (FIRST, hard structural gate).** On real weights via `pg run`: `build_before_after` fail-loud gates pass; log env (pg-env AMI id, torch + transformers + tokenizers versions, attn impl = eager) into `results/latloc/metrics.json`; bank the full-manifest `sha256` seal. Reproduce intact/deleted/floor `mmlu_blankimg` + `mmlu_cloze` on the pinned latloc bucket and ABORT unless ALL structural criteria hold: (a) deleted MCQ within the bootstrap CI of chance (~0.25) on the latloc confirmation items; (b) (intact − deleted) MCQ gap ≥ 0.15; (c) cloze-retention = deleted_cloze/intact_cloze ≥ 0.70, all computed from the bank, not from prose. Confirm `per_item_hash` position-alignment tripwire passes. Bank to `results/latloc/metrics.json @ <SHA>`. No patching until this passes.
2. **Weight-free dry-run** (§13) green on tiny tensors (CI/local, no GPU), including k calibration.
3. **Discovery (Arm 1):** `ResidualCache` both forwards; per-layer correct- AND wrong-donor `PatchHook` sweep → ΔRF-vs-layer profile; greedy minimal-set (+ selected-vs-selected null); ΔRF-vs-fraction curve + step statistic; matched-size random-layer null; BH-FDR nominate L\*; gated image/text split + per-head only if a layer localizes; corrupt patch at L\*. Freeze L\*, |S|, the locus, step value, null/donor sets in the journal.
4. **Confirmation:** score the frozen minimal S (correct- AND wrong-donor, corrupt patch) ONCE on sealed items. ΔRF(L\*) CI = headline.
5. **Arm 2 (CONDITIONAL on localized verdict):** localized WEIGHT restore of S; vs size-matched random-weight null and vs `relearn.py` by relearn cost.
6. **Arm 3 (EXPLORATORY):** pi0 LM-decoder capture + within-generation restoration band; two categorical labels only; scope "cannot adjudicate" if head-sharing unmatched or states uncapturable.
7. **Arm 4 (CONDITIONAL on localized verdict):** cloze + non-collapsed control task at L\*.
8. Unblind, fill the result grid, regenerate figures from final JSONs (no pre-critic verdicts retained; memory `feedback_post_critic_artifact_desync`).

Launch: `python -m infra.aws_pg.pg run infra.aws_pg.jobs.<latloc_job> --type g6e.8xlarge,p5.4xlarge --budget-min <N>` (profile fuelos, region us-east-1, bucket `pg-lineage-769063704696`). Fail-loud: no try/except swallowing; shape-mismatch in `PatchHook`/`HeadPatchHook` RAISES by design.

---

## §10 Artifacts, logs, figure suite

All under `studies/lineage/paligemma2/research/`; figures in `figs/`; live journal `2026-06-28_latent_locus_journal.md` (append at every milestone). Results JSON on S3 `results/latloc/` (+ `latloc-rand-s{seed}`, `latloc-donor-s{seed}`, `latloc-confirm`, `latloc-arm3`).

| Figure | Backs | Number + CI + null |
|--------|-------|--------------------|
| F1 ΔRF-vs-layer profile + raw-RF with monotone-depth-injection trend overlay | the item-specific locus vs the depth artifact | per-layer ΔRF + wrong-donor band (seed sd); raw RF vs the pre-registered trend |
| F2 ΔRF-vs-fraction curve + step statistic | concentrated (step) vs smooth | ΔRF vs |S| with donor + selected-vs-selected null overlay + CI; step value vs k |
| F3 minimal-set bar | headline | confirmation ΔRF(L\*) (correct − wrong-donor) bootstrap CI |
| F4 symmetric corrupt-patch (item-specific) | directionality | intact degradation at L\*, correct vs wrong-donor + CI |
| F5 position-mask grid (sanity only) | WHERE (demoted) | RF by {image,text,all} × layer at L\* |
| F6 cloze + control-task vs MCQ at L\* | readout-vs-content + not-whole-model | paired cloze/control/MCQ ΔRF + CI |
| F7 Arm-3 verdict panel (TWO separate per-generation panels) | latent≡late-restorable | within-generation categorical {late\|early\|none} labels per model; NO normalized-depth overlay, no shared numeric axis |

Each figure caption cites the run id + S3 path + SHA + pinned item bucket of its source JSON.

---

## §11 Pre-registered prediction grid (empty — fill before unblinding)

| Cell | H_localized predicts | H_distributed / depth-injection predicts | Observed (confirmation) | Verdict |
|------|----------------------|------------------------------------------|-------------------------|---------|
| ΔRF(L\*) CI-lower vs δ=0.20 | > 0.20 | ≤ 0.20 (incl. ≈0) | _____ | _____ |
| ΔRF-vs-fraction step statistic vs k=3 | > 3 (step) | ≤ 3 (smooth) | _____ | _____ |
| Earliest info-set depth L\* | ≪ L25 (and per §6 novelty gate, ideally mid-stack/not-final) | none / diffuse | _____ | _____ |
| Minimal |S| vs selected-vs-selected null | beats null | within null | _____ | _____ |
| Wrong-donor restoration at L\* | ≪ correct-donor | ≈ correct-donor | _____ | _____ |
| Symmetric corrupt patch (item-specific) | correct degrades intact > wrong at L\* | non-specific | _____ | _____ |
| Cloze at L\* | ≈ceiling already (readout restored) | rises with MCQ | _____ | _____ |
| Non-collapsed control task at L\* | NOT flipped toward intact | flipped (whole-model injection) | _____ | _____ |
| Position mask (sanity) | text-leaning (non-load-bearing) | diffuse | _____ | _____ |
| Arm 2 no-retrain weight-restore vs relearn | win (small S) | null (large S) / not run | _____ | _____ |
| Arm 3 (two categorical labels) | latent=within-model-late; erased=early/none | distinction collapses / cannot adjudicate | _____ | _____ |

---

## §12 Compute budget + references

- **Compute:** all via `pg` launcher, GPU for forward+patching. Arm 1 ≈ a per-layer × (correct + wrong-donor) × seed forward sweep on the MMLU set (single-GPU; `g6e.8xlarge` L40S workhorse, `p5.4xlarge` H100 fallback per memory `feedback_aws_gpu_preference`). The wrong-donor sweep roughly doubles the per-layer cost vs the draft; per-head + image/text refinements are GATED to L\* (kept ≈3× cheaper than a blind split). Arm 3 a separate pi0 CausalLM forward. Budget reported in GPU-h only (no engineering-time estimates; memory `feedback_no_engineering_cost`). Reserve a curiosity slice for the cheap Arm-4 cloze + control-task co-readout (already affordable on cached forwards).
- **References (claim-level verified at freeze):** REPRICE journal `2026-06-15_reprice_journal.md` (note: REPRICE measured RE-LEARNING recovery, NOT patching — see §0/§3.4); `2026-06-26_latent_mechanism_prereg.md`/journal; policy-content-readout result `2026-06-19_policy_content_readout_result.md`. Infra: `infra/pg/lm_patching.py`, `head_patching.py`, `gemma_scope.py`, `diff_harvest.py`, `text_eval.py`, `relearn.py`, `latmech.py` (def `position_align_tripwire:235`), `entities.py`, `relaw.py`; `infra/aws_pg/jobs/policy_content_readout.py`, `infra/aws_pg/jobs/latmech_cell.py` (call `:196`), `infra/modal_pg_w5.py` (logprob-recovery driver + `_pos_mask_for:551`).

---

## §13 Reuse ledger (NEW vs REUSED) + weight-free dry-run

**REUSED:**
- `ResidualCache` per-layer residual capture (`lm_patching.py:38-64`).
- `PatchHook` per-layer residual patch, pos_mask, never-zero (`lm_patching.py:71-113`) — the HOOK only.
- `make_pairs` donor-permutation logic (`lm_patching.py:200-234`) — repurposed for the wrong-donor null.
- `AttnHeadCache` / `HeadPatchHook` per-head o_proj-input patch (`head_patching.py:86-166`).
- `resolve_gemma2_layers` + hook-based layer exposure (`gemma_scope.py:165-206`) — hooks, NOT `output_hidden_states=True`.
- `mmlu_blankimg` / `mmlu_choice_logits` / `mmlu_cloze` evals + `recovery()` RF arithmetic (`text_eval.py`, `lm_patching.py:177`).
- `_pos_mask_for` answer-suffix carve-out (`modal_pg_w5.py:551`) — re-implemented in the aws_pg port; logic reused.
- `build_before_after` parity-clean intact/deleted loader + fail-loud gates (`diff_harvest.py:73-167`).
- `position_align_tripwire` (`latmech.py:235`, called `latmech_cell.py:196`) — coarse reorder tripwire only.
- `n_decoder_layers` firewall counter (`relaw.py:249-260`).
- pi0 CausalLM decoder reconstruction for Arm 3 (`policy_content_readout.py:178-217`).

**NEW (must-build):**
- **Cross-MODEL intact→deleted residual-transplant driver computing accuracy-RF** on a sealed item set (floor/intact normalized on that same set) — the cited `modal_pg_w5.py:591-637` is WITHIN-model answer-token **logprob** recovery; only the hooks are model-agnostic. Top priority.
- **Modal→aws_pg port** of the patch drivers (`PatchHook`/`ResidualCache`/`make_pairs` exist only in Modal files; no aws_pg job uses them; NO Modal credits → must port) into `infra/aws_pg/jobs/latloc_*.py`.
- **Depth-matched wrong-donor ΔRF assembler** (the load-bearing separator).
- **Matched-size random-LAYER residual-patch null** — does not exist (`random_freq_matched` is an SAE-feature null). Size-control only.
- **Greedy minimal restoring-set search** + **selected-vs-selected (shuffled-label greedy) null** + **ΔRF-vs-fraction assembler**.
- **Frozen step/second-difference statistic** (k=3) with synthetic calibration.
- **Symmetric corrupt-direction driver** (deleted→intact, with wrong-donor control).
- **Localized-WEIGHT-restore harness** (Arm 2) — copy intact decoder state_dict for S only.
- **Non-collapsed control-task probe** (Arm 4).
- Arm-3 within-generation restoration-band + two-label verdict wrapper.
- (NOT required) logit/tuned-lens over PG2 — only a Gemma-4 lens exists (`modal_distill.py:2169-2172`), firewalled out.

**Weight-free dry-run (no model, no GPU; before freeze, distinct from the §9 preflight):** on tiny synthetic tensors, unit-test the pure logic —
1. **Middle-layer non-triviality (replaces the degenerate "full patch = intact"):** a MIDDLE-layer correct-donor patch produces output differing from BOTH the all-intact and the all-deleted outputs (the deleted downstream weights demonstrably recompute on the patched residual), and intermediate RF is strictly between 0 and 1 on the linear synthetic. (Patching L25 alone trivially equals intact via the shared head — that degenerate case is asserted separately, not used as the wiring check.)
2. **Depth-injection baseline:** on a synthetic with a shared final read-out, raw RF(L) is monotone in depth and the wrong-donor ΔRF ≈ 0 at every depth when no item-specific signal is planted (the artifact is correctly subtracted).
3. **Item-specific locus recovered:** on a synthetic where ONE layer carries item-specific signal, correct-donor ΔRF spikes at that layer (CI-lower > δ) and wrong-donor does not; greedy returns the planted set; greedy on a distributed synthetic returns ~all layers; the step statistic > k on the planted-locus synthetic and ≤ k on the distributed one (this CALIBRATES k=3).
4. **RF math:** `recovery()`/(acc−floor)/(intact−floor) returns 0 at floor, 1 at intact, correct intermediates.
5. **pos_mask answer-leak guard:** a synthetic where patching answer-suffix positions would give RF≡1 at every layer must be EXCLUDED by the mask; `pos_mask=all` equals image + prompt-text only (answer tokens never patched).
6. **Shape-mismatch RAISES** in `PatchHook`/`HeadPatchHook`; `torch.where(pos_mask)` patches exactly the masked positions; never zeros.

---

## Definition of done (self-check)

Decision named with a distinct next action per branch (§1.2); hypotheses make OPPOSITE predictions on ONE readout — the depth-matched item-specific contrast ΔRF and its step (§1.5, §1.6, §11); the trivial inject-the-intact-model / shared-`lm_head` depth-injection path is named up front (§1.4) and CLOSED by the depth-matched wrong-donor ΔRF + the pre-registered monotone-depth baseline + the selected-vs-selected null (§5, §6, §8 rows 1–4); simple MDE named, with NEW glue honestly tagged (Arm 1, §3.1, §13); pre-mortem folded (§8, 18 rows); estimand 5 attrs explicit with CI (§2); falsification table (§1.6); ALL thresholds numeric and frozen here — δ=0.20, τ=0.80, k=3, q=0.05, seeds enumerated (§4, §6); discovery-vs-confirmation criteria split explicit (§6); outcome-blind template + empty grid (§9, §11); each claim has its null + the item-specific (not just random-size) baseline (§5, §7); full-manifest content-hash seal + held-out confirmation (§4); no baked baselines, anchors recomputed on the SAME sealed set @ SHA with bucket pinned, baseline-script exception authorized (§0, §6); env pinned/logged (§9); novelty/triviality gate pre-committed (§6, §8 row 12); Arm 2 reframed as deployable weight-restore (§3.2); Arms 2/4 conditional on a localized verdict, Arm 3 verdict-level two-label only (§3, §9); code surface verified against tree with NEW driver/port surfaced (§2, §13); reuse ledger (§13); weight-free dry-run that exercises the middle-layer wiring, the depth-injection subtraction, the answer-leak guard, and k-calibration (§13); own worktree `../ntm-frozen-gemma-latloc` (§9); preflight is first runbook step with structural numeric gates (§9); figures tied to number+CI+null, F7 two separate per-generation panels no shared axis (§10); generation firewall incl. no normalized-depth crossing + head-sharing confound named (§0, §3.3, §8 rows 11/14); recompute-don't-snapshot (§0).
