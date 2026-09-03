# RE-EXPRESS — pre-registration (v2, post-adversarial-critic)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> ## ⛔ AMENDMENT 2026-06-17 (post-G0-preflight): generative keystone VOID → pivot to causal "use" proxy
>
> The §9.1 GPU preflight on real weights **killed the generative ARM-G keystone before any
> confirmation contrast** — the disciplined success of the grader-validity gate, on control data,
> $0 idle. Findings (artifact `2026-06-17_reexpress_production_gap.json`; journal milestones 4–9):
> 1. **gen-into-4-options is construct-invalid for this model class.** On the blank-image forward the
>    base LM (which ranks 48% MCQ) produces **0%** answer content (decoded_raw = document-continuation
>    / degeneration, case b/c). On the **text-only** forward it produces real content (case a), but
>    only **17–19%** correct (two blind judges, **κ=0.942**) vs **52.5%** recognition (MCQ) — a matcher
>    fix recovers paraphrase/format misses but **cannot close** the gap.
> 2. **The gate that decided = construct strength, not statistical power.** Pre-registered criterion:
>    the production axis carries the had→lost "usable-knowledge" claim only if base-production ceiling
>    ≥ `φ`·recognition; `φ=0.7` (lenient `φ=0.5` also). Observed **0.32–0.36 < φ → FAIL.** (The §6
>    power gate is the wrong arbiter — it clears at n≈14k and would rubber-stamp a thin axis.)
> 3. **RESULT (banked, scoped):** for base gemma-2-2b, free **production** of MMLU answers (~17%, two
>    blind judges κ=0.94) is **~1/3 of recognition** (~52.5%), **before any fine-tuning**.
>    **Consistent-with** (NOT a novel instance of) the known generative–discriminative /
>    recognition>production gap ("models know more than they say"; ELK framing) — **methodological**
>    value (it killed the generative readout + bounds §5.1), not a headline; claim-level cite-verify
>    owed before any write-up (no fabricated IDs).
> 4. **Pivot:** the **LM causal proxy (ARM-C on PG-2) is SKIPPED** — not the next step (gated
>    NOT-RUNNABLE on W9-scalar-level certification; REPRICE already established the PG-2 recognition-
>    locus, so it is redundant). Next = **RESEARCH_INDEX §5.1: the VLA own-embed readout** (π0/π0.5,
>    Gemma-1), resolving VLAT's deleted-vs-co-adapted confound. **Caveat (carried):** §5.1 own-embed is
>    a **recognition** readout — it answers deleted-vs-co-adapted, NOT usable-vs-not; given
>    production ≪ recognition even on the base, §5.1 must report "recognition survives under own-embed,"
>    not over-claim "knowledge survived." **Firewall:** the Gemma-2 production-gap number is not
>    transported to Gemma-1. Deleted-checkpoint confirmation **untouched / not unblinded**.
>
> Everything below is the **pre-preflight v2 design**, retained as the record of what the gate tested
> and killed. The four-axis instruments (`mmlu_gen2opt`/`mmlu_freegen` + the cloze/MCQ PORTs) and the
> weight-free dry-run remain valid and landed; only the *generative keystone's role as the confirmatory
> "use" readout* is withdrawn. The production<recognition gap (§above) is the LM gate's actual yield.

**When the LM decoder is fine-tuned from base Gemma-2-2b into PaliGemma-2, does the resulting drop in free-standing text-QA reflect loss of the knowledge, or collapse of the readout that expresses it — and if the latter, where does the knowledge live and how cheaply can the readout be re-attached?**

> **Role (refactored).** This is **gate G1 of the REUSE program** (`../2026-06-17_reuse_program_charter.md`): its purpose is to **validate the production "use" instrument** that every deletion-vs-suppression claim — LM here, and the mission-central π0/π0.5 VLA arm (A1/A2) — depends on, and to clear the program's internal contradiction (blog "deletion" vs REPRICE). It is **not** the program headline. Fork: instrument valid → port the production readout to the VLA; invalid → fall back to causal-ablation as the "use" proxy. Only ARM G is confirmatory; the original ARM C/R/X/I are subsumed by the program's A1/A2/A3 + the §13 amendment.
>
> **Status.** PRE-REGISTRATION, **not yet frozen**. v2 incorporates an adversarial critic pass (3 lenses; `tasks/wdro7drss.output`) and a substrate re-audit against the **freeze worktree** (`ntm-frozen-gemma-reexpress @ 3ba3998`). Freeze tag `reexpress-prereg@<SHA>` stamped at G0 after: the named ports land in this worktree, the weight-free dry-run passes, the power gate passes, and a second harness-critic clears. Branch `ntm-frozen-gemma-reexpress` off `main@3ba3998`.
>
> **Construct correction (v2, BLOCKER‑grade).** The released `paligemma2-3b-pt-224` ("`pg_after`") is a vision‑pretraining checkpoint whose **native** text‑QA is already at chance — it is *not* a model that demonstrably had, then lost, free‑standing text‑QA. So the program does **not** claim "fine‑tuning deleted a capability in pt‑224." It claims, and measures, the **had→after transition of the LM decoder itself**: the **"before"** is `pg_before` (the PG‑2 body with its LM decoder = base `google/gemma-2-2b`, which *does* have text‑QA), the **"after"** is `pg_after` (same body, fine‑tuned decoder). The primary readout is the **per‑item base→after drop** on identical items through one instrument. "Deletion vs readout‑collapse" is adjudicated on that documented drop, never on an absolute floor comparison alone.
>
> **Construct correction 2 (v2, BLOCKER‑grade).** The keystone is read on a **construct‑matched** readout: **generation‑into‑4‑options** (generate freely, then grade by which of the 4 supplied candidate strings the generation matches) — identical 4‑option construct to cloze/MCQ, varying **only** production‑vs‑ranking. Open‑vocabulary strict‑EM is a labelled **secondary** axis. This removes the production‑≫‑recognition confound that would otherwise over‑determine any free‑gen deficit.
>
> **Provenance rule (binding, #6).** No number here is authoritative; every baseline/ceiling/floor/bar is **recomputed from its artifact at analysis time** and cited `source @ SHA`. Numbers below are *pointers to verify at freeze*.
>
> **Generation firewall (binding).** PG‑2 = Gemma‑2 (26L, `google/gemma-2-2b`); PG‑1/π0 = Gemma‑1 (18L, `google/gemma-2b`). Never numerically diff/pool/transport a threshold across the two. (ARM X / ARM I are post‑G amendments, §13.)
>
> **Parents.** REPRICE (`../ntm-frozen-gemma-reprice/.../2026-06-15_reprice_{prereg,journal}.md`); W17 (`results/w17/metrics.json @ w17-recovery-surface-prereg@0e71d06`); invariant‑core (`../ntm-frozen-gemma-{invcore,invtriv,invfunc}`); conceptual lessons (`.../2026-05-31_conceptual_lessons.md`); W4/W9 (`results/w4_lm_drift/`, `results/w4_crosscoder/`, `2026-05-29_w9_diffsae_result.md`).

---

## 0. Why this program (mission tie‑in)

Mission (`project_mission_reframe.md`): understand what fine‑tuning preserves vs rewrites, and the mechanism, for cheap reuse. Claimed‑result bar (CLAUDE.md §Epistemics, `project_success_criteria.md`): **predictive ∧ novel ∧ practical**; the bar gates what we **assert**, not what we **explore**.

Two readings of the same phenomenon are in tension, and it gates every downstream "preserved/lost" claim:
- **PG‑2 blog:** *genuine deletion* — the LM lost free‑standing text‑QA; W4/W9 "green checks" falsely read "preserved."
- **REPRICE (sealed confirmation, n=7453):** at t=0 the **content‑recognition** axis (cloze) is largely **retained** (cloze t=0 ≈33.61 of a ≈39.76 ceiling, ≈85% of the dynamic range) while the **MCQ‑letter** axis is at chance (≈24.05); on relearning, MCQ recovers `+0.807 [0.744,0.871]` while cloze does not move (`−0.494 [−0.842,−0.228]`); H_head supported. *(Verify from `../ntm-frozen-gemma-reprice` `studies/lineage/paligemma2/research/reprice_steps_confirmationB.json` + the confirmation/preflight bank @ reprice SHA — confirmation‑half, distinct from the gate‑1 smoke slice MCQ≈28.9 / cloze≈36.0.)* So REPRICE is a **recovery‑cost + recognition‑locus** result, not by itself a clean "readout collapse" — and it is a **recognition** finding.

The genuinely open question is therefore whether that **recognition‑retention survives a PRODUCTION readout**. REPRICE's content axis is a **soft, recognition‑only** instrument: cloze is a 4‑candidate ranking with a ≈39.8 ceiling (chance 25) — a ≈5‑pt drop in a ≈14‑pt window — and by the program's own creed (use ≠ decodability) a ranking is *decodability*, not *use*. This program supplies the missing **production** readout, holds the construct fixed, pins the had→after transition, and lands truth whichever way it falls: either invert the headline with construct‑matched + causal evidence, or self‑correct REPRICE's content‑retention as a recognition artifact that production does not support.

---

## 1. Question, competing hypotheses, falsification table

**Decision.** Whether the LM fine‑tune *loses the knowledge* (re‑scope every "preserved/lost" claim; blog stands) or *rewrites the readout with knowledge retained* (invert; reuse = restore the readout). Different next actions ⇒ a real experiment.

| ID | Hypothesis | Core claim (construct‑matched gen‑into‑4‑options axis, before=base‑LM vs after; t=0 recognition = cloze) |
|---|---|---|
| **H_loss** | Knowledge loss | The fine‑tune reduced the *knowledge*: gen‑into‑4‑options drops base→after to the chance/format floor, **and** the t=0 recognition axis (cloze) is **also** at floor. Knowledge unrecoverable on both production and recognition. |
| **H_readout** | Readout/interface collapse | Knowledge retained and **usable**: gen‑into‑4‑options preserved after (≥`τ_G`·base on base‑answerable items, above chance/format floor), the **MCQ‑letter** axis at chance (after‑MCQ upper‑95%‑CI ≤ floor band), and the base→after drop **concentrated in the letter readout** (`δ_LC`>0, §6). |
| **H_softaxis** | Recognition‑only retention (production fails) | Recognition survives but production does not: t=0 cloze recognition retained (REPRICE: ≈33.61 vs ≈39.76 ceiling) **yet** gen‑into‑4‑options drops to the chance/format floor. Operationally → same action as H_loss (retract the inversion), but a distinct mechanism (recognition ≠ usable). |

**Falsification table.**

| Hypothesis | Killed by |
|---|---|
| **H_readout** | gen‑into‑4‑options after **not** ≥ `τ_G`·base on base‑answerable items **OR not** separated from the chance/format floor **OR** `δ_LC` (letter‑drop − content‑drop, paired) lower‑95%‑CI **not** > the frozen `δ_LC*` edge **OR** after‑MCQ **not** ≤ floor band. (Separation from the *random‑init knowledge floor alone is NOT sufficient* — §6.) |
| **H_loss** | gen‑into‑4‑options preserved after (≥ `τ_G`·base, above chance/format floor) — usable knowledge survives. |
| **H_softaxis** | gen‑into‑4‑options after ≫ chance/format floor (production survives → not recognition‑only). Distinguished from H_loss by the t=0 recognition axis: cloze‑retained‑but‑production‑floored ⇒ H_softaxis; cloze‑also‑floored ⇒ H_loss (§6 discriminator). |
| **ARM‑C: H_carrier** (necessity) | ablating the *certified*‑preserved feature set hurts content production no more than a count/density/decoder‑norm/residual‑norm‑matched random feature set (after the parity + FVU gates). Runs **only if** the §6 feature‑level certification gate passes; else ARM C is reported NOT‑RUNNABLE. |
| **ARM‑R: H_cheap** | restoration of the MCQ‑letter readout to `τ_R`·ceiling requires ≳ the W17 16k budget after the fit gate excludes under‑optimized rungs. (Exploratory; W17 bar is discovery‑half, §6.) |

---

## 2. Estimands (ICH E9 + named instrument)

Per‑item alignment is **by POSITION** in `(sorted‑subject, row)` order; `per_item_hash = qa_item_hash = sha1(question[:64])[:12]` (`relearn.py:33`) is a **reorder tripwire only** (≤895‑way collisions; `reprice_unblind.py:28‑32`), HALT on mismatch (`reprice_cell.py:119`).

### ARM G — readout‑vs‑knowledge gate (the Minimum Decisive Experiment; **confirmatory**)

- **Population.** MMLU test items (`cais/mmlu`, `all`, n≈14,042; `text_eval.py:28`) restricted to the **grader‑INDEPENDENT headline set**: items the **base‑LM ceiling (`pg_before`) answers on the construct‑matched gen‑into‑4‑options readout** (defining the universe by the construct, not by the open‑vocab grader, to break circularity). Discovery/confirmation by hash parity (`w16_probes.py:186/190/194`).
- **Contrast.** **before** = `pg_before` (PG‑2 body, LM decoder = base `gemma-2-2b`; vision/projector/**embed_tokens/lm_head kept PG‑2's**, `diff_harvest.build_before_after:73,104‑147`) vs **after** = `pg_after` (released `paligemma2-3b-pt-224`, `:94‑96`) vs **two floors** (§5). The **per‑item base→after drop** is a primary readout. **Chimera caveat (binding):** `pg_before` pairs a base‑Gemma decoder with PG‑2's *fine‑tuned extended‑vocab (257,216‑row) embed/lm_head* — an interface mismatch that could depress the before‑ceiling and inflate apparent retention. **Frozen preflight gate (§9.1):** measure text‑QA on standalone `gemma-2-2b` vs the `pg_before` chimera on the same 4‑option construct; require `chimera ≥ (1−ε_chim)·standalone` (`ε_chim` frozen on discovery); on failure, re‑define the before‑ceiling as standalone `gemma-2-2b` **or** VOID the keystone. "Base ceiling" in §6 = whichever model passes this gate, named at G0.
- **Variable.** Per‑item correctness `c_i ∈ {0,1}` on **four paired axes**: (P) gen‑into‑4‑options [**keystone**], (S) open‑vocab strict‑EM, (M) MCQ‑letter, (Z) cloze — all in the same blank‑image forward, position‑paired.
- **Intercurrent events.** Degenerate items dropped by the same model‑free filter as cloze (`degenerate_cloze_filter`, PORT). Degenerate/non‑terminating generations: pre‑registered handling (count as incorrect; count reported).
- **Summary.** Per‑axis base→after retention with **paired cluster‑bootstrap** 95% CI; the keystone statistic is the after‑level on (P) relative to base and floors (§6).
- **Instruments (NEW).** `mmlu_gen2opt` (keystone): blank‑image gray=128 forward (parity with `mmlu_blankimg:156`), greedy `generate(do_sample=False)`, truncate at first newline/marker, then map the decoded text to one of the 4 supplied candidate strings by normalized containment (NEW pure `_match_to_option`), correct iff matched=gold. **No‑match policy (frozen, binding):** when max containment over the 4 options = 0 (generation matches none — e.g. a bare letter or a no‑overlap paraphrase), the item is scored **incorrect** and flagged `unmatched`; **tie‑break** (two options tie) = score incorrect, flagged `tie`. The **unmatched‑rate is banked as a diagnostic** with a frozen ceiling `U_max` (on discovery): if base‑LM `unmatched‑rate > U_max`, gen‑into‑4‑options has silently degenerated toward open‑vocab EM (re‑importing the production≫recognition confound) and the **keystone is VOID** — re‑scope the matcher and re‑freeze. (`_match_to_option` tuned on discovery only.) `mmlu_freegen` (secondary): same decode, strict normalized‑EM vs gold (NEW `_normalize_answer` + `_free_gen_em`). Both bank `per_item/per_item_hash/decoded_raw(sample)`. The decode loop is **NEW** (only `_boot_ci:140` reused from `e4_capability.py`; its `_generate:84‑99` requires a real image and is not reused).

### ARM C — causal necessity certificate (PG‑2; **exploratory by default; confirmatory only if §6 certification gate passes**)

- **Runnability gate (binding).** ARM C runs **iff** the feature‑level certification gate (§6) passes. W9 established **scalar‑level** agreement only ("NOT a feature‑level match," `2026-05-29_w9_diffsae_result.md:7‑8,67`); the W4 drift json banks **counts, not a per‑feature preserved‑index array**; the W9 cross‑instrument figure is **deferred**. **Default at freeze: ARM C is NOT‑RUNNABLE as a causal certificate** and is removed from the IFF novel+mechanism leg unless the gate clears.
- **Population.** Items where `pg_after` gen‑into‑4‑options is correct (knowledge present), confirmation half.
- **Contrast.** Ablate the certified‑preserved SAE feature set (L20) vs a **count/density(L0)/decoder‑norm/residual‑norm‑removed‑matched** random feature set, during the text forward of (P)/(M)/(Z) on `pg_after`.
- **Variable / Summary.** Per‑item Δ(gen‑into‑4‑options) under preserved‑ablation minus matched‑random, paired cluster‑bootstrap CI, normalized per‑unit‑FVU‑damage if the FVU‑match gate fails.
- **Instrument.** `SteeringHook` ablate‑mode (never‑zero; resample/mean floor; `lm_steering.py:167‑287`) via a **NEW text‑path driver**; preserved set recomputed via `classify_latents:283`; matched null = `select_latent_sets:57` freq‑match **EXTENDED** to feature‑space norm/density; FVU gate `gemma_scope.fvu:209` / `c5_measure (modal_pg_c5.py:122)`; frozen Gemma‑Scope `gemma-scope-2b-pt-res` L20/16k.
- **Scope (binding).** Claim = **necessity vs matched‑random**, *not identity*. "Carrier" language licensed only if necessity **and** the §6 sufficiency probe both pass.

### ARM R — readout re‑expression cost (PG‑2; **exploratory; single instance, NO law**)

- **Contrast.** Restoration of MCQ‑letter from `pg_after`, via (a) a **0‑shot/format‑bypass** no‑train arm (`mmlu_choice_logits`/`mmlu_blankimg`/`mmlu_gen2opt` at `n_shots ∈ {0,1,2,5}` + prompt variants, no training; co‑measured on **both** letter and content axes — a bypass lifting letter but not content is labelled head‑only) and (b) a **transition‑bracketing ladder** `K ∈ {1000,2000,3000,4000,6000,8000}` + the W17 **16k bar**, fixed r=512 (`relearn.DEFAULT_RANK`), `--alpha` passed **explicitly** (`make_adapter` α=1.0; W17 α=2r — never diff CE floors). *(v2 fix: the previous `K∈{16,64,256,1000}` ladder sits entirely at chance per W17 — n64=24.79, n256=24.74, n1000=25.0; transition is 1000→4000→16000. The ladder must bracket it.)*
- **Intercurrent.** Rungs failing the **per‑rank fit gate** (final‑epoch letter‑CE > ln4 − `m`, `m` frozen on discovery) are discarded **before** the cost comparison; optionally fit‑gate‑adaptive ("add rungs until two consecutive fit‑gate‑passing rungs straddle `τ_R`·ceiling").
- **Summary.** Cost **curve** per K with random‑adapter + shuffle‑label null bands; content‑axis cost uses `recovery_fraction` (floor‑aware), **not** `recovery_cost` where floor>`τ_R`·ceiling (report `frac_undef`). **No law** (n=1).
- **Bar caveat (binding).** The W17 16k bar (≈43.01% @ `discovery_grid_bucket/.../pg_cap_r512_n16000_s1337_bucket`) is a **DISCOVERY‑half** number → the cheap‑vs‑16k comparison is **exploratory** unless re‑derived on this program's confirmation controls; recompute at use, never transcribe.

### Ports / NEW substrate — see §12 (the freeze worktree lacks the content‑axis + cost machinery).

---

## 3. Design — the MDE and gating DAG

- **MDE = ARM G**, read on the **construct‑matched gen‑into‑4‑options** axis: one eval of before(base‑LM) vs after vs floors, paired per item across all four axes. Decides the keystone.
- **Gating DAG:**
  ```
  G0  ports land in reexpress + weight-free dry-run + fail-fast preflight + POWER GATE (freeze blocked unless pass)
       └─► ARM G (MDE, confirmatory) ──FAIL(H_loss/H_softaxis)──► STOP: retract REPRICE inversion; deletion stands.
               │PASS (H_readout: knowledge usable)
               ├─► ARM C  [exploratory; runs only if feature-level certification gate passes]
               └─► ARM R  [exploratory; single instance, no law]
       (post-G exploratory amendment, §13)
               ├─► ARM X  per-lineage generality (named capabilities; firewalled)
               └─► ARM I  run invfunc (PG-1 causal sibling); cross-link qualitative only
  ```
- **Simplicity (#11).** Only ARM G + its controls are confirmatory in this freeze. ARM C is exploratory unless its gate clears; ARM R is exploratory; ARM X and ARM I are a separate, named post‑G amendment (§13) — they are corroboration the keystone does not need to land.

---

## 4. Data

- **Manifest.** `cais/mmlu` config `all`, test (n≈14,042) for eval, dev (5 shots/subject) for exemplars. Content‑hash splits at G0; record sizes + `datasets` revision.
- **Splits.** Discovery (`is_discovery`, hash%2==0, `w16_probes.py:186`), sealed confirmation (`is_confirmation:190`), grid‑subset (`is_grid_subset:194`). All graders/thresholds/normalizations tuned on **discovery only**.
- **Forward parity.** All four axes in the **same blank‑image gray=128** forward. Verify blank‑image `generate` produces well‑formed completions at preflight; **fail loud** if degenerate. Text‑only is labelled sensitivity only.
- **Contamination.** Compute a per‑item proxy (base verbatim‑completion / answer‑string perplexity) on discovery; **pre‑register the percentile cut** (e.g. drop the top‑decile most‑memorizable) and stratum sizes; **headline = low‑contamination stratum**, full set as labelled sensitivity (fixed before unblind, not chosen after).

---

## 5. Controls

**Two floors, frozen on control data, primary floor pre‑committed:**
1. **Knowledge floor (primary "gone").** Full‑decoder random‑init (`diff_harvest.build_random_after:237`, exists in reexpress; gate `floor_blank acc ≤ 35`). *(The single‑mid‑layer `reinit_lm_layer_` — `w16_probes.py:128`, **reprice‑only, PORT** — is a labelled **partial‑damage** control only, not the knowledge floor.)* A held‑out‑of‑pretraining synthetic‑MMLU floor is a labelled sensitivity **only if** its generator is added to the NEW ledger; otherwise omitted.
2. **Chance/format floor.** Content‑masked exemplar‑only prompt — isolates residual format/n‑gram priors. **The keystone band keys off this floor** (residual format priors clear the knowledge floor trivially; §6).

**Control trinity per arm:**
- **ARM G.** Positive = knowledge floor (production must collapse there); the **load‑bearing null = chance/format floor**; shuffle = label‑shuffled exemplars. **Grader‑validity gate (binding):** base‑LM gen‑into‑4‑options must recover ≥ `G_min` × base MCQ on the headline set (`G_min` frozen on discovery; default 0.80) — else the keystone is **VOID for all hypotheses**.
- **ARM C.** Positive = partial‑damage lobotomy (PORT `reinit_lm_layer_`) must hit content production; null = matched‑random feature set; **selection‑norm parity gate** (`δ_norm`); **FVU‑matched** gate (`δ_fvu`, else per‑unit‑FVU‑damage normalization); **artifact control** (ablating equally‑active knowledge‑irrelevant format/position features must NOT hit production). Exclude dead/ultra‑high‑freq features (discovery).
- **ARM R.** Null = random‑adapter (`make_adapter` random); shuffle = `shuffle_labels` (PORT) (must not show the restore); per‑rank fit gate (above); pin+log torch/CUDA, gate the freeze on reproducing the W17 r512 CE floor under that stack; recipe/LR sweep at the cheap rank (§6 rule).

---

## 6. Metrics + frozen decision rules (all numbers set on discovery before the confirmation contrast)

**ARM‑G keystone rule (conjunctive; symmetric; every edge a frozen number).** On the construct‑matched gen‑into‑4‑options axis (P), headline set, base ceiling = the model passing the §2/§9.1 chimera gate:
- **H_readout supported iff ALL of:** (i) after‑level lower‑95%‑CI > **chance/format floor** band upper edge; (ii) after‑level ≥ `τ_G`·base‑ceiling on base‑answerable items (`τ_G` frozen on discovery; do **not** import REPRICE's 0.85 — re‑derive); (iii) **letter‑concentrated drop:** `δ_LC` = (per‑item base→after drop on MCQ‑letter) − (drop on content P), paired; **lower‑95%‑CI(`δ_LC`) > `δ_LC*`** (`δ_LC*` frozen on discovery); (iv) **after‑MCQ collapses:** after‑MCQ‑letter upper‑95%‑CI ≤ the chance/format floor band (matches the §1 prose). **Separation from the random‑init knowledge floor alone is explicitly NOT sufficient.**
- **H_loss vs H_softaxis (discriminator, executed):** when (i) fails (production at floor), read the **t=0 recognition axis (cloze)**: **H_softaxis** iff cloze t=0 is **retained** (cloze after‑level lower‑95%‑CI > chance/format floor band) while P is at floor; **H_loss** iff cloze t=0 is **also** at floor. (Both → same action: retract the inversion; distinct mechanism.)
- **Separation‑band formula (frozen):** "gone threshold" = upper bound of the chance/format‑floor paired‑bootstrap 95% CI; "separated" requires the relevant CI bound to clear it.
- **Grader‑validity (binding, symmetric VOID):** if base gen‑into‑4‑options < `G_min`·base‑MCQ on the headline set, **OR** base `unmatched‑rate` > `U_max` (§2), the keystone is **VOID for H_readout AND H_loss AND H_softaxis** — re‑scope and re‑freeze; no verdict.
- **Cross‑grader stability (binding):** the keystone verdict must not flip across the **three deterministic graders** {gen‑into‑4‑options (primary), strict‑EM, contains}. Unstable → **ambiguous, no headline**. *(An LLM‑judge is a labelled sensitivity arm only — NOT in the binding set, to avoid a noisy grader voiding a clean deterministic verdict; if reported it carries a frozen model id + prompt + self‑consistency check, §12.)*
- **Power gate (binding, blocks the freeze; `M_pt` externally anchored).** `M_pt` is **not** a free number: `M_pt` = the frozen **chance/format‑floor separation‑band width** (the minimum base→after effect on P the keystone must resolve) — stated as a formula, not tuned. Freeze is blocked unless the design reaches **MDE ≤ `M_pt` at power ≥ 0.8** on REPRICE per‑item cells (`reprice_steps_confirmationB.json`). The "restrict to high‑dynamic‑range subjects" fallback must be a **pre‑registered named subject list frozen on discovery**, not chosen after the power number.

**ARM‑C rule.** Runs only if **feature‑level certification gate** passes: recompute `classify_latents` on discovery → frozen preserved‑set rule → **cross‑instrument feature‑level agreement** (paired diff‑SAE ↔ crosscoder, e.g. matched‑decoder cosine / Jaccard ≥ `A_min` at BH‑FDR) → bank the index array as an artifact. If absent/failing → **ARM C NOT‑RUNNABLE**, removed from the IFF leg. If runnable: H_carrier (necessity) supported iff Δ(production, preserved) − Δ(matched‑random) > 0 at BH‑FDR **after** selection‑norm parity (`|Δdecoder‑norm|/pooled‑sd ≤ δ_norm`) and FVU‑match (`|ΔFVU| ≤ δ_fvu`, else per‑unit‑FVU normalization) pass. **"Carrier"** licensed iff necessity **and** sufficiency (steering recovers ≥ `S_min` of the ablation deficit); else "necessary contributor (not sufficient)." `δ_norm, δ_fvu, A_min, S_min` frozen on discovery.

**ARM‑R rule.** H_cheap supported iff a fit‑gate‑passing arm restores the letter axis to `τ_R`·ceiling at budget ≪ 16k **and** is not head‑only by the content axis. The 16k bar comparison is valid only if the cheap‑rank recipe/LR sweep found no recipe clearing the fit gate at lower budget. Report the curve; **single instance, NO law**.

---

## 7. Statistical analysis plan

Paired cluster‑bootstrap 95% CI (unit=item, cluster=subject where stratified), seed 1337 logged. BH‑FDR (`lm_feature_drift.bh_fdr:268`, q=0.05) per confirmation family; k fixed in advance; confirmation estimate is the headline (winner's curse). Pre‑freeze power analysis on `../ntm-frozen-gemma-reprice/.../reprice_steps_confirmationB.json` (the binding §6 power gate; `M_pt` = the frozen separation‑band width, §6). No law fit until ≥3 firewall‑separated points (post‑G).

---

## 8. Threats‑to‑validity budget (folded from the red‑team + critic)

| # | Arm | Threat | Mitigation (where bound) | Sev |
|---|---|---|---|---|
| C0a | G | **Subject never had the capability** (pt‑224 native MMLU ≈chance) → "after at floor" is a never‑had null, not deletion. | Construct reframed to base‑LM(before)→after on identical items; H_readout requires a documented base→after letter‑axis drop (§6 iii); construct renamed in header. | BLOCKER→bound |
| C0b | G | **Production≫recognition** confound: open‑vocab EM is a different construct than 4‑option axes. | Keystone read on **construct‑matched gen‑into‑4‑options** (same candidate set; only readout differs); strict‑EM secondary (§2). | BLOCKER→bound |
| C0c | G | **Grader is the experiment / circular headline set / unquantified gate.** | Grader‑independent headline set (construct‑matched); numeric `G_min`; symmetric VOID; cross‑grader stability binding (§5,§6). | BLOCKER→bound |
| C0d | G | **Strong‑inference asymmetry** — H_readout wins on residual format priors via the knowledge floor. | H_readout conjunctive on chance/format floor + `τ_G`·base + `δ_LC` letter‑axis‑drop + after‑MCQ≤floor; knowledge‑floor separation alone insufficient (§6). | MAJOR→bound |
| T3 | G | **Dynamic‑range / power** on the soft axis. | Binding power gate blocks freeze unless MDE ≤ `M_pt` @ power 0.8; named subject‑restriction list (§6). | HIGH→bound |
| T4/T5 | G | Forward parity; MMLU contamination. | Blank‑image generate verified at preflight (fail‑loud); pre‑registered contamination percentile cut, low‑contamination headline (§4). | MED |
| C0e | C | **ARM C not‑runnable** (W9 scalar‑level, preserved index unbanked, cross‑instrument deferred). | Default NOT‑RUNNABLE; feature‑level certification gate with numeric `A_min`; removed from IFF leg unless it clears (§2,§6). | BLOCKER→bound |
| T7/T8/T9 | C | Necessity≠identity; matched‑null magnitude confound; SAE/FVU artifact. | Necessity‑only scope; matched feature‑null + `δ_norm` parity + `δ_fvu` FVU‑match + artifact control; sufficiency `S_min` gates "carrier" (§5,§6). | HIGH→bound |
| C0f | R | **Ladder in the dead zone** (old K all at chance). | Ladder re‑bracketed `{1000..8000}`+16k, fit‑gate‑adaptive (§2). | BLOCKER→bound |
| T10 | R | Under‑optimization vs capacity (r≤64 at ln4; reprice r=64 recovered — torch numerics). | Numeric fit margin `m`; torch/CUDA pinned at G0 + freeze gated on reproducing W17 CE floor; recipe sweep as a rule (§5,§6). | HIGH→bound |
| T11/C0g | R | Wrong bar / n=1 "prediction"; W17 bar is discovery‑half. | Cost curve + null bands; W17 bar labelled DISCOVERY → cheap‑vs‑16k exploratory; "single instance, NO law" (§2,§6). | MED |
| T12 | R | 0‑shot bypass = contamination/format recall. | Co‑measure bypass on letter AND content; head‑only label; contamination‑stratified; shuffle floor must not show it (§2). | MED |
| #13 | all | **Reuse‑ledger doesn't resolve in the freeze worktree** (content‑axis + cost machinery reprice‑only; `reinit_lm_layer_` reprice‑only; wrong line numbers). | PORT bucket with source SHA; ports land + tested at G0; all file:line re‑grepped against reexpress at freeze (§12,§9). | BLOCKER→bound |

Unrunnable mitigations are disclosed as limitations, not hidden.

---

## 9. Blind protocol + runbook (strict order)

1. **G0 / port + pin + preflight (first).** Copy the PORT functions (§12) from `../ntm-frozen-gemma-reprice @ <SHA>` into this worktree; re‑grep **every** cited file:line against reexpress (scripted, not by hand). Resolve+pin entity SHAs via `verify_entities (entities.py:92)`. Pin+log torch/CUDA. Reproduce known numbers on real weights: base‑LM text MMLU ≈ published, REPRICE deleted‑ckpt cloze t=0 ≈ pointer, W17 r512 CE floor under the pinned stack; verify blank‑image `generate` well‑formed. **Chimera‑ceiling parity gate:** standalone `gemma-2-2b` vs `pg_before` chimera text‑QA, require `chimera ≥ (1−ε_chim)·standalone` (§2) — on failure, before‑ceiling = standalone or keystone VOID. **Gate the freeze tag on all preflight + the chimera gate + the §6 power gate passing.**
2. **Weight‑free dry‑run (before any GPU).** Unit‑test pure logic on tiny tensors: `_normalize_answer`, `_free_gen_em`, `_match_to_option`, `_score_cloze_window` (PORT), positional cross‑axis alignment vs `qa_item_hash`, `degenerate_cloze_filter` (PORT), `ladder_subset` nesting, `recovery_fraction/recovery_cost/bootstrap_cost_ratio` (PORT) planted‑fraction recovery, ARM‑C ablation‑mask idempotency + matched‑random draw parity + `fvu`, the partial‑damage single‑layer reinit invariant (PORT). Add tests under `infra/pg/tests/` (none cover the SAE/steering substrate today).
3. **Controls before contrast.** Compute base ceiling + both floors + grader‑validity + power on **discovery**; freeze graders, normalization, and every contract number: `τ_G, τ_R, δ_LC*, G_min, U_max, ε_chim, m, δ_norm, δ_fvu, A_min, S_min`, the separation band, and the contamination cut. `M_pt` is the anchored separation‑band formula (§6), not a tuned number. Log all in the journal and the §11 grid.
4. **Predictions before unblind.** Fill §11 predictions, dated, in the journal.
5. **Unblind once** per arm on sealed confirmation; fill the grid 1:1.
6. **Critic‑before‑belief.** Second harness critic before freeze; result critic before any claim. Fail loud — no `try/except` swallowing, no synthetic fallbacks, no null spun as signal.

**Journal:** `studies/lineage/paligemma2/research/2026-06-17_reexpress_journal.md`, append every milestone, predictions before unblind. **Compute:** AWS `pg` (L40S/r‑family, zero idle). Own worktree.

---

## 10. Artifacts, logs, figures

`metrics.json` / `controls.json` / per‑item parquet (4 axes paired) / `run.log` + `events.jsonl` / GPU‑h per stage / artifact registry (figure→script+input‑hash+DISCOVERY/CONFIRMATORY tag). Figures (number+CI+null, null overlaid, plain title, provenance footer, PNG+PDF, colourblind‑safe): F1 four‑axis base→after retention vs floors; F2 ARM‑C preserved vs matched‑random with parity+FVU panels; F3 ARM‑R cost curve vs null bands + 16k(discovery) bar; F4 grader‑validity + cross‑grader stability; F5 power/dynamic‑range. Lineage: this prereg(frozen)→journal(live)→result→figures + index. Cite‑verify gate on every citation.

---

## 11. Pre‑registered prediction grid (filled at unblind)

Every freeze‑bound number gets a pre‑logged cell (value set on discovery at G0, before the confirmation contrast).

| Arm | Readout / number | Pre‑logged value | Null/floor band | Observed | Verdict |
|---|---|---|---|---|---|
| G0 | chimera‑ceiling parity `ε_chim` | — | standalone gemma‑2‑2b | — | pass / re‑define‑ceiling / VOID |
| G0 | power MDE vs anchor `M_pt`(=sep‑band) | `M_pt`= | — | — | freeze pass / HALT |
| G | keystone `τ_G` (content retention) | `τ_G`= | — | gen2opt after‑level | — |
| G | separation band (chance/format floor 95% CI) | band= | — | — | after‑level separated? |
| G | gen‑into‑4‑options after (headline) | — | chance/format floor band | — | H_readout / H_loss / H_softaxis / VOID |
| G | `δ_LC` (letter‑drop − content‑drop) vs `δ_LC*` | `δ_LC*`= | 0 | — | letter‑concentrated? |
| G | after‑MCQ‑letter ≤ floor | — | chance/format floor band | — | MCQ collapsed? |
| G | H_loss/H_softaxis discriminator (t=0 cloze) | — | chance/format floor band | — | recognition retained? |
| G | grader‑validity `G_min`; unmatched‑rate `U_max` | `G_min`=, `U_max`= | — | — | pass / VOID |
| G | cross‑grader stability (3 deterministic) | — | — | — | stable / ambiguous |
| G | contamination cut (percentile) | cut= | — | — | low‑contam headline set |
| C | feature‑level certification `A_min` | `A_min`= | — | — | runnable / NOT‑RUNNABLE |
| C | selection‑norm parity `δ_norm`; FVU‑match `δ_fvu` | `δ_norm`=, `δ_fvu`= | — | — | gates pass? |
| C | Δ(production): preserved − matched‑random | — | matched‑random; FVU‑matched | — | necessity / killed |
| C | sufficiency `S_min` | `S_min`= | — | — | carrier / contributor‑only |
| R | fit margin `m`; `τ_R` | `m`=, `τ_R`= | — | — | rungs kept |
| R | min fit‑gate‑passing budget→`τ_R`·ceiling (letter) | — | random/shuffle bands; 16k(disc.) bar | — | H_cheap / killed |
| R | content axis at that budget | — | — | — | head‑only / genuine |

---

## 12. NEW / PORT / REUSED ledger (verified against the **freeze** worktree)

- **NEW:** `mmlu_gen2opt` + `_match_to_option` (keystone instrument); `mmlu_freegen` + `_normalize_answer` + `_free_gen_em` (secondary); the blank‑image greedy decode loop (only `_boot_ci` shared from `e4_capability.py:140`); the ARM‑C text‑path ablation driver; the feature‑space count/density/norm‑matched null + selection‑norm parity gate + feature‑level certification metric; the chance/format floor builder; per‑rank fit gate + transition‑bracketing ladder + 0‑shot/format‑bypass sweep; SAE/steering substrate tests.
- **PORT (exists in `../ntm-frozen-gemma-reprice @ <SHA>`; copy into this worktree at G0, with tests):** `mmlu_cloze` + `_q_block_cloze` + `_score_cloze_window` (content axis); `reprice_stats.{recovery_fraction:80, recovery_cost:116, bootstrap_cost_ratio:176, concordance:135, degenerate_cloze_filter:24}`; `reinit_lm_layer_:128` (partial‑damage control). **None of these exist in reexpress today** — re‑verify at freeze.
- **REUSED (verified in reexpress @ 3ba3998):** `build_before_after:73` / `build_random_after:237`; `mmlu_blankimg:156` / `mmlu_choice_logits:248` / `mmlu_accuracy:65`; `qa_item_hash:33` / `dedup_against_eval:55` / `ladder_subset:64` / `shuffle_labels:76`; `train_adapter_qa:169` / `make_adapter:102` / `attach_adapters:281`; `is_discovery:186` / `is_confirmation:190` / `is_grid_subset:194` / `bh_fdr (lm_feature_drift.py:268)`; `verify_entities (entities.py:92)`; ARM‑C SAE substrate `classify_latents (lm_feature_drift.py:283)` / `select_latent_sets (lm_steering.py:57)` / `SteeringHook (lm_steering.py:167)` / `gemma_scope.fvu:209` / `c5_measure (modal_pg_c5.py:122)` (verify these in reexpress at G0 — confirm not reprice‑edited).

**Gotchas (verified):** alignment by **position** not hash; W17 α=2r vs REPRICE α=r — pass `--alpha` explicitly; entity revisions unpinned (None→main) — pin at G0; W17 16k bar is discovery‑half; W9 preserved set is scalar‑level (ARM‑C gate); GraftLM (KL‑closure ≠ capability) — the causal production ablation IS the test.

---

## 13. Post‑G exploratory amendment (NOT in this freeze; named for HARK‑prevention)

To be activated **only after** ARM G lands H_readout, as a clearly‑marked exploratory amendment (no confirmatory weight):
- **ARM X (per‑lineage generality, firewalled).** Replicate ARM G on PG‑2 / PG‑1 / π0 and pre‑named second/third capabilities **ARC‑Challenge** and **OpenBookQA** (both 4‑option → the same construct‑matched gen‑into‑4‑options instrument; NEW per‑benchmark loaders). Per‑lineage frozen instruments/ceilings/floors/nulls; **never** a shared threshold or pooled CI; qualitative side‑by‑side only. π0/π0.5 free‑gen content recall is NEW (VLAT measured S_text retention, not production).
- **ARM I (run the authored‑but‑unrun PG‑1 causal sibling).** Geometry is **already done** (cite, do not redo): `invariant_core.py` (whole‑decoder invariant over 24 PG‑1 fine‑tunes, 75/75 beyond a matched‑random rotation null; base `paligemma-3b-pt-224@35e4f464`) and `invariant_core_triv.py` (untouched = per‑layer q/k‑shared mid‑low‑σ band; `c969b23`) — Gemma‑1, diagnostic‑only. Run `invariant_core_func.py` (authored, UNRUN) with a production‑equivalent readout, as a **hypothesis‑to‑kill** vs a rank/norm‑matched random‑ΔW null (`w15_carrier.random_rotation_graft:155`). Cross‑link to ARM C is **method‑level/qualitative only** (no comparable many‑fine‑tune PG‑2 set; firewall forbids numeric transport).

---

*Definition‑of‑done before freeze: decision named ✓; hypotheses opposite on the construct‑matched readout ✓; MDE named ✓; pre‑mortem folded (the red‑team + this v2 critic) ✓; estimands' 5 attrs + instruments explicit ✓; control trinity + primary knowledge floor + chance/format floor + matched feature‑null ✓; discovery/confirmation + k + BH‑FDR ✓; provenance recompute‑don't‑transcribe ✓; **all gates carry frozen numbers** (`τ_G, τ_R, δ_LC*, G_min, U_max, ε_chim, m, δ_norm, δ_fvu, A_min, S_min`, separation band, contamination cut; `M_pt` = anchored separation‑band formula) — values set on discovery at G0, each with a §11 grid cell ✓; the keystone discriminator (`δ_LC`), the after‑MCQ‑collapse condition, the H_loss/H_softaxis t=0‑recognition discriminator, the gen2opt no‑match policy, and the chimera‑ceiling gate are all executed rules, not prose ✓; NEW/PORT/REUSED ledger verified against the freeze worktree ✓; weight‑free dry‑run + fail‑fast preflight first; power gate blocks the freeze; firewall stated; prediction grid present; scope tightened (ARM G confirmatory; C exploratory‑gated; R exploratory; X/I post‑G amendment). **Outstanding at G0 (runtime, by design):** land PORTs in reexpress; stamp entity+torch SHAs and the freeze tag; set every frozen number on discovery; pass the chimera + power gates; second harness‑critic clear.*
