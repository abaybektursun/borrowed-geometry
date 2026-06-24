# Research Index — the lineage program (single source of truth)

> **What this is.** One navigable registry of every workstream, the headline result and its
> confidence tiers, the decision tree, and the live open questions. **Verdicts here are one-line
> summaries; the authoritative numbers + CIs live in the linked result docs** — follow the pointer,
> never quote a number from this index (baseline discipline). Maintained at the program level; update
> it whenever a workstream lands.

## 0. The question and the bar
For a pretrained model X and a fine-tune Y: **what is preserved, what is rewritten, what is genuinely
new — and the mechanism**, toward principled *reuse*. **Success bar (IFF, all three):** a finding
counts only if **predictive AND novel/surprising AND practically consequential** (a measured win:
faster / less data / less compute / higher score). A prettier description does not count.

## 1. The map — two firewalled lineages
> ⚠️ **Generation firewall.** `gemma-2-2b` (Gemma-**2**, 26L) and `gemma-2b` (Gemma-**1**, 18L) are a
> different generation. **Diff weights/features only *within* a lineage; compare *verdicts* across.**

| lineage | chain | dir | status |
|---|---|---|---|
| **PaliGemma-2** (Gemma-2, 26L) | `gemma-2-2b → paligemma2-{pt,mix}` | [`paligemma2/`](paligemma2/) | the deep mechanism battery — **largely complete** |
| **PaliGemma-1 → π0 → π0.5** (Gemma-1, 18L) | `gemma-2b → paligemma-3b-pt-224 → pi0_base → pi05_base` | [`paligemma1-pi0/`](paligemma1-pi0/) | geometry done; behavioral arms **in progress, 2 corrected** |

## 2. The headline result (the boundary theory) + confidence tiers
**Fine-tuning preserved the representational summaries (distribution, geometry, features) and rewrote
the computation (routing/capability) in the same model — and because the rewrite is full-rank,
out-of-span, and forget-entangled, the sparse/low-rank/energy instruments the field trusts are
structurally blind to it, and cheap weight-space reuse is irreducible.** Tiers:
- **Confirmatory:** A1 transfer-necessity asymmetry.
- **Strong discovery (instrument-free spine):** W11-A deletion (**qualified by REPRICE: recognition RETAINED — the loss is task-readout collapse, not erasure** — but this is SINGLE-HOP only: **PCR** shows the genuinely-erased case is the deployed VLA, where cloze *content* is at floor too, confirming OWN-EMBED on the discriminating readout → single-hop-vs-deployed dissociation — **but RFP (2026-06-20) shows the deployed VLA also floors a NO-knowledge reading task, so the deployed "erasure" = no free-standing text ability of any kind, NOT knowledge-specific; reading and recall die together**) · W1 full-rank · W12 enrichment≠energy≠function · GraftLM KL≠capability cliff · W15 carrier gate · SHARP storage-rank ≤ 64 · invariant_core-FUNC (the universally-untouched q/k input subspace is **LIVE / load-bearing**, not gradient-starvation — adaptation routes *around* a high-activation core) · **conserved-core** (that core **preferentially carries position/addressing** — an energy-controlled double-dissociation past a +260-ppl matched null; diagnostic-only, frozen verdict a strict-monotone false-negative).
- **Inconclusive / open:** W13 (method-impotence) · the predictive-law track (no dynamic range) · gate-3 practical win.
- **Theory:** the cotangent / multilinear-stratification derivation (energy = order-0 shadow; function = order-1 cotangent + order-≥2 synergy) — predicted W15's `f_perp=0.81`.

## 3. Code registry — every workstream → one-line verdict → authoritative doc

### PaliGemma-2 (Gemma-2) — `paligemma2/research/`
| code | one-line verdict (summary) | authoritative doc |
|---|---|---|
| **A1** | vision PRESERVED (S_A 0.93) / LM REWRITTEN (S_B 0.16) — **CONFIRMATORY** | `2026-05-30_w7_lineage_map_synthesis.md` |
| **W1** | LM ΔW full-rank, depth-uniform; vision ΔW small — DISCOVERY | `2026-05-26_lineage_journal.md` |
| **W3** | image↔text alignment-drop = projector artifact; Platonic NOT supported | `2026-05-26_lineage_journal.md` |
| **W4** | emergent_frac = 0 (no new features) — DISCOVERY | `2026-05-26_lineage_journal.md` |
| **W5** | depth-ordered ingest→read circuit; causal on COCO-Caption (3/3), RefCOCO 2/3 | `2026-05-26_lineage_journal.md` |
| **W6** | PT→Mix diff-SAE; cross-stage claim WITHDRAWN — ENRICHMENT only | `2026-05-30_w6_ptmix_result.md` |
| **W7** | two-tower lineage MAP (synthesis verdict) | `2026-05-30_w7_lineage_map_synthesis.md` |
| **W8** | text geometry PRESERVED (10–18× floor); image REDIRECTED — DISCOVERY | `2026-05-26_lineage_journal.md` |
| **W9** | Diff-SAE agrees no-new-features (KL-faithful) — ENRICHMENT | `2026-05-29_w9_diffsae_result.md` |
| **W10** | vision ρ_novel ≈ 0 (rejects repurposing); Λ/τ inconclusive/confounded — NULL on mechanism | `2026-05-30_w10_vision_result.md` |
| **W11** | A: **H_forget** (MMLU-MCQ deletion, genuine *on the task*) — **QUALIFIED by REPRICE (below): content recognition RETAINED ~85%; the loss is largely a letter-readout collapse, NOT erasure** (task-function gone / recognition preserved); B: H_already-readable (diffuse connector) | `2026-05-31_w11_behavioral_closure_result.md` |
| **W12** | gain/routing/out-of-span: enrichment≠energy≠function; **out-of-span ¬H_new (at null)**; routing carries forgetting; install NEEDS out-of-span | `2026-05-31_w12_gain_routing_result.md` |
| **W13** | sparse-parameter (APD/SPD) — **INCONCLUSIVE (method-impotence)** | `2026-06-01_w13_apd_spd_prereg.md` + `2026-05-31_conceptual_lessons.md` §3 |
| **W14** | **H_deletion** + **H_distributed** + **H_subspace-privileged** | `2026-06-03_w14_result.md` |
| **W15** | carrier gate: **I-RANK-TAIL × R-ANTI**; install-gradient `f_perp = 0.81` (out-of-span+entangled); cheap-backbone reuse DEAD | `2026-06-05_w15_result.md` |
| **W16** | dispositional audit of the MMLU-readout arms: Arm-A AFTER−FLOOR margin **significant (+1.70 nats)** → `H_zero-real` killed → label **"metric-induced (graded)"** (the deletion margin is a graded metric effect, frozen either-rule) | `2026-06-09_w16_result.md` |
| **W17** | recovery surface: capability re-learnable at **r512, n_half ≈ 8.4–10.4k** (DISCOVERY); the "no recovery below r512" claim was a **scale confound — OVERTURNED by SHARP-1** | `2026-06-10_w17_result.md` |
| **W18** | cross-regime depth audit: **H_deeper-than-engineered SUPPORTED** — incidental FT-forgetting sits **deeper on the recovery surface** than engineered (RMU) unlearning (>1,000 vs 375 ex, >2.7×) | `2026-06-12_w18_result.md` |
| **SHARP** | **SHARP-1:** storage channel is **rank ≤ 64** — recovery FLAT & BH-sig across r64→r512 at α=r (W17's "r512-only" was an α-scale confound, OVERTURNED). **SHARP-2:** π0 **SLOWER-NOT-TERMINAL** — substrate re-priced, not destroyed | `2026-06-13_sharpen_result.md` |
| **REPRICE** | **the MMLU "deletion" is largely a letter-readout collapse, not knowledge erasure** — sealed H_head (n=7453): content **recognition (cloze) RETAINED ~85%** of ceiling at t=0 while MCQ-letter at chance; on relearning MCQ recovers (+0.807), cloze never moves (never dropped). **This qualifies W11-A.** | `2026-06-15_reprice_journal.md` (Step 5/7) · *reprice worktree* |
| **REEXPRESS (G1)** | generative production "use" readout **CONSTRUCT-INVALID** (base ranks ~52% MCQ but *produces* ~17%); keystone VOID on the construct-strength gate → pivot to causal "use" proxy. Banked: **production<recognition gap** (consistent-with the generative–discriminative / ELK gap, methodological not novel) | `2026-06-17_reexpress_prereg.md` (amendment) · `_production_gap.json` |
| **GATE3** | parallel-path practical attempt (PG-2 MMLU delete→recover): frozen-backbone **out-of-span side-adapter recovers no better than in-span/random** across 2 severities → **NO WIN; cheap-backbone reuse DEAD** (= §5.4) | `2026-06-18_gate3_outofspan_journal.md` |
| **GraftLM / E4 / EQ1–2** | **KL≠capability cliff** (rank-8 closes ~58% KL, installs 0% RefCOCO); trained-escape ~rank-512 seed-unstable (uncredentialed) | `2026-05-29_graftlm_journal.md`, `2026-05-30_graftlm_*_prereg.md` |
| **(theory)** | the conceptual vocabulary / fault-line / cotangent stratification | `2026-05-31_conceptual_lessons.md` |

### PaliGemma-1 → π0 → π0.5 (Gemma-1) — `paligemma1-pi0/research/`
| code | one-line verdict (summary) | authoritative doc / location |
|---|---|---|
| **E0a / E0b / E1.5** | gates: PG1 LM init-family = `gemma-2b` (PASS); π0 backbone load (PASS, `embed_tokens` dropped); sealed 18×7 backbone | `2026-05-31_pi_trajectory_journal.md` |
| **E2b** | geometry: **π0 EXTENDS PG1's directions** (signed-a ≈ +0.67) — geometry-only | `2026-06-01_e2b_reuse_result.md` |
| **N5c** | OUTSIDE_candidate_special → **GO N5a** (geometry-only escalation) | `2026-06-02_n5c_result.md` |
| **N5a** ✅ | function arm — **robot control INTACT** (text reasoning deleted; the fine-tuned capability preserved). `pi05_libero_finetuned` LIBERO-Spatial 9/9=**100% pc_success** via official `lerobot-eval` on AWS pg. Earlier "INFRA-BLOCKED" retracted (LIBERO/EGL runs on AWS; version drift dissolved by lerobot's own harness). | `2026-06-18_n5a_libero_aws_probe.md` · `n5a_pi0_libero_eval.py` |
| **N5** | escalation chain (parent prereg): E2b geometry → N5c → N5a function | `2026-06-01_n5_prereg.md` |
| **invariant_core** | cross-adaptation **invariant subspace EXISTS**: bottom-k of the consensus Gram over **24 same-init PG1 fine-tunes** is BEYOND a matched-random rotation null (75/75 matrices, z≈−412) — a shared input subspace *no* adaptation touches | `2026-06-13_invariant_core_journal.md` · *invcore worktree* |
| **invariant_core-TRIV** | the untouched subspace is **NEITHER dead-weight NOR most-used**: a **layer-local, q/k-shared, moderately-low-σ residual** band (σ̄_unt/σ̄_global 0.65→0.91; q-vs-k same-layer 114× random) — geometry-only | `2026-06-13_invariant_core_triv_metrics.json` · *invtriv worktree* |
| **invariant_core-FUNC** ✅ | causal test: the universally-untouched q/k input subspace is **LIVE / load-bearing** (not gradient-starvation). Ablating U_unt from q+k inputs raises blank-image wikitext ppl **+49** at k=128 (base 22.4) vs **+2.1** matched-random / **+1.1** bottom-σ — **23.8× / 44.4×**, paired-CI lower bounds ≫0, **BH p=0**; top-σ positive control valid at every k; 17/18 layers carry it (L0 the lone inert layer = circularity falsifier). Critic: SOUND-with-caveats (q-vs-k split unrun; scope = general ppl). | `2026-06-18_invariant_core_func_result.md` · *invfunc branch* |
| **forgetting-locus** ✅ | child of FUNC: is the load-bearing q/k invariant core where fine-tuning forgets? Post-hoc q/k weight surgery (W_surg=W_ft−ΔW·QQᵀ) on 24 PG1 fine-tunes. **VL fine-tuning catastrophically forgets general LM ppl** (refcoco-seg +42365, scicap +1429, vqav2 +33; 12/24 ft) but it's in the **COMPLEMENT of q/k** (q/k-recoverable share 2–59%, refcoco 8%, most <12% → bulk in v/o/mlp/embeddings). **Core-locus NOT demonstrated** — U_unt not disproportionately efficient (median frac 0.023 vs rand 0.075/bots 0.059, k=128). ⇒ q/k-U_unt-protection anti-forgetting method **not motivated**. Critic SOUND-with-caveats (n_valid=4 underpowered, bootstrap uninformative; sdpa-wrong-forward retraction caught by base_ppl gate). | `2026-06-18_forgetting_locus_result.md` · *forget branch* |
| **conserved-core** ⚠️ | child of FUNC: **WHAT does the load-bearing q/k core compute?** Ablate U_unt + read position / induction / BOS-sink probes vs an **ENERGY-MATCHED null** (same 0.46 activation energy, +260 ppl). **U_unt preferentially carries POSITION/ADDRESSING** — ablating it craters position-decodability (corr **0.93→0.10**) while the energy-matched null SPARES it (**0.80**, removes ~14%) and uniquely **collapses attention onto the BOS sink** (0.19→0.64 vs em→0.02): an **energy-controlled double-dissociation** (excess **+0.71, 16× θ, BH-sig**; random/bottom-σ also spare position). Frozen verdict **H_generic — a strict-monotone false-negative** (pos saturates by k=32; the auto-basis "energy effect" misdescribes — em is decisively beaten). Honest caveats: label **under-determined** (posq synthetic waived → no pos-vs-copy discriminator; the surviving copy task +0.125 leans induction), pos+sink **co-located not unified** (sided dissociation), **DIAGNOSTIC-ONLY** (no transfer arm → fails the practical leg). **Tier 2:** deployed-policy erasure **UNIFORM** across 57 MMLU subjects (π0 ρ=+0.23 CI grazes 0; π0.5 flat). | `2026-06-19_conserved_core_{prereg,journal,result}.md` · *conserved-core branch* |
| **sink-order** ⚠️ | child of conserved-core (resolves its pos+sink "co-located not unified" caveat — follow-up (a)): is the BOS-sink collapse the CAUSE of the position loss or a concomitant? Induce a BOS sink with U_unt **intact** + read position@L9 downstream, vs a **matched-attention-mass null** (same mass → random non-sink token); positive control reproduces the conserved-core anchors EXACTLY (Δppl +49.14, pos 0.096, sink 0.641). **Frozen verdict `H_generic`: residual position-decodability is craterred by attention CONCENTRATION (collapse onto ANY single token), NOT the BOS sink specifically** — inducing a sink (q/k intact) reproduces 94% of the ablation position crater (sufficiency, monotone dose-response) but a **non-BOS** concentration craters it too (specificity ⇒ not BOS-exclusive) and suppressing the natural sink under ablation does NOT recover position (necessity, corroborative). ⇒ "the conserved primitive's position-carrying = the attention sink" **FALSIFIED**; the sink is a non-exclusive, non-necessary concomitant of broken addressing. Honest scope: natural-vs-forced asymmetry confounds the matched-mass *ranking* (null needs b=12/+349k-ppl vs sink b=4/+589); ppl readout a sledgehammer; "direct loss" an **inference** (probe reads the q/k input U_unt is removed from), not a clean demonstration. Critic SOUND-WITH-CAVEATS (3 major over-reaches narrowed). **DIAGNOSTIC-ONLY** (no transfer arm → does not clear the practical leg). | `2026-06-24_sink_order_{prereg,journal,result}.md` · *sink-position-order branch* |
| **SAV-A** | lineage savings gemma-2b→PG1→π0→π0.5: **H_collapsed (consumed-to-floor)** — no relearnability advantage along the VLA hop (T1+T6 sig) | `2026-06-12_sav_a_result.md` |
| **SAV-B** | **representation-overlap predicts latent relearnability (DISCOVERY)**: L9 subspace overlap adds OOS power over weight-space baselines (ΔLOO-R² +0.808); all gain from the 3 low-overlap units (π0/π0.5/refcoco-seg) | `2026-06-12_sav_b_result.md` |
| **XGEN** ⚠️ | **CORRECTED — QUALIFIED REPLICATION, *not* a boundary.** Deletion **largely replicates** on Gemma-1 (borderline residual, CI straddles θ); raw-ΔW out-of-span **replicates W12** (at-null/¬H_new). The W15 **install-carrier** out-of-span was **NOT tested** (V2 measured raw ΔW, not the install gradient). See §5. | branch `xgen/cross-gen-seal` · `2026-06-07_xgen_result.md` (+ director correction) |
| **XGEN-FPERP** ✅ | **cross-gen carrier structure = generation-SHARED.** (a) install-carrier OUT-OF-SPAN qualitatively replicates (not a boundary), ~6.5× attenuated on Gemma-1 — first dim-count-null test (W15 had none): enriched both gens, PG2 +0.129 [.114,.144], PG1 +0.020 [.008,.031]; PG2 f_perp 0.811 = W15's 0.81. (b) forget↔install ENTANGLED (**R-ANTI**) replicates on Gemma-1, seed-stable (O 0.32 ≫ null 0.12). ⇒ out-of-span + forget-entangled install carrier is generation-shared → separable-subspace reuse dead on Gemma-1 too. Caught a point-estimate boundary overstatement via CI. | `2026-06-17_xgen_install_fperp_journal.md` · `xgen_install_fperp.py` / `w15_retention.py --pg-variant pg1` |
| **VLAT** ⚠️ | **CORRECTED — INCONCLUSIVE, *not* a boundary.** π0/π0.5 floor under a **base-embed readout** that cannot distinguish *deleted* from *co-adapted-away-from-base-embed*. π0.5's recipe = **co-train + stop-gradient insulation (NOT frozen)** → preserved-but-shifted-basis is the worst case for this readout → π0.5 RETAIN is **untested, not failed**. Recipe cite-verified. See §5. | branch `vlat/reasoning-trajectory` · `2026-06-08_vlat_result.md` (+ director correction) |
| **OWN-EMBED** ✅ | **CONFOUND RESOLVED → genuine deletion (VLAT stands).** Own embed recovered as the tied `lm_head` (extract gate). Read under each VLA's OWN co-adapted embedding, π0/π0.5 recover ~nothing over base-embed (own S_text ≈ base-embed; π0.5's **27%-moved** embed does NOT unhide reasoning) → deletion is genuine, NOT a base-embed artifact. (Absolute S_text<θ stays power-limited, inherited from VLAT's 16.6pp Gemma-1 headroom.) | `2026-06-17_ownembed_journal.md` · `ownembed_extract_gate.py` / `ownembed_retention.py` |
| **PCR** (policy-content-readout) ✅ | **deployed-policy "deletion" is GENUINE, confirmed on the CLOZE (content) readout — NOT a letter-collapse.** OWN-EMBED's genuine-deletion was asserted on the MCQ-letter axis REPRICE showed can read "deleted" while content survives; PCR runs the cloze counterpart on π0/π0.5 (own-embed shell, n=14,042, confirmation n=7,453). π0 cloze **24.16 ≈ floor 24.60** (λ-robust; CI brackets floor); π0.5 **26.46**, small real **+1.9pp** residual (≈+11pp conditional on base-known content; knowledge-specific). Controls: matched-random-ΔW floors BOTH axes (readout-hardness ruled out); own≈base-embed cloze (interface artifact ruled out by direct measurement); label-shuffle→chance; base MCQ reproduces the 40.97 anchor exactly. **Single-hop-vs-deployed DISSOCIATION: REPRICE's Gemma-2 hop retained ~85% cloze (letter-collapse); the deployed policy retains ~0% (π0) to a sliver (π0.5).** The REPRICE letter-collapse qualifier does NOT extend to the policies; confirms OWN-EMBED on the readout that could have overturned it. π0 cleanly erased; π0.5 predominantly erased + small residual. **⚠️ QUALIFIED by RFP (2026-06-20): the SAME shell also floors a NO-stored-fact reading task → the "deletion" is NOT knowledge-specific; it survives only as "no free-standing text ability survives in the backbone-as-text-model", NOT as "the knowledge specifically was erased".** | `2026-06-19_policy_content_readout_{prereg,journal,result}.md` · `policy_content_readout.py` |
| **RFP** (read-from-passage) ✅ | **the deployed-policy "deletion" is NOT knowledge-specific — the backbone-as-text-model has lost in-context READING too.** Identical own-embed cloze/MCQ readout (PCR substrate reused verbatim) on a 4-way task whose answer is IN the prompt + needs no stored fact (fictional-entity binding, n=2000, confirmation n=1004). base CEILING **99.55%**, random-dec FLOOR 26.9%, matched-random-ΔW generic-damage null 23.45%. **π0 25.1% (conf 26.0%) = FLOOR on all 3 splits; rfp−null CI straddles 0 → H_reader-dead (robust)**; **π0.5 31.1%** (stable across splits), beats the generic-damage null on all 3 (full rfp−null CI [.048,.106]) → **H_partial-reader (weak)** — the frozen confirmation "dead" label is a noisy-per-split-FLOOR artifact (critic-caught). Reading & recall co-vary (π0<π0.5 on both axes) → **die TOGETHER; pre-registered H_reader-intact FALSIFIED.** Controls: no-passage base 24.85%≈floor (task needs reading, not priors); own≈base-embed (not an interface artifact); label-shuffle→chance; MMLU π0 24.16% replicates PCR. **Scope:** the text-shell readout cannot separate "faculty gone" from "shell is OOD for a policy backbone" — but the SAME limit binds PCR, so the qualification holds within the instrument. Diagnostic/guardrail (does NOT clear predictive∧novel∧practical). | `2026-06-20_read_from_passage_control_{prereg,journal,result}.md` · `read_from_passage_control.py` |

## 4. The decision tree

```
GATE-3 (a measured practical win) — FAILING
│
├─ Cheap weight-space reuse of the LM substrate?
│    DEAD — confirmed 4 ways (W13 necessity · GraftLM cliff · W14 distributed · W15 RANK-TAIL×ANTI).
│    → STOP funding cheap-backbone install/insulation methods.
│
├─ Does the boundary theory generalize? (gate-1, predictive)
│    ├─ cross-GENERATION (Gemma-1): XGEN → deletion LARGELY REPLICATES (qualified). [corrected]
│    │     └─ RESOLVED: W15 install-CARRIER out-of-span QUALITATIVELY replicates (enriched both gens vs
│    │        dim-count null) but ~6.5× attenuated on Gemma-1 — not a boundary [2026-06-17 XGEN-FPERP]
│    └─ cross-MODALITY (π0/π0.5): VLAT → INCONCLUSIVE (readout confound) → OWN-EMBED RESOLVES it:
│          own-embed readout recovers ~nothing over base-embed (π0.5's 27%-moved embed doesn't unhide
│          reasoning) ⇒ GENUINE DELETION, not a base-embed artifact. [confound closed 2026-06-17]
│
└─ Where a practical win could still be (parallel-path, not cheap-backbone):
     ├─ frozen-backbone + out-of-span side adapter (motivated by f_perp=0.81; π0.5-KI validates externally)
     ├─ patient + consistent distillation into a compact/parallel student (compression axis)
     └─ predictive reuse-triage (needs a dynamic-range forgetting battery first)
```

## 5. Live open questions / next experiments (ordered)
1. ~~**VLAT own-embed readout**~~ — **DONE (2026-06-17).** Own embed recovered as the tied `lm_head`; read under each VLA's own co-adapted embedding, π0/π0.5 recover ~nothing over base-embed ⇒ **genuine deletion, confound resolved** (`2026-06-17_ownembed_journal.md`). The "deletion is a readout artifact" escape is closed.
2. ~~**XGEN install-carrier arm**~~ — **DONE (2026-06-17).** Install-gradient f_perp on PG1 + PG2 under one instrument with the dim-counting null W15 omitted: out-of-span enrichment **qualitatively replicates** (enriched both gens) but **~6.5× attenuated on Gemma-1** — not a generation boundary (`2026-06-17_xgen_install_fperp_journal.md`).
3. ~~**N5a function arm**~~ — **DONE (2026-06-18): robot control INTACT.** π0.5's free-standing text reasoning is genuinely deleted (§5.1 own-embed ≈ floor); its **robot control — the capability it was fine-tuned for — is fully preserved.** `lerobot/pi05_libero_finetuned` on LIBERO-Spatial (tasks 0–2 × 3 episodes): **9/9 = 100% `pc_success`** via the official `lerobot-eval` harness on AWS pg (`results/n5a_pi05_eval2`, videos saved). **My earlier "⛔ INFRA-BLOCKED" was WRONG — asserted without attempting.** LIBERO/MuJoCo/EGL runs on the AWS pg AMI (probe-3, render std≈50); the only real obstacle was an upstream lerobot↔transformers version drift, dissolved by using lerobot's own `[libero,pi]` extras + eval harness (correct obs/action/normalization by construction, no zero-shot guessing). Caveat: 9 episodes on the easiest suite is a cheap *existence* readout (control is decisively non-floor, p(9/9 by chance)≈0); a headline benchmark needs the full 10×10. `2026-06-18_n5a_libero_aws_probe.md` · `n5a_pi0_libero_eval.py`.
4. ~~**Parallel-path gate-3 attempt**~~ — **ATTEMPTED → NO WIN (2026-06-18).** Tested the boundary theory's practical prediction (install carrier out-of-span ⇒ out-of-span side-adapter installs best): delete MMLU from gemma-2-2b, recover via frozen-backbone rank-64 adapters with fixed in-span/out-span/random directions (intact-weight SVD), matched budget. No adapter recovers (all ~chance, robust across 2 deletion severities); the out-of-span *diagnostic* yields no practical adapter advantage. (W17-scale budgets recover MCQ but that's re-pricing the head, not reuse.) Cheap-backbone reuse remains DEAD. `2026-06-18_gate3_outofspan_journal.md` · `gate3_outofspan.py`.

## 6. Conventions
- **Codes:** PG2 = `A1–A7`, `W1–W18`, `SHARP`, `REPRICE`, `REEXPRESS/G1`, `GATE3`, `GraftLM/E4/EQ`; Gemma-1 = `E0–E2b`, `N5/N5a/N5c`, `invariant_core(+TRIV/FUNC/conserved-core/forgetting-locus/sink-order)`, `SAV-A/B`, `XGEN(+FPERP)`, `VLAT`, `OWN-EMBED`, `PCR`, `RFP`. *(§3 registry verified complete against all worktrees 2026-06-18; conserved-core + forgetting-locus added 2026-06-19; RFP added 2026-06-20; sink-order added 2026-06-24.)*
- **Firewall:** within-lineage numerical; across-lineage verdicts-only.
- **Provenance:** every number lives in its result doc with a freeze tag + SHA; recompute, never quote prose.
- **Discipline lesson (this session):** two behavioral results (XGEN, VLAT) shipped overstated "boundary"
  headlines that a director pass corrected — see §5 and `memory/reference_fperp_two_objects.md`. **A
  boundary claim must rule out the readout/object confound before it stands.**
