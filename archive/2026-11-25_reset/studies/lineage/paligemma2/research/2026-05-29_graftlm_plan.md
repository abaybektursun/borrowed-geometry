# GraftLM — research plan (honest reframe + experiment portfolio)

**What does it cost to graft a new modality onto a pretrained LM, where are the real reuse
opportunities, and is the cheap-graft idea one of them — or not?**

- **Status:** PLAN, pre-freeze. Frozen as `graftlm-prereg` at a commit SHA + UTC before any real
  before→after contrast is computed. Built on the foundation F1–F6 (§1).
- **Lineage:** descends from `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`
  (`80b1167`) and the W9 Diff-SAE prereg. Inherits its control trinity, blind protocol, §2.0
  discovery/confirmation split, provenance discipline, and the **R_KL behavioral-faithfulness
  instrument** (`infra/pg/diff_metrics.py`), promoted here to a *primary* axis.
- **Discipline of record:** the GraftLM standards (8 conditioning mechanisms → `GraftLM/STANDARDS.md`).
  Load-bearing here: **provenance-or-silence** (no number without artifact + SHA; CLAUDE.md baseline
  rule — every S_A/S_B/eff-rank below is a pointer to recompute, never a transcribed value) and
  **freeze-before-you-look**.
- **How this plan was built:** a seed cheap-graft design was stress-tested by an adversarial panel
  of five elite reviewers (unanimous reject → one redesign), then the redesign itself was subjected
  to a hard internal honesty review that caught **narrative inflation** (see the reframe box). This
  document is the result of both.

> ## THE HONEST REFRAME (read first)
> An earlier version of this plan sold a **"100–1000× cheaper VLM training"** headline. That was
> narrative drift — and **two of our own results argue against it:**
> - **F2:** the LM rewrite is **full-rank** (eff-rank ~1440/2304, uniform across 26 layers).
> - **W7 (our own prior verdict, verbatim):** *"the pretraining LM delta is full-rank, so
>   compressing that delta into a low-rank form is not indicated."*
>
> We also under-weighted that **S_B≈0.16 is measured WITH a fully retrained bridge + LoRA** — i.e.
> base Gemma, even given the task and a trained adapter, recovers only ~16% of the fine-tuning gain.
> That is evidence the rewrite is *hard to install cheaply*, not easy.
>
> **Two corrections drive this rework:**
> 1. **Decouple the questions.** "Is there a cheap-install opportunity *at all*?" (empirical,
>    method-independent) is separate from "is **SAE-supervised graft** the way to get it?" (our
>    speculative method). The cleanest experiments test the opportunity **without** depending on any
>    of our mechanism theory.
> 2. **Portfolio, not moonshot.** GraftLM is now a **portfolio of 10 experiments** whose *most
>    likely outcomes are still real results* (where the expensive part lives, whether the pattern is
>    a general law, bridge-vs-LM necessity, an inference win, a free interpretability transfer, a
>    hallucination monitor). The cheap-graft moonshot is **one ticket, priced as a long shot.**
>
> **Stated prior (honest):** the favored hypothesis is **H_high — modality install is
> information-rich / irreducible.** That is not a disappointment: a clean measurement of the
> information *floor* of modality install would **explain why the field has never gotten cheap
> install to work** — a citable result. The moonshot (H_low) is the low-probability, high-payoff tail.

---

## 1. Foundation (what GraftLM is built on) — with honest scope tags

| # | Finding | Scope ACTUALLY established |
|---|---|---|
| F1 | per-tower asymmetry: vision translated (S_A≈0.93), LM rewritten (S_B≈0.16) | **3B + one 10B single-task point** (VQAv2, 2-seed; vision S_A CI-LB clears 0.90 by only 0.004) |
| F2 | LM ΔW substantially full-rank (eff-rank ~1440/2304), uniform across 26 layers | **3B only** |
| F3 | LM rewrite installs zero new feature directions (Delta-Crosscoder + Diff-SAE ρ_novel=0, sealed half) | **3B only** |
| F4 | functional depth-ordered routing (image enters lower/mid LM, read in upper LM) | 3B only, partial/causal |
| F5 | mechanism = suppress-on-text gain control | 3B only; P2: causal hit seed-replicates for captioning, NOT grounding |
| F6 | ingestion ≠ alignment (Platonic convergence falsified) | 3B only |

**Scope correction:** the foundation is **NOT "10B-replicated" wholesale** — only F1, single-task.
The whole GraftLM portfolio is scoped **"3B primary, one single-task 10B point in hand."** Any
27B/scaling narrative is out of scope unless §9-funded. (All numbers above are recompute-pointers
to `docs/BASELINES.md` / the lineage journal artifacts, per provenance discipline — never quoted.)

**The central tension, stated precisely (the thing the portfolio measures):**
- F2: the *weight delta* is full-rank — **but eff-rank 1440 is the SVD participation ratio
  (Σσ)²/Σσ², a concentration statistic, NOT an information measure.**
- F3 + W8: that full-rank ΔW is **isotropic within W₀'s existing output column span, zero new
  directions** (`lineage_journal` L247–253).
- **A full-rank-but-in-span isotropic ΔW is the textbook case where high weight-space description
  length can coexist with LOW function-space information — OR with genuinely high function-space
  information.** We do not know which. **Weight-space rank is the wrong proxy; the portfolio
  measures the function-space quantity.**

---

## 2. Mission and the two decoupled questions

**Mission (unchanged).** Open-ended understanding of what is preserved/changed when a pretrained
model is adapted, and the mechanism — generalizing to reuse of pretrained substrates.

**Q1 — STRUCTURE / FLOOR (mechanism, our strength, most likely to yield real results):**
*What is the information structure and cost of the modality-install rewrite — which part of becoming
a VLM is expensive, is it a general law, and is the rewrite necessary or a bridge artifact?*

**Q2 — OPPORTUNITY (method-independent first, moonshot last):**
*Given that structure, where is cheap reuse actually available — and is SAE-supervised cheap-graft
one of those places, or not?*

**Hypotheses + falsification (both outcomes publishable; H_high is the stated prior).**

| Hypothesis | Meaning | Killed by |
|---|---|---|
| **H_high** (favored) | modality install is information-rich / irreducible in function space across tested compression families | a compact L(E) recovers ≥Y% behavior beyond the E_scale + N3/N4 nulls, on the sealed half (E4) |
| **H_low** (moonshot) | the behavioral delta is recoverable at low function-space description length (in-span, compressible) | L(E) for ≥Y% recovery is near the full-edit code length / ΔW_inspan adds nothing over ΔW_perp |
| **H_artifact** | apparent recovery is norm/scale restoration or ID overfit, not the multimodal re-weighting | F5-targeted edit fails to beat the **E_scale norm-only null**, or recovery collapses **OOD** |

---

## 3. Estimand (ICH E9) — the panel fix that survives the reframe

**The collision (panel, unanimous severity 1):** never read a **no-retrain weight-edit** recovery
against the **retrained-bridge S_B≈0.16** anchor — different quantities, different scales.

**Resolution (estimand A; §9 fork 1).** Measure on the **native behavioral axis:**
- **Population:** held tokens (text + image positions, separate) from a probe manifest **disjoint
  from the 5-task battery** + a pre-registered **OOD held-out family** (§5).
- **Treatment:** a compressed edit `E` applied to base Gemma-2 with the **original PG2 connector +
  lm_head + embed_tokens frozen, NO retraining.**
- **Primary variable:** behavioral recovery
  `R(E) = 1 − KL(P_fullPG2 ‖ P_base+E) / KL(P_fullPG2 ‖ P_base)` (W9 R_KL instrument), bootstrap-CI'd.
- **x-axis:** precision-aware **two-part description length** `L(E) = bits-to-specify-E +
  bits-of-residual-behavioral-KL`, one common currency across edit families.
- **Summary measure:** the **R(E) vs L(E) curve**, reported separately on `ΔW_inspan` vs `ΔW_perp`
  against the `E_scale` null.

---

## 4. The experiment portfolio (the spine)

Ten experiments, three tiers. **Only E4 and E10 touch the moonshot** — the other eight yield real
results whether or not cheap-graft works.

### Tier 1 — OPPORTUNITY-FINDERS (assumption-free: do they say value exists at all)

**E1 · Next-token data-scaling curve — the honest "is 1B wasteful?" test. [opportunity]**
- **Q:** how many examples does next-token Stage-1 *actually* need to install the modality on base
  Gemma? (Never cleanly plotted for install on a strong frozen-quality LM.)
- **Design:** train install at 1M/3M/10M/30M/100M examples; plot capability-vs-data, ID **and** OOD.
- **Decision value:** saturates by ~10M → "1B is wasteful" is **empirically true regardless of
  mechanism** → opportunity confirmed without the SAE story. Climbs to ~1B → moonshot dead, cheaply.
  *Also IS the FLOP-matched baseline E10/E9 need.*
- **Cost:** moderate (the costliest Tier-1, unavoidable, decisive). Method-independent.

**E2 · PT-vs-task decomposition — *where* is the expensive part? [opportunity + structure]**
- **Q:** we own only the composed delta (base→PG-mix). Split base→PG-**pt** (modality install) from
  PG-pt→PG-**mix** (task tuning).
- **Design:** run the E4 in-span / R_KL compressibility curve on all three deltas separately (we
  have the checkpoints — G0 pinned SHAs).
- **Decision value:** "modality absorption cheap, task-skill expensive" (or vice versa) is a novel
  mechanism result *and* localizes any opportunity. Resolves the "we measure one thing, gate another"
  confound the PI panelist flagged.
- **Cost:** cheap (weight analysis + R_KL, no training). **Run first.**

**E3 · Cross-lineage replication — law or PaliGemma quirk? [structure]**
- **Q:** do F2 (full-rank rewrite) + F3 (re-weighting, no new features) replicate on a *different*
  VLM lineage (Qwen-VL / InternVL / LLaVA)?
- **Design:** weight-diff + emergent-feature analysis on another already-trained base↔VLM pair. No
  training.
- **Decision value:** replicates → general law (much bigger); fails → claims are Gemma-specific,
  learned *before* overclaiming.
- **Cost:** cheap, no training.

### Tier 2 — AMBIGUITY-CLEARERS (resolve the open mechanistic questions)

**E4 · In-span / perp R_KL compressibility (the redesigned former "Arm 0"). [structure + moonshot premise]**
- **Spine (panel's key upgrade, uses our OWN W8 finding):** decompose `ΔW = ΔW_inspan + ΔW_perp`
  (projection onto W₀'s output column span vs complement); run R(E)–L(E) **separately on each.** One
  figure shows simultaneously (a) function-space low-info if a low-L(E) summary of ΔW_inspan recovers
  behavior (F3 vindicated) and (b) why ΔW is full-rank anyway (rank spent isotropically in-span, F2
  vindicated) — converting the F2/F3 tension into a **measured reconciliation.**
- **Edit families (common L(E) bits axis):** rank-k SVD; F5 suppress-on-text gain pattern;
  per-layer diagonal gains; **projection into the F3 Gemma-Scope dictionary** (so x-axis doesn't
  assume the SVD basis is the right code).
- **THE GATE / MDE (run FIRST, zero training):** apply **full ΔW**, no-retrain, frozen bridge →
  `CEILING_edit` = R(full) on battery **+ OOD family**. Near-full PG2 → arm licensed; collapses
  toward base (bridge co-adapted to full edit) → rebuild on R_KL + connector-refit hybrid before any
  truncation (§9 fork 3).
- **Control trinity:** **negative** — rank-k of the N3 random-decoder ΔW + N4 shuffled-ΔW at every
  budget; **norm-only null** — `E_scale` per-layer scalar matching only PG2 decoder output RMS (the
  F5 edit must beat it, else "compact edit works" = mere RMSNorm restoration); **positive** — a
  planted known-compressible ΔW (proves the readout *can* report low-info → distinguishes "ΔW
  irreducible" from "dead instrument"). Plus a **bridge-refit control** at ≥2 budgets.
- **Decision value:** the decisive F2/F3 reconciliation. Likely H_high (irreducible → explains the
  field). Surprising H_low → opportunity. **Cost:** cheap (~20 GPU-h, we own ΔW).

**E5 · Bridge-capacity sweep — is S_B≈0.16 a *bridge* limit or an *LM* limit? [structure]**
- **Q:** never isolated whether 0.16 is "bridge can't be trained rich enough" vs "base Gemma lacks
  the capability."
- **Design:** sweep connector capacity (linear → MLP → deeper/wider → small transformer) on base
  Gemma, measure S_B. Also yields the **connector-only floor** the metrologist demanded.
- **Decision value:** richer bridge lifts S_B → LM rewrite **less necessary than claimed** → a
  different real opportunity (invest in bridge, not LM surgery). Saturates at 0.16 → F1 hardened, LM
  rewrite genuinely necessary.
- **Cost:** cheap (bridge-only training).

**E6 · OOD robustness — recovered capability real or memorized? [validity, gates all]**
- Pre-registered held-out family (unseen RefCOCO compositions / counterfactual-negation VQA /
  counting-spatial OOD / disjoint benchmark family) on every recovery claim. Report OOD−ID gap with
  CI. A graft surviving ID but collapsing OOD is the **registered null** (the Dr.VLA memorization
  trap). Cheap, primary in every experiment.

### Tier 3 — CHEAP OPEN-MIND PROBES (<~few GPU-h each; unexpected value, no moonshot dependence)

**E7 · Inference KV-pruning at upper layers (F4 → deployment win). [opportunity]**
- F4 says image info is *read out* by the upper LM. Predict image-token KV at L17–25 is
  prunable/quantizable with little accuracy loss → latency+memory win, zero dependence on cheap-install.

**E8 · Gemma-Scope → PG2 SAE transfer (free interpretability for the field). [opportunity]**
- F3 predicts base-Gemma SAEs apply to PG2 with little degradation (C5 saw partial already). Quantify
  it → the SAE community gets PG2 for free.

**E9 · F5 as a hallucination / grounding monitor. [opportunity]**
- Predict: when PG2 ignores the image, suppress-on-text activity is anomalously low → a label-free
  ungrounded-output detector. Cheap eval on a hallucination set.

**E10 · F5 generality + graft-by-training (the MOONSHOT, gated, long-shot). [method test]**
- (a) Is F5 *the* mechanism or one of several? Broader causal test across task types (P2 showed
  captioning-replicates-but-not-grounding). (b) **Only if E4 licenses it:** replace next-token
  Stage-1 with a targeted SAE-feature + F5-pattern objective, measure capability vs **FLOP-matched
  next-token baseline (E1).** Gating is **necessary-direction only** — a null E4 does NOT kill E10, an
  E4 PASS is NOT an E10 prediction. KI control (frozen vs unfrozen substrate + text-perplexity
  retention); SAE-vs-F5 term ablation; gradient-health checks. **Priced as a long shot.**

### Reliability anchor (separate from the tiers, report FIRST)

**Transplant (former Arm 2):** inherit PG2-LM as-is, swap a **domain vision encoder**, train **only
the bridge**, measure domain-task recovery vs a **FLOP-matched** from-scratch baseline. Grounded
directly in F1 (S_A≈0.93), high confidence. Honest framing: proves "the already-rewritten LM is
reusable" — a **weaker, different** claim than "the rewrite is cheap to install." Validates harness +
eval before the speculative work.

---

## 5. Controls, OOD, and the efficiency denominator

- **OOD a PRIMARY estimand everywhere (E6).** Frozen held-out family *before* running; OOD−ID gap
  with CI. Memorization-collapse is the registered null, not an afterthought.
- **FLOP-matched efficiency (panel, OpenAI primary).** "Cheaper" = horizontal distance at fixed
  capability on a capability-vs-total-training-FLOPs curve **we train and own** (E1) — never our
  example count ÷ PaliGemma's reported 1B. Pre-register FLOP accounting + the compute-reduction SESOI.
  (Project memory forbids wall-clock/engineering-time as a cost axis — FLOPs or example-count only.)
- **Sealed confirmation half + frozen thresholds** (mirror A1's cuts, W9's N3 floor; the
  compressibility curve is a multi-budget *selection* → circularity without it). **Do not repeat
  W9's silently-dropped held-mask bug.**
- **Base-init verification (cheap, FIRST):** verify the exact `gemma-2-2b` revision PG2 was init'd
  from (spec G0 HALT, unresolved) or measure a `dW_version` null floor and disclose — else it
  inflates eff-rank and contaminates every ΔW-based curve.

---

## 6. Figure suite (each backed by number + CI + null)

1. **`fig_graft_mdl`** — *headline.* R(E) vs L(E), **ΔW_inspan vs ΔW_perp**, with E_scale + N3/N4
   nulls shaded. Reconciles F2 (full-rank) and F3 (no-new-dirs) in one plot.
2. **`fig_pt_vs_task`** — E2: compressibility/recovery curves for base→PT, PT→Mix, base→Mix. *Which
   part of becoming a VLM is the cheap part.*
3. **`fig_data_scaling`** — E1: capability vs examples (ID+OOD); the assumption-free opportunity verdict.
4. **`fig_ceiling_gate`** — CEILING_edit: full-ΔW no-retrain recovery vs retrained CEILING vs base
   FLOOR, ID **and** OOD. The gate.
5. **`fig_bridge_capacity`** — E5: S_B vs connector capacity; bridge-limit vs LM-limit.
6. **`fig_cross_lineage`** — E3: full-rank + emergent-frac on PG2 vs ≥1 other VLM lineage. Law or quirk.
7. **`fig_ood_gap`** — E6: OOD−ID recovery gap with CIs, every experiment.
8. **`fig_flop_frontier`** — E1/E10: capability vs total-training-FLOPs; graft vs owned baseline.
9. **`fig_circuit_localization`** *(reach)* — which ΔW_inspan directions recover which skill, and
   whether they coincide with the F4 circuit + F5 class. Closes weight→feature→behavior→generalization.
10. **`fig_controls`** — planted-compressible positive, N3/N4 negative, E_scale null.

---

## 7. Threats-to-validity budget (stat ± syst)

| Threat | Effect | Mitigation |
|---|---|---|
| **Narrative inflation / overclaim** (the one we caught ourselves) | selling a likely-null as the expected win | H_high stated as the prior; moonshot priced as a long shot; only 2/10 experiments depend on it |
| Estimand collision (no-retrain edit vs retrained S_B) | uninterpretable y-axis | §3 native R_KL estimand; CEILING_edit gate; never compare to 0.16 |
| Weight-space rank ≠ function-space info | falsify premise on artifact | E4 function-space L(E) axis + in-span/perp spine |
| Norm/scale restoration mimics recovery | false "compact edit works" | E_scale norm-only null must be beaten |
| In-distribution memorization | false "low-info / cheap" | E6 OOD primary everywhere |
| Example-matched not FLOP-matched | inflated Nx headline | E1 owned FLOP-matched baseline; horizontal distance |
| PT vs PT+task composed ΔW | measure one thing, gate another | E2 decomposition resolves it |
| Base-init revision unverified | inflates eff-rank, biases x-axis | §5 verify or dW_version null-subtract |
| bf16 catastrophic cancellation (small ΔW on large base) | NaN/garbage edits | fp32 SVD/edit; W9 ceiling=0 hook-identity analog |
| Multi-budget selection circularity | upward-biased winning budget | sealed confirmation half; bootstrap CI; frozen threshold |
| E4→E10 over-gating | null E4 wrongly kills the moonshot | gate necessary-direction only; stated in SAP |
| Targeted-loss instability (E10) | collapse onto suppress-knob | gradient-health; SAE-vs-F5 ablation; KI control |

---

## 8. Execution order (cheap + highest information gain first)

1. **Base-init verify / dW_version null** (§5) — gate, ~1 GPU-h.
2. **E2 PT-vs-task decomposition** — cheap, novel, localizes the opportunity. **First real experiment.**
3. **E3 cross-lineage** — cheap, tells us if it's a law.
4. **E5 bridge-capacity sweep** — cheap, could reframe "LM is necessary."
5. **E4 CEILING_edit gate → in-span curve** — the decisive F2/F3 reconciliation.
6. **E7/E8/E9 Tier-3 probes** — trivially cheap, run opportunistically; any could surface a clean win.
7. **E1 data-scaling curve** — the one moderate-cost run; the assumption-free opportunity verdict + the FLOP baseline.
8. **Transplant anchor** — solid grounded recipe.
9. **E10 moonshot** — only if E4 licenses; long shot, gated, last.

**Only #5 and #9 touch the moonshot.** Everything 2–8 yields a real result regardless.

---

## 9. PI decisions (defaults adopted; override to change)

1. **Estimand A vs B.** *Default **A** (native R_KL, no S_B).* Cheaper, cleaner, no bridge-co-
   adaptation confound at every budget.
2. **Scope of ΔW.** *Default: **E2 runs first** so E4 targets the pure modality-install delta* — the
   reframe makes the decomposition the headline-enabler, not an afterthought. "Modality absorption"
   framing licensed only after E2.
3. **CEILING_edit gate branch.** *Pre-commit:* if full-ΔW no-retrain collapses, rebuild E4 on pure
   R_KL + connector-only-refit hybrid (not cancel).
4. **Scale.** *Default: "3B primary + one single-task 10B point."* No 27B claim unless funded.
5. **Cross-lineage target (E3).** *Default: one architecture-distant non-Gemma VLM* (e.g. Qwen-VL),
   declared replication effect-size criterion.

---

## 10. Compute budget (GPU-h; AWS; no engineering-time estimates)

| Experiment | GPU-h | Tier |
|---|---:|---|
| Base-init verify / dW_version null | ~1 | gate |
| E2 PT-vs-task decomposition | ~6 | opportunity |
| E3 cross-lineage | ~4 | structure |
| E5 bridge-capacity sweep | ~8 | structure |
| **E4 CEILING gate + in-span curve + controls** | ~20 | structure/premise |
| E6 OOD (folded into each) | ~3 | validity |
| E7/E8/E9 Tier-3 probes | ~4 total | opportunity |
| E1 data-scaling curve (+ FLOP baseline) | ~25–40 | opportunity |
| Transplant anchor | ~8 | reliability |
| E10 moonshot (gated) | ~30–60 | method |
| **Portfolio without the moonshot** | **~55–80** | — |
| **Full program** | **~85–140** | — |

The **non-moonshot portfolio is the bulk of the value for ~55–80 GPU-h**; the decisive E4 figure +
the E2 decomposition land for **~26 GPU-h**.

---

## 11. Pre-registered prediction grid (H_high is the stated prior; fill at unblinding)

| Signal | H_high (favored: irreducible) | H_low (moonshot) | H_artifact |
|---|---|---|---|
| E4 R(E)–L(E) on ΔW_inspan | needs near-full L(E), every family | recovers ≥Y% at low L(E) | — |
| E4 ΔW_perp contribution | (in-span carries what little there is) | ~null, in-span carries it | — |
| E2 which delta is cheap | both PT and Mix high-info | modality-install (PT) low-info | — |
| E1 data-scaling | climbs toward ~1B | saturates by ~10M | — |
| E5 bridge capacity | S_B saturates at ~0.16 (LM-limit) | richer bridge lifts S_B (bridge-limit) | — |
| F5 edit vs E_scale | beats null | beats null | ties null → artifact |
| E6 OOD−ID gap | n/a | small (survives shift) | large → ID-overfit |
| E3 cross-lineage | replicates (general law) | — | fails → Gemma-specific |

Pre-commit to reporting the full grid whichever way it lands — **including the likely H_high null,
framed as the information floor of modality install, not as a failure.**

---

## Appendix — instruments reused (not reinvented)
R_KL behavioral patching `infra/pg/diff_metrics.py` (W9) · N3 random-decoder / N4 shuffle nulls
(W-series) · SVD participation-ratio `infra/pg/weight_diff.py` (W1) · sealed sha1-bucket held mask
(§2.0) · Gemma-Scope base-feature dictionary (W4) · A1 transfer/contrast engine `transfer_a1.py` /
`contrast_a1.py` (transplant + connector-only floor). Method refs: BatchTopK 2412.06410 · Diff-SAE /
Diffing Toolkit · two-part MDL (Rissanen) · ABFT 2505.14233 (mechanism-targeted-loss efficiency
precedent, for E10 design) · APD 2501.14926 / SPD 2506.20790 (parameter-space lineage, E10 only).
