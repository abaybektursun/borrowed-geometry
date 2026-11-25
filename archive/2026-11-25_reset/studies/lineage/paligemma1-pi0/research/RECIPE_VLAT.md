# RECIPE_VLAT.md — §0 RECIPE GATE (verified per-checkpoint recipes)

> Pre-reg: `2026-06-07_vlat_vla_reasoning_trajectory_prereg.md` §0/§7.1/§9.0.
> Resolution context: `1badf855` (vlat/reasoning-trajectory) · verified 2026-06-07T17:08Z UTC.
> Every cell carries a primary-source verification. Names (Driess et al.) verified; the prereg
> README's "Arora et al." attribution for arXiv:2505.23705 is **wrong** — corrected here.

## The gate question

The prereg asks one thing of this file: **is the backbone trained during each fine-tune, and by
what knowledge-preservation mechanism?** The pre-registered prediction (§1, §6, §11) is *conditional*
on this table. The dispute that triggered the gate: this repo's `paligemma1-pi0/README.md` glossed
`lerobot/pi05_base` as a **frozen backbone** (Knowledge-Insulation = freeze); public primary sources
describe **co-training, not freezing**. The two imply opposite predictions, so the gate must resolve
it from primary evidence before §9.3 freeze.

## §0 RECIPE table (per-cell verified)

| checkpoint | backbone weights during FT? | knowledge-preservation mechanism | source (verified) |
|---|---|---|---|
| **PaliGemma-1** (`pt_224`) | **fine-tuned** (VLM pretrain) | — (no preservation device; this *is* the VLM pretrain hop) | PaliGemma report; the VLM-pretrain hop by construction trains the backbone. **VERIFIED** at the lineage/architecture level (E0a/E0b load same Gemma-1 frame). |
| **π0** (`lerobot/pi0_base`) | **fine-tuned** — full end-to-end, action-expert gradients flow INTO the backbone | **NONE** beyond joint training. Two-expert single transformer (PaliGemma 3B + ~300M from-scratch flow-matching action expert); experts interact only via shared self-attention; **no gradient insulation**. The KI paper later cites exactly this naive joint training as the cause of degraded language-following ("gradient interference"). | **fine-tune / joint**: pi0 paper arXiv:2410.24164 ("further train … with our data mixture"; two-expert, action expert ~300M from scratch). **Released-checkpoint code path**: openpi `src/openpi/models/pi0_config.py` `get_freeze_filter` — `'.*llm.*'` backbone filter appended **only if `'lora' in paligemma_variant`**, else returns `nnx.Nothing` → **backbone fully trainable** on the default non-LoRA path (**VERIFIED verbatim**, raw.githubusercontent.com/.../main). **Gradient-interference framing**: KI paper arXiv:2505.23705. |
| **π0.5** (`lerobot/pi05_base`) | **co-trained — NOT frozen** | **Insulated co-training** (knowledge preservation WITHOUT weight-freezing). Two devices keep the pretrained representations: (1) a **stop-gradient** in the attention layers that blocks the continuous flow-matching action expert's gradients from reaching the backbone — *"Gradients do not flow from the action expert to the backbone, insulating the knowledge of the backbone"*; (2) **web/VL co-training** that keeps refreshing pretrained representations. The recipe **explicitly rejects freezing**: *"VLM pretraining does not have sufficient representations for robotics—freezing doesn't work."* **CAVEAT (recipe-identity, below):** the *exact* recipe that produced the released artifact is bound to KI only by a non-authoritative source. | **co-train / not-frozen**: pi0.5 paper arXiv:2504.16054 ("co-training on heterogeneous tasks"; "We include web data (WD) to preserve the model's semantic and visual capabilities") (**VERIFIED**, Lens 1). **stop-gradient + "freezing doesn't work" + "formalizes the approach of π0.5"**: KI paper arXiv:2505.23705 — all three **VERIFIED verbatim** (arxiv.org/html/2505.23705v1). **Checkpoint→KI mapping (model-class)**: openpi README maps `gs://openpi-assets/checkpoints/pi05_base` to "the π₀.₅ model … trained with knowledge insulation" (**VERIFIED verbatim**). **HF card (artifact level)**: lerobot/pi05_base says "co-trained on robot demonstrations and large-scale multimodal data"; **never says "frozen"** and **never says "knowledge insulation"** (**VERIFIED verbatim**). **Config**: no pi05 openpi config sets a freeze filter — all leave `nnx.Nothing` (Lens 0, **VERIFIED**). |

**Driess et al. correction:** arXiv:2505.23705 authors are Driess, Springenberg, Ichter, Yu, Li-Bell,
Pertsch, Ren, Walke, Vuong, Shi, Levine. The prereg README's "Arora et al." is wrong; the README's
"frozen backbone" gloss is also wrong (see verdict). Fix both before/at §9.3.

## Per-checkpoint verdicts (the gate output)

- **PaliGemma-1 → FINE-TUNED.** The VLM-pretrain hop trains the backbone; no preservation device.
  *Prediction input:* backbone-rewriting hop. (Retention measured empirically; XGEN supplies the PG1
  datapoint — reuse, do not recompute.)
- **π0 → FINE-TUNED (naive joint), NO insulation.** Action-expert gradients flow into the backbone;
  the released default-path code freezes nothing. *Prediction input:* **backbone-rewriting → predict
  FORGET (partial).** Corroborated in-domain by the KI paper's own "gradient interference" attribution.
- **π0.5 → CO-TRAINED, NOT FROZEN.** Knowledge preserved by insulation (gradient blocking) + web/VL
  co-training, **not** by freezing weights. *Prediction input:* **shielded/co-trained → predict
  RETAIN**, but explicitly **NOT** because the backbone is frozen.

## Is π0.5 RESOLVED? — split the axes

| axis | verdict | resolved by primary evidence? |
|---|---|---|
| **frozen vs co-trained** (the gate's literal question) | **co-trained / NOT frozen** | **YES — RESOLVED.** Every primary source points the same way: config (`nnx.Nothing`), openpi README, HF card ("co-trained"), pi0.5 paper ("web data to preserve capabilities"), KI paper ("freezing doesn't work"). **Zero** sources support a weight-freeze. The README "frozen backbone" tag is a verified **MISNOMER**. |
| **exact recipe identity of the released artifact** (single-stage KI vs pi0.5 two-stage) | **NOT fully resolved** | **NO.** The two papers describe **DISTINCT** recipes — KI "formalizes the approach of π0.5 **and extends it** to develop a **single-stage** training recipe" (stop-gradient), while "**π0.5 first trains with only FAST tokenized actions, and then adds a randomly initialized action expert in post-training**" (**two-stage, no action-expert→backbone stop-gradient**) — both VERIFIED verbatim from arXiv:2505.23705. The released `pi05_base` is bound to the *single-stage KI* recipe only by **openpi issue #735's opener** (user h-zhao1997, **no maintainer reply**), whose own words are it used KI "**rather than** the initial approach described in the original π0.5 paper." The HF card never says "knowledge insulation," and the recipe-defining component (FAST-token action tokenization) was "**not released upstream**." So the artifact's exact recipe is bound by **inference**, not by an authoritative artifact-level source. |
| **runnable-config reproducibility** | **NOT reproducible** | **NO.** openpi "currently only support[s] the flow matching head for both π0.5 training and inference" (VERIFIED); the public `pi0.py` runs backbone+expert through one joint `llm()` call with **no `jax.lax.stop_gradient`** — the open *runnable* loop is an **unfrozen, uninsulated flow-matching fine-tuner** of a KI-produced checkpoint. It implements **neither** freezing **nor** the KI stop-gradient. |

**Net:** **pi05 is RESOLVED on the axis the gate asks about (frozen → NO; co-trained → YES)** and on
the prediction-relevant axis (shielded-from-destructive-gradient → RETAIN side). It is **NOT resolved**
on the finer axis of *which* non-frozen recipe produced the exact released bytes. **That residual does
NOT touch the registered prediction** — see the two-branch resolution below.

## Folding in the refutations (3 lenses)

| lens | refuted? | what it actually shows | fold |
|---|---|---|---|
| **0 — openpi config** | **false** | aimed at a "frozen" verdict; found every pi05 config leaves `freeze_filter=nnx.Nothing` → "frozen" has **zero** config support. This is the **strongest support** for "does NOT freeze," not a refutation. | Confirms co-train/not-frozen. Surfaces the runnable-loop residual (no stop-gradient in public `pi0.py`) — already in §0 "unverifiable." |
| **1 — pi0.5 paper** | **false** | paper says "co-training" + "web data to preserve capabilities"; a "frozen" label is what would contradict the paper. Confirms the verdict. Also: the **actual repo README already says "insulation," not a literal freeze** (lines 54–60) — the "frozen gloss to override" is the prereg §0 strawman, not the live README. | Confirms co-train/not-frozen. Lowers the stakes of the README misnomer (it's a prereg-§0 phrasing, not a live-doc error) — but still rename to "insulated co-training." |
| **2 — mapping reality** | **true** (on a **different axis**) | explicitly affirms "the coarse frozen-vs-cotrain bit … survives" and "No primary source anywhere supports a literal weight-freeze." Refutes the **stronger** claims: (a) "the two papers describe the SAME mechanism" — **FALSE** (KI single-stage stop-gradient ≠ pi0.5 two-stage; verified verbatim); (b) "pi05_base IS a KI-trained checkpoint" at confidence "high" — bound only by issue #735's non-authoritative opener, which itself says checkpoint ≠ pi0.5-paper recipe. | **ACCEPTED.** Demote the recipe-identity claim from "high / same mechanism" to "co-trained/not-frozen (high) + exact-recipe-identity unresolved (the two recipes are distinct; artifact↔KI bound by inference)." Triggers the **conditional two-branch** prediction below. |

**Majority test (the task's decision rule):** of 3 refuters, **0** could answer with primary evidence
that the backbone is **frozen** — all three independently confirm it is **not**. So we do **not** claim
frozen. We resolve to what the primary evidence supports: **co-trained / insulated, not frozen.**

## Residual risk (carried into §7 threats-to-validity)

1. **Recipe-identity (the genuine residual, Lens 2).** Whether the released `pi05_base` was produced by
   the **single-stage KI** recipe (stop-gradient) or the **pi0.5 two-stage** recipe (FAST-then-expert,
   web co-training, no stop-gradient) is **not settled by an authoritative artifact-level source**.
   Both are non-frozen knowledge-preservation recipes; they differ in *device*, not in the frozen-vs-
   cotrain bit. **This does not move the prediction** (both → RETAIN side), but it forbids attributing
   pi05's retention to a *specific* mechanism with confidence.
2. **Runnable-config non-reproducibility.** openpi's open loop is flow-matching-only and implements
   neither freezing nor the KI stop-gradient. The released artifact's recipe is confirmed at
   paper+README+card level, **not** at a runnable open-config level. (Irrelevant to VLAT, which runs the
   *backbone* in a text shell — we never train the recipe; we read the released weights.)
3. **README misnomer.** `paligemma1-pi0/README.md` already says "insulation" (lines 54–60), but the
   prereg §0 paraphrase ("Knowledge-Insulation (frozen backbone)", "Arora et al.") is wrong on **both**
   the freeze gloss **and** the author name. Correct at §9.3.

## Recommended pre-registration action — REGISTER A CONDITIONAL TWO-BRANCH PREDICTION for π0.5

The frozen-vs-cotrain axis is RESOLVED (→ co-trained/not-frozen), so π0.5's **RETAIN** prediction is
registered. But because the exact recipe-identity is **unresolved**, register it as a **conditional
two-branch** prediction so the mechanism attribution is honest and the result is scored correctly under
either branch:

- **π0** — register **predict FORGET (partial)**, **unconditional** (recipe RESOLVED: naive joint,
  no insulation, backbone-rewriting).
- **π0.5** — register **predict RETAIN**, with the mechanism as a declared two-branch:
  - **Branch A (if single-stage KI / stop-gradient produced the artifact):** RETAIN via *insulation*
    (gradient blocking removes the π0 "gradient-interference" failure mode) + web/VL co-training.
  - **Branch B (if pi0.5 two-stage produced the artifact):** **still RETAIN**, by a *different*
    mechanism — FAST-token backbone adaptation (no destructive continuous action-expert gradient in
    stage 1) + web/VL co-training in stage 2.
  - **Both branches predict RETAIN** (π0.5 ≫ π0 on `S_text`); they differ only in the *named device*.
    So the **headline H_recipe-predicts label is robust to the unresolved axis**; only the §9.6
    mechanism *attribution* is branch-dependent.

- **The single check that would settle the recipe-identity axis:** obtain an **authoritative
  artifact-level statement** of which recipe produced `gs://openpi-assets/checkpoints/pi05_base` —
  i.e. a **maintainer reply on openpi issue #735** (or an openpi/PI release note / HF-card update)
  confirming the released checkpoint was trained with the **single-stage KI stop-gradient** recipe
  vs the **pi0.5 two-stage** recipe. Until then, carry Branch A/B. (A weight-space proxy — `ESTIMAND-MECH`
  per-hop `‖ΔW‖_rel`/`f_perp` for `PG1→π0.5` — is *corroborating*, not authoritative, for recipe identity.)

**Gate status:** §0 CLOSED for the frozen-vs-cotrain question (RESOLVED: co-trained/not-frozen, all
primary sources agree). π0.5 registered as a **conditional two-branch RETAIN** prediction; π0 as an
unconditional FORGET. README "frozen / Arora et al." to be corrected at §9.3. Recipe-identity residual
named with its single settling check.
