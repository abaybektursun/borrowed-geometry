# VLAT result — does VLA fine-tuning delete the backbone's reasoning, and does the recipe predict it?

> Canonical numbers: `results/vlat/metrics.json`. Every value below points there. Prereg frozen at
> commit **c9c8773** (2026-06-08T01:10:08Z); predictions registered before the sealed run (blinding proof
> in `metrics.json.blinding`). Firewall: within-Gemma-1 numerics only; PG2 = labels only.

## Question & estimand
As the Gemma-1 backbone is fine-tuned `gemma-2b → PaliGemma-1 → π0 → π0.5`, does it delete free-standing
reasoning, and does each checkpoint's **verified training recipe** (RECIPE_VLAT.md) predict its retention?
Estimand: `S_text(c) = (c − FLOOR)/(BASE − FLOOR)`, the retained-reasoning fraction of each checkpoint's
**decoder** run as a standalone Gemma-1 text model in the swap-back shell (base `embed_tokens`+`lm_head`
reattached), measured by MMLU 5-shot (n=14042) and corroborated by wikitext perplexity.

## Registered predictions (sealed at freeze, from RECIPE_VLAT.md)
- **π0** = naive joint FT (action-expert gradients reach the backbone; no insulation) → **FORGET**.
- **π0.5** = co-trained + insulation (stop-gradient; **not** frozen) → **RETAIN** (two-branch; both → retain).

## Result — the retention ladder (full MMLU, n=14042)

| checkpoint | set | MMLU | ppl | **S_text [95% CI]** | frozen label (θ=0.10) |
|---|---|---|---|---|---|
| base `gemma-2b` | reference | 40.97 | 13.7 | **1.000** [0.934, 1.071] | — |
| PaliGemma-1 | discovery | 27.35 | 413 | **0.182** [0.122, 0.239] | retain (weak) |
| **π0** | sealed | 25.18 | 5.6e13 | **0.051** [−0.009, 0.109] | retain\* |
| **π0.5** | sealed | 25.27 | 5.6e6 | **0.056** [−0.006, 0.114] | retain |
| FLOOR (random) | null | 24.33 | 1.95e57 | 0.000 [−0.061, 0.058] | — |

Controls (`metrics.json.controls`): positive base 40.97 ≈ Gemma-1 anchor 42.3 (NOT the Gemma-2 51.3);
FLOOR ≈ 24.33 (4-choice chance); power gate PASS (BASE−FLOOR = 16.6pp). θ_forget = 0.10 calibrated on the
floor S_text band (upper-95 = 0.058), frozen at §9.3.

## Verdict — **H_recipe-predicts NOT CONFIRMED → boundary** (θ not moved post-hoc)

1. **No recipe split.** Both VLA hops collapse to ~floor (MMLU ≈ 25 = chance): base 1.000 ≫ PG1 0.182 ≫
   π0.5 0.056 ≈ π0 0.051 ≈ FLOOR 0.000. π0.5's co-training did **not** preserve free-standing reasoning in
   the base-text-shell readout; its S_text is statistically indistinguishable from π0 and from floor.
2. **The prediction fails on π0 and on the ordering.** π0 was predicted FORGET but the frozen θ=0.10 rule
   cannot pin it (S_text upper-CI 0.109 **lies just above θ by 0.009** — ≈ one-sixth of the ±0.06
   power-limited CI half-width, a power artifact not a retention signal) → labeled "retain" → **MISS**.
   π0.5 was predicted RETAIN but sits at floor (the "retain" label is label-agreement only, not real
   retention — `behavioral_match=false`); the predicted retention ordering π0.5 ≫ π0 fails (0.056 ≈ 0.051).
3. **H_modality-floor — CONSISTENT WITH (the boundary stated as the null, not a positive find):** both π0
   and π0.5 sit at floor, so the recipe contrast is unresolved → the recipe did **not** produce a split.
4. **Deletion, not suppression** (the perplexity OOD check, §2/§5): both π0/π0.5 have astronomically elevated
   ppl (5.6e13 / 5.6e6 vs base 13.7) → genuine functional deletion through the base interface, not
   format-suppression.
5. **H_weightspace-matches dissociation falsified (retain direction):** π0.5 carries the **larger** backbone
   ΔW (rel-Frob 0.94 vs PG1; π0.5-extract gate) yet is at floor like π0 → large ΔW **and** deleted behavior.

## Honest scope & limitations
- **Power caveat (prereg §7 threat #4, realized).** Gemma-1's narrow MMLU headroom (BASE−FLOOR = 16.6pp)
  gives S_text a ±0.06 CI even at n=14042 — enough to show both VLA hops are near floor, but **underpowered
  to FORMALLY pin them below θ=0.10**. The point estimates + the ppl collapse indicate deletion; the formal
  frozen-rule labels are "retain". We report the frozen-rule verdict and do not relabel.
- **Estimand — and the "deletion" caveat.** We measure reasoning recoverable via the **base-text-shell**
  readout (fixed base `embed_tokens`/`lm_head` over the extracted decoder), not robot-task success and not
  knowledge accessible only inside the VLA's own context. **"Deletion" here means inaccessible via the fixed
  base-text-shell — we do NOT distinguish truly-deleted from co-adapted-away-from-base-embed.** The ppl cliff
  rules out FORMAT-suppression (reasoning hidden behind garbled text), but **not** embedding co-adaptation;
  the decisive test (own-embed S_text ≫ base-embed S_text ⇒ co-adapted/preserved) was not run. The boundary
  is for this readout. (Positive control base 40.97 + PG1 0.182 confirm the instrument has dynamic range — it
  detects PG1's residual reasoning above floor through the SAME base-embed swap-back.)
- **FLOOR / θ single-seed.** FLOOR is single-seed (random decoder seed 1337); θ_forget=0.10 was frozen
  **pre-hoc** on this single-seed floor band (upper-95 = 0.058) — "not moved post-hoc" is established, but
  "robust" is not (multi-seed floor {0,1337,9999} would quantify floor-CI stability). Irrelevant to the
  deletion direction: π0/π0.5 MMLU ≈ 25 ≈ theoretical chance independent of the floor draw, ppl seed-independent.

## What this means for the program
The boundary theory's hopeful prediction — that the field's knowledge-preservation recipe (co-training +
insulation, π0.5) keeps the backbone's free-standing reasoning measurable — **does not transfer** to the
Gemma-1 VLA lineage's base-text-shell readout. Both π0 and π0.5 read at floor. This is a clean predictive
**boundary**: the recipe contrast did not produce the predicted retention split. The boundary is specifically
about the theory's **external validity across readouts**: the recipe papers (arXiv:2504.16054, 2505.23705)
claim co-training/insulation preserves semantic capabilities **for robot tasks** — a claim this study
extrapolated to **free-standing text reasoning measured text-only**, a domain jump the papers never make.
"Sound a priori" (from the recipe) ≠ "correct in this readout."

## Mechanism (DESCRIPTIVE / exploratory — `results/vlat/mechanism.json`)
Per-hop backbone ΔW from PaliGemma-1 (raw-ΔW `decompose`; the W12-sense f_perp, **not** PG2's W15 cotangent
f_perp=0.81 — firewall: PG2 label-only):

| hop | median rel-Frob | median f_perp | median eff-rank | frac > null p95 |
|---|---|---|---|---|
| PG1→π0 | 0.437 | 0.831 | 1159 | 0.04 |
| PG1→π0.5 | **0.942** | 0.814 | 1181 | 0.05 |

Both hops are **high-rank, out-of-span** rewrites (eff-rank ≈ 1160; f_perp ≈ 0.81 ≈ the dimension-counting
null — not enriched). **π0.5's ΔW is ~2× larger than π0's** (rel-Frob 0.94 vs 0.44) — the "insulating"
recipe produced the *bigger* rewrite — yet both checkpoints are at floor behaviorally. So ΔW **magnitude
and structure do not predict retention**: there is no weight-space fingerprint separating the recipes, and
the larger-ΔW checkpoint is no more deleted than the smaller. This corroborates the **magnitude↔behavior
dissociation** (§6) and is consistent with the null (both deleted, recipe-independent). It carries no causal
weight on its own — the behavioral S_text gate decides.

— Deliverable per prereg §9.8. Numbers regenerable from `results/vlat/metrics.json` + the S3 retention/
mechanism JSONs at the freeze commit.
