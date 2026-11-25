# Project B — VLAT: the VLA Reasoning Trajectory (pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **One paragraph, for the executing agent.** As the Gemma-1 backbone is fine-tuned into a
> flow-matching robot policy (π0) and then an open-world VLA (π0.5), **does it delete its
> free-standing reasoning, and does the training recipe predict whether it does?** You will trace
> one capability — free-standing knowledge/reasoning — across four checkpoints of **one substrate**
> (`gemma-2b → PaliGemma-1 → π0 → π0.5`), all Gemma-1 (18L), so the analysis is **numerical within
> the chain** (verdicts-only vs the Gemma-2 PG2 battery). The headline is a **pre-registered
> prediction**: from each checkpoint's *verified* training recipe, the boundary theory predicts its
> reasoning retention *before you measure it*. You do **not** run robot rollouts — you measure the
> backbone's retained reasoning, which needs no simulator. §0 is a hard gate: **verify the π0.5
> recipe first** (two public sources disagree). §9 is the runbook; §A/§B/§C are the organization,
> artifact, and journal requirements.

---

## 0. Status, provenance, and the RECIPE-VERIFICATION GATE
- **Type:** confirmatory predictive test (gate-1: cross-modality + recipe) with a practical readout
  (which reuse recipe preserves capability — the closest the program gets to gate-3 on a real system).
- **Study:** the Gemma-1 lineage `gemma-2b → paligemma-3b-pt-224 → lerobot/pi0_base → lerobot/pi05_base`.
  **Generation: Gemma-1 (18L) throughout** → numerical analysis is firewall-legal *within* the chain;
  **verdicts-only** against PG2 (Gemma-2).
- **Checkpoints (verified loadable):** E0a/E0b/`pi0_port` already extract the π0 backbone (18×7 decoder
  + norms; the port **drops `embed_tokens`** per openpi #669 — see §3 swap-back). π0/π0.5 are in
  **openpi** (`lerobot/pi0_base`, `lerobot/pi05_base`).
- **§0 RECIPE GATE — CLOSED 2026-06-07** (full resolution + per-cell sources + 3-lens adversarial refute
  in `RECIPE_VLAT.md`). Resolved from primary sources at claim level:
  | checkpoint | backbone weights during FT? | knowledge-preservation mechanism | source (verified) |
  |---|---|---|---|
  | PaliGemma-1 | **fine-tuned** (VLM pretrain) | — (this *is* the VLM-pretrain hop) | PaliGemma report; E0a/E0b same Gemma-1 frame |
  | π0 | **fine-tuned** (naive joint; action-expert grads reach the backbone) | **none** | pi0 paper arXiv:2410.24164; openpi `pi0_config.get_freeze_filter`→`nnx.Nothing` on the default non-LoRA path (verbatim) |
  | π0.5 | **co-trained — NOT frozen** | insulation (stop-gradient blocks action-expert grads) + web/VL co-training | pi0.5 paper arXiv:2504.16054; KI paper arXiv:2505.23705 (**Driess et al.**); openpi config (`nnx.Nothing`) + HF card ("co-trained …", never "frozen") |
  **README CORRECTION (this prereg's prior §0 was wrong on two counts):** `lerobot/pi05_base` is
  **co-trained, not frozen** (every primary source agrees; zero support for a weight-freeze), and
  arXiv:2505.23705 is **Driess et al.**, not "Arora et al." The **prediction (§1) is conditional on this
  table**, now filled. Recipe-identity of the released π0.5 bytes (single-stage KI vs pi0.5 two-stage) is
  unresolved, but **both branches predict RETAIN** (§11; `RECIPE_VLAT.md`) — the headline label is robust;
  only the §9.6 mechanism *attribution* is branch-dependent.
- **Freeze rule:** committing this file freezes it; tag = SHA + UTC. §6 immutable after freeze.
- **Provenance:** recompute every comparator into `BASELINES_VLAT.md` (run-id + S3 + SHA); never quote
  from prose; baseline discipline `scripts/compute_baselines.py`.

## 1. Mission tie-in, question, falsification table
**Mission / IFF.** This is the cross-modality external-validity test (discrete-token VLM → continuous
flow-matching VLA) **and** the predictive recipe contrast on real deployed systems — the one place the
theory can both *predict out-of-sample* and *speak to a practical recipe choice*.

**Question.** (a) Does fine-tuning the backbone into a VLA **delete** its free-standing reasoning?
(b) Does each checkpoint's **recipe predict** its retention, per the boundary theory: a recipe that
**rewrites the backbone's in-span routing** (naive full FT) deletes reasoning (like PG2-pt); a recipe
that **freezes / insulates / co-trains** the backbone (a parallel path) preserves it?

| # | Hypothesis | Prediction (conditional on §0 recipes) | Killed by |
|---|---|---|---|
| **H_delete-naive** | a backbone-rewriting recipe deletes reasoning | a checkpoint whose recipe rewrites the backbone has `S_text` at/near floor | such a checkpoint retains reasoning |
| **H_preserve-insulated** | a frozen/insulated/co-trained recipe preserves it | such a checkpoint retains `S_text` near base | it deletes despite insulation |
| **H_recipe-predicts** | retention is *predictable* from the recipe a-priori | the pre-registered per-checkpoint prediction matches the measured retention ordering | the ordering is uncorrelated with the recipe prediction |
| **H_modality-floor** | the VLM→VLA jump deletes reasoning regardless of recipe | **all** VLA checkpoints at floor, recipe-independent | recipe predicts a split |
| **H_weightspace-matches** | the *weight-space* carrier matches the behavior | ΔW carrier structure (f_perp, rank) tracks the retention per checkpoint | structure and behavior dissociate |

The headline readout is **H_recipe-predicts** scored on a **sealed** set of checkpoints (register the
prediction before measuring π0/π0.5). Confirmed ⇒ the theory predicts which VLA recipe preserves
reasoning, on real systems (gate-1 predictive + a practical prescription). A miss ⇒ a boundary
(the theory does not transfer to the VLA modality / recipe).

## 2. Estimands (ICH-E9 five attributes)
**ESTIMAND-RETAIN (per checkpoint; the trajectory readout).**
- *Population:* each checkpoint's **backbone decoder** (18×7 + norms), run as a standalone Gemma-1 text
  model in the **swap-back shell** (base `embed_tokens` + `lm_head` reattached — see §3), on MMLU 5-shot
  (`text_eval.mmlu_accuracy`) and wikitext-2 (`clean_text_perplexity`).
- *Contrast:* `S_text(c) = (c − FLOOR)/(BASE − FLOOR)` for `c ∈ {PaliGemma-1, π0, π0.5}`, BASE = base
  gemma-2b decoder, FLOOR = random decoder — the **retained-reasoning fraction** per checkpoint.
- *Variable:* per-item single-token-answer correctness (0/1); per-token CE for perplexity.
- *Intercurrent events:* OOD/format/suppression → **wikitext perplexity is the text-shell discriminator**
  (MMLU at floor WITH elevated ppl → genuine deletion; MMLU at floor but ppl near base → suppression).
  Blank-image (W11-A) is **inapplicable** to a decoder-only text shell (no vision tower) — a §9.3 refinement;
  the **action expert is excluded** (we run the *backbone* in a text shell, not the policy); divergent
  forward → fail-loud.
- *Summary measure:* `S_text(c)` with paired-bootstrap CI per checkpoint; the **retention ordering**
  across checkpoints is the trajectory.

**ESTIMAND-MECH (per VLA hop; within-Gemma-1, numerical).**
- *Population:* the backbone ΔW for each hop — `ΔW(PG1→π0)`, `ΔW(PG1→π0.5)` — paired by key
  (`gain_routing.matched_decoder_weight_matrices`).
- *Contrast:* `‖ΔW‖_rel` (rel-Frob, `pi0_port._rel_frob`), eff-rank (participation ratio,
  `weight_diff._participation_ratio`), and `f_perp` (`gain_routing.decompose` on the **raw ΔW** — the W12
  object, NOT PG2's W15 cotangent f_perp; never compared numerically) per hop, vs the dimension-counting
  matched-random null (`gain_routing.null_band`). **Recipe-derived expectation (§0, corrected):** π0.5 is
  **co-trained, NOT frozen**, so a near-zero-ΔW "insulation signature" is the WRONG expectation — the
  prediction is a *large* π0.5 ΔW with *retained* behavior (a magnitude↔behavior **dissociation**), while π0
  (naive joint FT) is backbone-rewriting. Mechanism prediction: behavior tracks the **recipe**, not the ΔW
  **magnitude** — `‖ΔW‖_rel` does NOT order retention. (DESCRIPTIVE/exploratory; the behavioral S_text is the gate.)
- *Summary measure:* per-hop `{‖ΔW‖_rel, eff-rank, median f_perp}` with CI vs null.

## 3. Design, the swap-back, and the Minimum Decisive Experiment
**The swap-back (load-bearing — the W11-A decoder-isolation method).** The π0/π0.5 port **drops
`embed_tokens`** and has no `lm_head`, so the backbone is not directly runnable as a text model.
Reattach the **base `gemma-2b` `embed_tokens` + `lm_head`** to each checkpoint's extracted decoder
(`pi0_port.remap_backbone_lm` → fresh Gemma-1 shell → strict-load), then run `text_eval`. This isolates
retained reasoning to the **decoder weights** (instrument-free), exactly as W11-A did for PG2.

**MDE = Phase 1 + Phase 2.** Phase 1 measures `S_text` for the four checkpoints (cheap text eval, no
rollouts). Phase 2 registers the recipe prediction (from §0) and scores it. Phase 3 (weight-space
mechanism) corroborates and is run alongside Phase 1 on CPU (near-free). **The minimum decisive object
is: pre-registered recipe prediction vs measured retention on the sealed {π0, π0.5} pair.**

## 4. Data & artifacts manifest
| artifact | source (reuse) | gate |
|---|---|---|
| 4 backbones | gemma-2b / paligemma-3b-pt-224 / lerobot/pi0_base / lerobot/pi05_base | E0a/E0b PASS; π0.5 extraction = same `pi0_port` (verify) |
| swap-back shell | `pi0_port.remap_backbone_lm` + base embed/head | strict-load 0 unexpected/missing per checkpoint |
| MMLU / ppl eval | `text_eval.mmlu_accuracy`, `mmlu_blankimg`, `clean_text_perplexity` | base gemma-2b repro published MMLU (positive control) |
| backbone ΔW | `gain_routing.decompose` + `matched_decoder_weight_matrices` + `reuse_estimators` | fp64 recon < 1e-10; `assert_18x7` |
| recipes | openpi source + arXiv:2505.23705 (cite-verify) → `RECIPE_VLAT.md` | §0 gate |
| comparators | `scripts/compute_baselines.py` → `BASELINES_VLAT.md` | §9.0 |

### 4.1 Discovery / confirmation split (blind analysis — principle #5)
- **Across-checkpoint split (the headline).** `{base, PaliGemma-1}` is the **discovery/calibration** set
  — used to fix `θ_forget`, the eval-noise band, the prompt-transform set, and to register the recipe
  prediction. `{π0, π0.5}` is the **sealed confirmation** set: the analyst who registers the recipe
  prediction (§9.3) does **not** see π0/π0.5 `S_text` until §9.6. The recipe-predicts verdict is scored
  **once** on this sealed set under BH-FDR. (This subsumes and formalizes the blinding I previously
  leaned on.)
- **Within-checkpoint item split.** sha1-bucket the MMLU `per_item_hash` (verified key) per checkpoint
  into a discovery half (threshold calibration on `{base, PG1}`) and a confirmation half (the reported
  per-checkpoint `S_text`).
- **Perplexity** is window-level (`per_window`) → corroborating only, never the headline split.
- **Label discipline (principle #7):** the **recipe-prediction** (a registered, blinded, sealed-set
  forecast) is **CONFIRMATORY**; the per-hop **weight-space mechanism** (`f_perp`, rel-Frob, eff-rank) is
  **DESCRIPTIVE corroboration (exploratory)** — it links structure to behavior but carries no causal
  weight alone.

## 5. Controls (trinity, frozen before the real contrast)
- **Positive:** base gemma-2b (swap-back shell) reproduces published MMLU (recompute); `decompose`
  recon < 1e-10; `assert_18x7` passes for every checkpoint.
- **Null:** FLOOR = random-decoder MMLU; the dimension-counting matched-random ΔW null for `f_perp`.
- **Shuffle:** row-shuffled ΔW collapses `f_perp`; prompt-transform recovery → suppression not deletion.
- **OOD/suppression:** wikitext perplexity per checkpoint (MMLU-floor WITH high ppl → deletion; MMLU-floor
  with near-base ppl → suppression). Blank-image is inapplicable to a decoder-only text shell (§2).
- **Recipe-blinding:** Phase 2's prediction is registered (committed) **before** π0/π0.5 `S_text` is
  computed — the analyst who sets the prediction does not see the measured retention.

## 6. Metrics & frozen decision rules
Immutable after §9.3. Non-waivable BH-FDR; paired-bootstrap CIs; ≥3 seeds where stochastic;
seed-instability = non-result.
- **Power gate [PASS]:** `MMLU_base − MMLU_floor = 16.64 pp ≥ 10 pp` (BASE 40.97, FLOOR 24.33; full MMLU
  n=14042, `results/vlat_retention_disc`) → read on MMLU.
- **Per-checkpoint deletion [θ FROZEN]:** `H_forget(c)` iff `S_text(c)` **upper-CI < θ_forget = 0.10**
  (calibrated: FLOOR S_text upper-95 = 0.058; θ set ~0.04 above the floor band) AND OOD/suppression rejected
  (perplexity, §2/§5). Else `H_retain(c)`. (Calibration: base S_text 1.000 [0.934,1.071]; PG1 0.182 [0.122,0.239].)
- **The prediction (headline):** register, per checkpoint, the predicted label `{forget, retain}` from
  its §0 recipe, **before** measuring π0/π0.5. **H_recipe-predicts CONFIRMED** iff the predicted labels
  match the measured labels on the sealed {π0, π0.5} set AND the retention ordering's rank-correlation
  with the recipe-severity ordering has CI excluding 0, BH-FDR-pass.
- **Mechanism link (DESCRIPTIVE/exploratory):** with the corrected recipe (§0: π0.5 co-trained, NOT
  frozen), the naive "insulated → small ΔW" rule is dropped. The registered mechanism expectation is a
  **magnitude↔behavior DISSOCIATION**: ΔW **magnitude** (`‖ΔW‖_rel`) does NOT order retention (π0.5 carries
  the larger ΔW yet is predicted to RETAIN; π0 the smaller yet predicted to FORGET). `H_weightspace-matches`
  is recorded as this dissociation; no causal weight rests on it — the behavioral S_text gate decides.
- **Firewall:** any comparison to PG2 is **label-only**; π0/π0.5/PG1 numerics may be compared to *each
  other* (same generation).

## 7. Threats-to-validity
| # | threat | effect | mitigation |
|---|---|---|---|
| 1 | π0.5 recipe wrong (sources disagree) | prediction pinned to a false premise | §0 hard gate: verify before freeze; prediction conditional on `RECIPE_VLAT.md` |
| 2 | embed_tokens-drop swap-back mis-wired | spurious deletion | base reproduces published MMLU in the shell (positive control), per checkpoint; HALT on fail |
| 3 | action expert leaks into the eval | not measuring the backbone | run the *backbone* in a text shell; action expert excluded; assert no action params loaded |
| 4 | Gemma-1 narrow knowledge headroom | underpowered deletion | power gate → perplexity fallback; disclose |
| 5 | numerically diffing across generations | firewall violation | numerics only within Gemma-1; PG2 = labels only |
| 6 | HARKing the recipe prediction post-hoc | invalid gate-1 | recipe prediction committed before measuring π0/π0.5 (§5 blinding) |
| 7 | "becoming a robot" conflates modality + recipe | mis-attribution | the recipe contrast (π0 vs π0.5, same modality) separates modality from recipe |

## 8. Honest scope
We measure the **backbone's retained reasoning**, not robot-task success — the action capability lives
in the **net-new flow-matching expert**, which a backbone text-eval does not touch (and which would need
LIBERO rollouts, deferred). So VLAT answers *"does the reuse delete the old reasoning, predictably from
the recipe,"* not *"how good is the robot."* The recipe prediction is the gate-1 headline; the practical
implication (which recipe to deploy to preserve reasoning) is real but is a *predicted prescription*,
validated against the field's own checkpoints — not a benchmark we ran.

## 9. Runbook (strict order; fail-fast; unblind-once)
**9.0 — §0 RECIPE GATE + PROVENANCE (no GPU).** Resolve the π0/π0.5 recipes (openpi source + papers,
claim-level) → `RECIPE_VLAT.md`. Recompute comparators → `BASELINES_VLAT.md`. Set the power gate, θ_forget.
**9.0b — REUSE-LEDGER RE-VERIFY (no GPU).** Re-run the §13 verification at the freeze SHA (signatures,
return keys, the swap-back shell still NEW, the **π0.5 extraction** status). Drift → correct before freeze.
**9.1 — WEIGHT-FREE DRY-RUN GATE (no GPU; proves the LOGIC, distinct from 9.2's WIRING).** Unit-test the
**NEW swap-back shell** for all 4 checkpoints on tiny tensors (strict-load 0 unexpected/missing; forward
shape correct; **assert no action-expert params loaded**); `decompose` round-trip < 1e-10; the `S_text`/ΔW
arithmetic and the `per_item_hash` discovery/confirmation bucketing on planted inputs; full pipeline minus
forward. **Gate: all pass before freeze.**
**9.2 — FAIL-FAST PREFLIGHT (~0.3 GPU-h; proves the WIRING).** `w11_preflight.py`: base gemma-2b in the
swap-back shell reproduces the **recomputed Gemma-1 published MMLU anchor** (§9.0; NOT 51.3) within tol. Gate.
**9.3 — REGISTER + FREEZE.** Write the per-checkpoint **recipe prediction** (forget/retain) into this
prereg; commit prereg + `RECIPE_VLAT.md` + `BASELINES_VLAT.md`; SHA + UTC. Predictions now sealed.
**9.4 — Phase 3 mechanism (CPU, ~minutes).** `pg run infra.aws_pg.jobs.vlat_mechanism --type
r7i.4xlarge --no-weights --s3-prefix results/vlat_mechanism --budget-min 90`. Per-hop ΔW
`{rel-Frob, eff-rank, f_perp}` + null; `results/vlat/mechanism.json`.
**9.5 — Phase 1 retention (~2–4 GPU-h).** `pg run infra.aws_pg.jobs.vlat_retention --type
p5.4xlarge,g6e.8xlarge --s3-prefix results/vlat_retention --budget-min 240`. `S_text` + perplexity +
blank-image + prompt-transform for all 4 checkpoints; `results/vlat/retention.json`.
**9.6 — UNBLIND-ONCE.** Apply §6; fill §11; score the sealed recipe prediction.
**9.7 — CRITIC-BEFORE-BELIEF.** Adversarial review of the swap-back, the recipe verification, the
blinding, the mechanism-behavior link. Regenerate figures after any fold.
**9.8 — STOP.** The deliverable is the recipe-predicts result (confirmed or boundary). Robot-task
(LIBERO) validation is explicitly out of scope (deferred N5a).

## 13. Instrument & code provenance — verified reuse ledger (principle #13)
> Verified against the tree via fan-out `wf_c037ff30` (not transcribed). **Re-verify at the §9.3 freeze.**

**Alignment keys:** MMLU = `per_item_hash = sha1(question[:64])[:12]` (parallel to `per_item`, from
`text_eval.mmlu_accuracy`/`mmlu_blankimg`) — pairs checkpoints per item and defines the §4.1 within-checkpoint
split. Weight-space = the **state_dict key string** per matrix (`matched_decoder_weight_matrices`).

**Reuse ledger — verified NEW vs REUSED:**
| item | status | exact (verified) |
|---|---|---|
| `text_eval.mmlu_accuracy / mmlu_blankimg / clean_text_perplexity` | REUSE | mmlu at text_eval.py:65/156/248; `per_item` ∥ `per_item_hash=sha1(q[:64])[:12]` (zip-safe); ppl window-level only (`per_window`); item-level. Uses the **base gemma-2b tokenizer** (fixed instrument), text-only, single-token |
| MMLU positive control (base vs anchor) | **RE-ANCHORED → 42.3** | `published=51.3` (text_eval.py:147 / w11_preflight.py:37) is **Gemma-2** — VLAT uses cite-verified **Gemma-1 2B 5-shot MMLU = 42.3** (arXiv:2403.08295 Table 6 + google/gemma-2b card), **wide** tol (single-token harness ≠ report). Base shell measured **40.94** (§9.2) ✓ |
| `gain_routing.decompose(w_before, w_after, …)` | REUSE (**access fix**) | returns a **dict** (21 keys incl. `f_perp, E_gain, in_span_energy, out_of_span_energy, route_energy, recon_residual`), **NOT a 6-tuple** → `d=decompose(…); d['f_perp']`. fp64, `recon_residual` < 1e-10 |
| `gain_routing.matched_decoder_weight_matrices / matched_random_delta / null_band / _svd_fp64` | REUSE (**semantics fix**) | `matched_decoder_weight_matrices(pg=AFTER, l0=BEFORE)` → **absolute** `{key:(w_before,w_after)}` (NOT ΔW); caller forms `dW=wa−wb`. `null_band` analytic/rotation-invariant (loops internally); `_svd_fp64` fp64 |
| rel-Frob + eff-rank + signed-a | REUSE (**location fix**) | rel-Frob = `pi0_port._rel_frob`; eff-rank = `weight_diff._participation_ratio` ((Σσ)²/Σσ²); `signed_a` in `reuse_estimators`. `n_layers==18` asserted in callers (`assert_18x7` / `e2_lm_geometry`) |
| `pi0_port.remap_backbone_lm / decoder_matrices / assert_18x7` (π0 backbone) | REUSE | π0 extraction verified (embed_tokens dropped); `BACKBONE_LM_PREFIX=paligemma_with_expert.paligemma.model.language_model.` |
| **π0.5 (`lerobot/pi05_base`) extraction** | **VERIFIED → REUSE** (§9.0b `vlat_pi05_extract_gate`) | same prefix as π0; 18×7 complete; expert-absent; K/V **identity-convention** at all 5 probed layers (no swap/transpose). **FINDING:** large co-training ΔW vs PG1 (median rel-Frob 0.94, max 1.51 @ last-layer MLP) — π0.5 co-trained, not frozen — recorded, not an artifact |
| **swap-back shell** = `vlat_swapback.build_swapback_sd / load_swapback_model` | **BUILT + §9.1 PASS** | runnable Gemma-1 (base `google/gemma-2b` embed+lm_head fixed) over an extracted decoder; ported `contrast_a1._lm_swap_state_dict` re-wired (base fixed, decoder variable); strict-load + leak/shape/extra guards; weight-free dry-run **8/8** (§9.1) |
| `RECIPE_VLAT.md` recipe resolution | **NEW (verification artifact)** | §0 gate: openpi source + arXiv:2505.23705, claim-level |
| `vlat_retention.py · vlat_mechanism.py · vlat_figures.py` | **NEW** | orchestration; reuse the figure-job idiom (BUCKET const, `_fetch` via `aws s3 cp`, savefig png+pdf, `--no-weights --type c7i.xlarge`) |

**Action-expert exclusion (verified):** the swap-back loads only the 18×7 decoder matrices + norms; assert
**no action-expert params** are present in the runnable shell (we measure the backbone, not the policy).

**PG2 verdict references (label-only; verified on `main`, commit b9d0366 — W15 merged):** `H_forget`,
`H_distributed`+`H_subspace-privileged`, `I-RANK-TAIL × R-ANTI` / `f_perp=0.81`.

## A. Organization (Requirement 1)
```
studies/lineage/paligemma1-pi0/
  research/
    2026-06-07_vlat_vla_reasoning_trajectory_prereg.md   ← this file (frozen at §9.3)
    2026-06-07_vlat_journal.md                           ← append-only journal (§C)
    RECIPE_VLAT.md                                        ← verified per-checkpoint recipes (§0)
    <date>_vlat_result.md                                ← result doc (§9.6)
    BASELINES_VLAT.md                                     ← recomputed comparators (§9.0)
  results/vlat/                                           ← retention.json, mechanism.json, metrics.json, controls.json
  figures/vlat_figures/                                   ← PNG + PDF (§B)
infra/aws_pg/jobs/vlat_retention.py                       ← Phase 1 (GPU)
infra/aws_pg/jobs/vlat_mechanism.py                       ← Phase 3 (CPU)
infra/aws_pg/jobs/vlat_figures.py                         ← weight-free figure generator (CPU)
```
Commit **specific files only**. Branch `vlat/reasoning-trajectory`, off `main`. VLAT Phase 1's PG1
datapoint **reuses XGEN's PG1 deletion measurement** (cite it, don't recompute).

## B. Artifacts & visualizations (Requirement 2)
- **`results/vlat/metrics.json`** — every cited number: `S_text(c)` + CI for all 4 checkpoints, per-hop
  `{rel-Frob, eff-rank, f_perp}` + null, perplexity ratios, the recipe-prediction-vs-measured table —
  each with `{run_id, s3_path, commit}`.
- **`results/vlat/controls.json`** — positive (base repro), FLOOR, null, shuffle, OOD, blinding record
  (prediction commit SHA precedes the measurement run-id).
- **Per-unit tables** — per-subject MMLU per checkpoint, per-matrix `f_perp` per hop (parquet/json).
- **Figures** (`infra/aws_pg/jobs/vlat_figures.py`, weight-free from S3 JSON, CPU, PNG dpi=150 + PDF):
  **F1** the **retention trajectory** — `S_text` across `base → PG1 → π0 → π0.5` with CI bands, FLOOR
  line, and the **recipe annotation** per checkpoint; **F2** the **recipe-predicts** panel — predicted
  vs measured label per checkpoint, prediction-commit-SHA in the footer (the blinding proof); **F3** the
  **mechanism link** — per-hop ΔW `{f_perp, rel-Frob}` vs null, colored by the behavioral label.
  Each figure: CI, null overlaid, finding in title, provenance footer (`run_id · commit · input-hash ·
  BEHAVIORAL/WEIGHT · FIREWALL:within-Gemma-1`). **Artifact registry** maps every figure/number → script
  + input hash + DISCOVERY/CONFIRMATORY tag. Regenerate after any fold; commit with the result.

## C. Research journal (Requirement 3)
`2026-06-07_vlat_journal.md`, **append-only**, pi-lineage format:
- **Header:** the §9 runbook DAG + a live status table (`step | decides | status | provenance`), plus a
  **`RECIPE_VLAT` resolution log** (each source checked, claim-level, with the verdict).
- **Per entry:** dated header → prose (what ran + exact `pg run …` command) → result (every number with
  S3 path) → reasoning → decisions/surprises/dead-ends → infra lessons. **Firewall stamp** on every
  comparison (within-Gemma-1 numeric vs PG2-labels). **Blinding stamp** on Phase 2 (the prediction was
  committed at SHA X before the measurement at run-id Y). Every number points to its artifact.

## 11. Prediction grid (recipe prediction registered at §9.3, measured at §9.6)
| checkpoint | recipe (§0, verified) | **predicted label** (registered) | measured S_text + CI | measured label | match? |
|---|---|---|---|---|---|
| gemma-2b (base) | pretrain | (reference = 1.0 = BASE) | 1.000 [0.934, 1.071] (MMLU 40.97) | — | — |
| PaliGemma-1 | VLM FT (backbone trained) | calibration, not a sealed target | 0.182 [0.122, 0.239] (MMLU 27.35) | retain (weak) | — |
| π0 | naive joint FT (backbone-rewriting; no insulation) | **FORGET (partial)** | 0.051 [−0.009, 0.109] (MMLU 25.18, ppl 5.6e13) | retain\* (label only; at floor) | **MISS** |
| π0.5 | co-trained + insulation (NOT frozen) | **RETAIN** (two-branch) | 0.056 [−0.006, 0.114] (MMLU 25.27, ppl 5.6e6) | retain\* (label only; at floor) | label-only; behavioral_match=**false** |
| **H_recipe-predicts** | — | registered at freeze c9c8773 (precedes run-id) | — | both at floor → NO split | **NOT CONFIRMED → boundary** |

\* The frozen θ=0.10 rule labels both π0/π0.5 "retain" because their power-limited upper-CIs (0.109/0.114)
lie just above θ; behaviorally both are at floor (S_text ≈ 0.05, indistinguishable from FLOOR 0.000 and from
each other; ppl astronomically elevated → deletion not suppression). The predicted forget/retain **split did
not materialize** (ordering π0.5 ≫ π0 fails). θ was **not** moved post-hoc. See `results/vlat/metrics.json`
+ `2026-06-08_vlat_result.md` (§9.7 critic: 0 fatal, result survives — power-limited boundary).

**Definition of done:** [ ] §0 recipes verified + cited (`RECIPE_VLAT.md`); [ ] §13 reuse ledger
re-verified at freeze (incl. **π0.5 extraction** NEW/VERIFY resolved); [ ] the **NEW swap-back shell**
logic dry-run-validated weight-free for all 4 checkpoints *before* freeze (asserting no action-expert
params); [ ] Gemma-1 MMLU anchor recomputed (not 51.3); [ ] thresholds calibrated on `{base, PG1}`
discovery; recipe prediction committed *before* measuring the **sealed `{π0, π0.5}`** set (blinding +
commit-SHA-precedes-run-id proof in `controls.json`); [ ] per-checkpoint headline on the confirmation
half by `per_item_hash`; [ ] recipe-prediction labeled confirmatory, mechanism descriptive; [ ] positive
control per checkpoint; [ ] power gate; [ ] every number CI + null; [ ] within-Gemma-1 numerics only,
PG2 label-only; [ ] BH-FDR; [ ] grid filled; [ ] mechanism-behavior link reported; [ ] figures
regenerated post-critic; [ ] result stated as recipe-predicts-CONFIRMED / boundary / underpowered.

## 12. Compute budget & references
**Budget (GPU-h only; staged):** 9.0–9.1 = 0 (CPU). 9.2 ≈ 0.3. 9.4 mechanism ≈ 0 GPU (CPU). 9.5
retention ≈ 2–4 GPU-h (4 checkpoints × eval). **Total ≈ 3–5 GPU-h.** No robot rollouts. (LIBERO
action-success = a separate, deferred study.)
**References (verify at freeze, §0/§9.0):** Physical Intelligence π0 / π0.5; Knowledge Insulation
(arXiv:2505.23705 — verify the mechanism, do not assume); openpi source for the recipes; the PG2
verdict docs (labels only). No external citation enters the result without a claim-level check.

*The deliverable is the recipe-predicts result: the boundary theory forecasting, on real deployed VLAs,
which reuse recipe preserves reasoning — a gate-1 predictive win and a predicted deployment prescription
— or a clean boundary where the theory does not transfer.*
