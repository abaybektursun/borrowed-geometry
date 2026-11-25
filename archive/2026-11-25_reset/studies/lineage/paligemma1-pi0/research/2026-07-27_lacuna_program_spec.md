# LACUNA — program pre-registration: fill the audited hop×axis gaps on the production lineage

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **The measured object is the lineage map itself.** The mission sentence — *what changes and what is
> preserved as we fine-tune production-grade models* — was audited (2026-07-27) as a hop×axis matrix
> over `gemma-2b → paligemma-3b-pt-224 (PG1) → π0 / π0.5`. The audit found the program's coverage
> lopsided: the *preserved/destroyed* half of the sentence is deep (text thread), the *changed/installed*
> half is nearly empty. LACUNA is one program that fills every fundable empty cell and documents an
> explicit unblock gate for every cell it does not fund. Its centerpiece converts the patchwork into a
> **single-instrument behavioral ladder**: one shell, one battery, every lineage stage.

## 0. Status & provenance

- **Type:** pre-registration (confirmatory where sealed; discovery/census where marked). **NOT YET FROZEN.**
- **Pre-freeze amendment 2026-07-27-b:** mm battery widened from {VQAv2, COCO-CIDEr} to
  {VQAv2, COCO-CIDEr, TextVQA, RefCOCO-loc} — both added scorers verified already present in
  `battery_tasks.py` (OCR and spatial-grounding faculties were unrepresented). m updated 14 → 18.

### 0.1 Pre-freeze amendments 2026-07-27-c (implementation pass; all made BEFORE freeze)

Every amendment below was forced by an artifact, a key inventory, or a G0 dry-run FAILURE — none
was chosen after seeing a result. Each names what it changes and which direction it is conservative in.

| # | change | why (the artifact that forced it) | direction |
|---|---|---|---|
| **A1** | R6's matched-random ΔW is matched to the **PG1→π0 LM ΔW** | §1.3/§2.1 said "matched-random-ΔW on the PG1 LM" without naming a hop. R6 is the floor the VLA-hop rows are scored against; matching a different hop's magnitude makes S uninterpretable. | neutral (defines the estimand) |
| **A2** | own-embed shell writes the policy's 257152-row tied head into rows [0:257152] of PG1's **257216**-row table, keeping PG1's rows [257152:] | safetensors headers: policy head `[257152, 2048]`, PG1 embed `[257216, 2048]`; PaliGemma's `<image>` placeholder id **257152** lives in that pad region and its embedding is overwritten by projected image features every forward. Truncating would delete the image placeholder and break the mm forward. | inert (the kept rows are a placeholder + padding) |
| **A3** | STITCH-0's random projector is a **Frobenius-matched Gaussian**, not default `nn.Linear` init | default init emits near-zero image tokens → a trivially dead pre-point that would inflate Δ_install by construction | conservative (strongest honest pre-point) |
| **A4** | STITCH-0 keeps PG1's extended-vocab embed/lm_head as the fixed IO instrument | gemma-2b's 256000-row table has no `<loc>`/`<seg>`/`<image>` rows, so RefCOCO's output space would not exist for the row at all; the `contrast_a1` convention is decoder-swap-with-fixed-IO | conservative — the pre-point retains PG1-trained embeddings, so **Δ_install is a LOWER bound on the install** |
| **A5** | `consumed` := **S ≤ θ_null AND upper95(S) < 0.5** (was: upper95(S) < θ_null) | **the G0 dry-run FAILED the spec's own mandated replay** ("a synthetic 'policy ≈ null' row must emit `consumed`"): θ_null is smaller than S's sampling half-width, so a true floor row cleared it ~half the time and read `partial`. The label is now a band-membership statement about the point estimate; the confirmatory evidence standard (`p_above_band` on the bootstrap draws) is UNCHANGED. The added clause is a guard in the other direction — a row whose CI cannot exclude retention is `partial` + `underpowered`, never `consumed`. | tightens `consumed` against false retention claims; leaves T1/T2 untouched |
| **A6** | S CIs use an **item-paired** bootstrap (one index vector per draw across rows) | §4.3 mandates per-item pairing and the rows are single-pass evals on shared items; the ledger's `bootstrap_S_ci` is a per-**seed** resampler with no pairing available | tighter and correctly paired |
| **A7** | BH family size m is **counted from the tests actually run**; every gate-VOIDed test is listed by id and excluded | the §7 list has 18 labels but T9 is "per policy, 2 tests" → 19 actual tests; and §7 named no exclusion rule for Arm-3 tests if the arm is VOID or budget-cut | prevents a silently shrinking family |
| **A8** | added rows **R4b/R5b** (policy VLM under PG1's embedding table, VQAv2 only) and census sub-arm **2f** (policy tied head vs PG1 embed rows) | the mm ladder inherited PCR's own-vs-base-embed confound with no control; 2f is one matrix subtraction and decides whether R4/R4b *can* differ at all | adds a control the spec lacked |
| **A9** | the discovery/confirmation key is the house `projector_ablation._content_hash` = md5(full prompt ⊕ 32×32 image bytes) | §4.2 asked for sha256(full question ⊕ image_id); the house key is already the loaders' dedup + alignment key and is equally untruncated (the W11 `q[:64]` collision lesson is about truncation, not the digest) | equivalent |
| **A10** | the TEXT ladder reports S against **both** PG1 (lineage denominator) and base gemma-2b (power denominator), each with its own G3 gate | `results/vlat/metrics.json`: PG1 MMLU-MCQ **27.35** vs random-decoder floor **24.33** — a 3.0pp band, far under G3's 15pp. With PG1 as CEILING the text axis has almost no power *by construction*. Registered expectation: the 4A-cloze cell is likely power-limited on the MCQ axis; the cloze axis may have more range (REPRICE). | disclosed; the text axis carries **no** confirmatory weight either way (the frozen family contains no text test) |
| **A11** | `inherit_pg1.eval_pg1` additionally returns `cand`/`ref` for corpus tasks | a corpus metric has no per-item score, so an item-paired bootstrap across rows can only be built from the banked candidate/reference strings. Purely additive; no existing caller reads them. | none |
- **Freeze mechanics:** branch `science/lacuna` from `main` @ `dd787e1`; worktree `../ntm-frozen-gemma-lacuna`
  (symlink `.pgvenv` from the main repo before any `pg run`); tags `lacuna-freeze-<arm>-<date>` + spec
  sha256 + UTC at freeze. The reuse ledger (§13) is re-verified line-by-line against the tree at freeze.
- **Parents (verdicts only — recompute every number from its artifact):**
  - The matrix audit (this doc's §1.1) — sourced from `studies/lineage/RESEARCH_INDEX.md` and the result
    docs cited per cell; audited 2026-07-27.
  - `2026-06-08_vlat_result.md` — the text ladder (MMLU-MCQ + wikitext ppl, all four checkpoints); the
    16.6pp-headroom power lesson; S_text estimand shape.
  - `2026-06-17_ownembed_journal.md` — own-embed recovery of the policy `lm_head` (tied) — the re-shell move.
  - `2026-06-19/20_policy_content_readout / read_from_passage_control` — the cloze instrument; the
    matched-random-ΔW generic-damage null; the text-shell scope bound (binds this program's shell too).
  - `2026-06-12_sav_a_result.md` — savings estimand (curve-AUC vs a shared floor ladder); the text axis
    LACUNA mirrors on the action axis.
  - `2026-06-18_n5a_libero_aws_probe.md` — LIBERO/EGL runs on AWS pg; official `lerobot-eval` harness;
    `pc_success` readout; the eval unit there was `lerobot/pi05_libero_finetuned` (off-chain further-FT).
  - `2026-07-17_quorum_spec.md` §readout + `_cleave_shared.py` — the multimodal collateral battery
    (`vqav2`, `coco_cider`) and its eager + base-ppl-gate conventions.
  - `2026-05-31_trajectory_research_plan.md:56` — the vision-tower axis, planned day one, never executed.
- **Baseline discipline.** Every baseline recomputed at analysis time: `python scripts/compute_baselines.py
  > docs/BASELINES.md` + commit SHA for anything it covers; base ppl anchor = the invcore-FUNC reference
  (22.42583, digit-exact), recomputed on every model load, never quoted from prose. No number in this spec
  is a threshold imported from a prior report; every frozen cut is control-calibrated at run time or a
  pre-set convention labeled as such.
- **Firewall.** Gemma-1/PG1/π0 numbers only. PG2 results (W1, W8, A1, W4/W9) enter as *verdicts for
  cross-reference*, never as thresholds or expected magnitudes.
- **Object conventions.** "π0 re-shell" = the policy's own weights (vision tower + projector + 18L LM
  backbone + own-embed tied `lm_head`) loaded into the PG1 VLM architecture, eager attention. All
  out-of-span numbers in Arm 2 are **raw-ΔW** objects (never compared to install-gradient f_perp — the
  two-objects rule, `memory/reference_fperp_two_objects.md`).

## 1. Mission tie-in, the gaps, the decision, hypotheses

### 1.1 The cells this program fills (from the 2026-07-27 audit)

| cell | gap | LACUNA arm |
|---|---|---|
| 5C/5D-mm | did the VLA hop consume the multimodal capability? (unmeasured) | **Arm 1 (MDE)** |
| 5A | install contrast has no pre-point (no stage-0 stitch) | Arm 1, rows R1/R2 |
| 4A-cloze | cloze readout skips PG1 | Arm 1, text battery on R3 |
| 5C/5D-action | control never measured on-chain; only an off-chain FT point | **Arm 3 (gated)** |
| 8A–8D | vision tower: planned day one, never measured | Arm 2a/2b |
| 1A | rank/depth profile of the gemma→PG1 ΔW | Arm 2c |
| 2A | text-geometry preservation gemma→PG1 (W8-analogue) | Arm 2d |
| 1C/1D, 2D | VLA-hop ΔW structure; π0↔π0.5 adjacency | Arm 2e (census) |
| row 3 (SAE) | instrument-blocked | **not funded** — unblock gate §1.4 |
| 7C (locus @ VLA hop) | range unknown | **conditional** — trigger §1.4 |

### 1.2 The decision

Arm 1: if the multimodal capability **survives** in π0 (readable through the shell), the VLA hop's
consumption is *text-specific* — the preserved-faculty map gains its first positive cell at the deployed
end, behavioral instruments at π0 have range (unlocking locus work, §1.4-E2), and "reuse of the VLM
faculty inside a policy" becomes a live practical direction. If it is **consumed**, naive-VLA consumption
is *total* for non-action capabilities, all behavioral text/mm instruments at π0 are closed by scope, and
future π0 work must be weight-side or action-side. Opposite next programs → the experiment adjudicates.

Arm 2: byte-level and spectral answers for the cells any future weight-side claim will cite; the vision
byte-compare alone decides whether "the VLA hop rewrote the VLM" extends to the vision tower at all.

Arm 3: whether the robot-data FT **installed** an adaptation advantage for control (the mirror of SAV-A's
consumed text advantage). If yes, the mission sentence gets its first measured *installed* substrate on
the production chain; if no (π0 ≈ PG1-init at matched budget), the hop's value is data-not-substrate —
opposite implications for backbone reuse in robotics.

### 1.3 Competing hypotheses + falsification tables

**Arm 1 (LADDER) — primary readout: S_vqa(π0 re-shell)** (S per §2.1; null band per §6.1):

| id | hypothesis | prediction on primary |
|---|---|---|
| **H_selective** | VLA FT consumed free-standing text but NOT the vision-language faculty | S_vqa(π0) partial-or-retained (above null band); Δ_perception(π0) > 0 |
| **H_uniform** | VLA FT consumed every non-action capability | S_vqa(π0) inside null band **while** shell gates G1/G4 pass on PG1 |
| **H_shell** (boring) | the re-shell forward is OOD; nothing is readable, consumed or not | policy rows ≈ null AND Δ_perception(π0/π0.5) ≈ 0 → verdict capped at scope (G5) |
| **H_recipe-mm** | π0.5's web/VL co-training preserved mm capability where π0's naive FT did not | S_vqa(π0.5) − S_vqa(π0) > 0 (registered direction) |
| **H_install-binding** | the A-hop install is perception–language binding, not language prior | acc(PG1) ≫ max(acc(stitch-0), acc(question-only)); Δ_perception(PG1) > 0 |

| hypothesis | killed by |
|---|---|
| H_selective | S_vqa(π0) upper-CI inside the null band with G1/G4 passing |
| H_uniform | S_vqa(π0) lower-CI above the null band, or Δ_perception(π0) > 0 (image information demonstrably flows) |
| H_shell | Δ_perception(π0 or π0.5) > 0, or any policy text/mm row beats the null band (something IS readable) |
| H_recipe-mm | paired π0.5−π0 CI straddling 0 or negative |
| H_install-binding | acc(PG1) ≈ stitch/question-only (the "install" was language prior + trivial projection all along) |

Note H_uniform vs H_shell: G4/G5 (§6) separate them only partially — the pre-committed residual scope
language is §6.1-G5. This is the RFP limit, inherited knowingly; Δ_perception is the added discriminator
RFP did not have.

**Arm 2 — per sub-arm** (confirmatory only where marked):

| id | hypothesis | killed by |
|---|---|---|
| **H_vision-frozen** (2a, confirmatory) | π0 (π0.5) vision tower is byte-identical to PG1's | any stored-dtype mismatch (max |Δ| > 0) |
| **H_vision-preserved** (2a, confirmatory; only if not byte-frozen) | vision subspaces survive beyond a matched-rotation null | median principal-subspace overlap ≤ the analytic matched-random null band (w12 infra) |
| **H_fullrank-A** (2c, confirmatory) | gemma→PG1 LM ΔW is full-rank-like (W1 verdict replicates) | median stable-rank below the Frobenius-matched random-ΔW null band |
| **H_geom-preserved-A** (2d, confirmatory) | base text geometry survives the VLM install (W8-analogue) | P (normalized overlap, §2.2) < 0.25 band |
| 2b, 2e | census, exploratory — no confirmatory weight | — |

**Arm 3 (CONTROL-SAV) — primary readout: savings(π0) vs PG1-init at matched budget:**

| id | hypothesis | prediction |
|---|---|---|
| **H_control-installed** | the robot-data FT built a control substrate PG1 lacks | savings(π0) > 0 sig; U4 (random-VLM) ≪ U3 (PG1-init) |
| **H_generic-VLM** | the VLM alone carries it; robot-data FT added no measurable substrate at this budget | savings(π0) ≈ 0 with U3 ≫ U4 |
| **H_no-transfer** (boring ceiling) | fresh action expert dominates everything; backbone identity irrelevant | U1 ≈ U2 ≈ U3 ≈ U4 (dynamic-range VOID §6.3) |

| hypothesis | killed by |
|---|---|
| H_control-installed | savings(π0) CI straddling 0 at both budget points |
| H_generic-VLM | U3 ≈ U4 (PG1 backbone no better than random) or savings(π0) > 0 sig |
| H_no-transfer | any significant separation among U1–U4 |

### 1.4 Cells NOT funded — documented verdicts with unblock gates

- **E1 — row 3 (SAE features), all hops: INSTRUMENT-BLOCKED.** No Gemma-1 SAE suite exists, and FLENS
  showed text-trained SAEs go OOD on the multimodal forward (gate on cosine/behavior, not variance-EV).
  Unblock gate: a Gemma-1-2b SAE trained on the PG1 multimodal stream passing FLENS-style
  cosine+behavioral gates. Not funded here: instrument-build cost is a program of its own; the PG2
  verdict (W4/W9, no new features) stands for verdict-level cross-reference.
- **E2 — 7C (locus/patching at the VLA hop): CONDITIONAL.** Trigger = Arm 1 finds any non-floor policy
  readout (S partial/retained on any task, or Δ_perception > 0). Then a LATLOC-analogue (PG1→π0
  residual transplant on the surviving readout) has range and gets its own prereg. If Arm 1 floors
  everything, the cell is **closed by scope** (no readout with range exists; recorded as such).
- **E3 — trained-projector stitch ceiling** ("how much of the install is projector-only"): out of scope;
  the random-projector null (R2) is the pre-point the install contrast needs. Unblock: a follow-up if
  T6 (Δ_install) lands and decomposing it becomes decision-relevant.

## 2. Estimands

### 2.1 Arm 1 — the ladder

- **Population:** VQAv2 validation (streamed — full load overflows), n=4,000 items, seed-fixed sample;
  COCO-caption Karpathy val n=2,000; TextVQA val n=2,000; RefCOCO val (loc) n=2,000; MMLU house set
  (the n=14,042 bank) for MCQ+cloze; the RFP task bank (n=2,000); wikitext windows (house
  `_ppl_blankimg` alignment). Discovery/confirmation split §4.2.
- **Treatment/contrast:** checkpoint row × forward condition. Rows: R1 `gemma-2b` question-only (text
  forward); R2 STITCH-0 = SigLIP-so400m release + **random projector** (2 seeded draws) + `gemma-2b`;
  R3 PG1 native-in-shell (ceiling + shell-identity); R4 π0 re-shell; R5 π0.5 re-shell; R6 matched-random-ΔW
  on the PG1 LM (per-matrix Frobenius-matched; the PCR null, REUSED) — the **achievable-damage floor**;
  R7 random-decoder (reported, not the floor). Every mm row runs paired {real image, gray-128 image}.
- **Variable:** VQAv2 official soft accuracy (per item); CIDEr-D (corpus, item-bootstrap); TextVQA acc
  (`_textvqa_score`, per item); RefCOCO localization score (`_refcoco_score`, box-decode IoU, per item);
  MMLU-MCQ acc;
  cloze acc (PCR instrument); RFP 4-way acc; wikitext ppl. **Δ_perception = acc(real) − acc(gray)**, paired
  per item.
- **Intercurrent events:** unparseable generation → scored 0 (VQA convention) + logged count; checkpoint
  load/key failure → the row is VOID, never silently skipped; OOM/disk → re-run once on the larger
  instance class, then VOID.
- **Summary measure:** per (row, task): mean with item-bootstrap 95% CI, and
  **S = (score − FLOOR)/(CEILING − FLOOR)** via `battery_tasks.bootstrap_S_ci` (n_boot=10,000) with
  FLOOR := R6, CEILING := R3. Paired contrasts use the per-item key (§4.3).
- **Instrument identity:** `inherit_pg1.eval_pg1` (`infra/pg/inherit_pg1.py:177`) + the
  `_cleave_shared.make_battery_ctx` mm tasks; cloze/MCQ via the PCR own-embed shell
  (`policy_content_readout.py`); reading via `read_from_passage_control.py`; **eager attention
  everywhere** (the sdpa prefix-LM bug); base-ppl gate on every LM load; own-embed extraction via
  `ownembed_extract_gate.py` for R4/R5.

### 2.2 Arm 2 — weight/geometry census

- 2a: **max|Δ| (stored dtype)** between vision-tower state dicts (π0 vs PG1; π0.5 vs PG1) — byte test;
  then per-layer ‖Δ‖/‖W‖, stable rank, principal angles of top-k left/right subspaces vs the **analytic
  matched-random rotation null** (w12 infra, REUSED). Population: every vision-tower matrix; summary:
  per-layer profile + median with bootstrap CI over matrices.
- 2b: same profile for PG1-vision vs the SigLIP-so400m release — **assumption-gated exploratory**
  (release == init is not byte-verifiable; labeled in every artifact).
- 2c: gemma→PG1 LM ΔW: stable rank / spectrum / depth×matrix-type profile; null = Frobenius-matched
  random ΔW (same shapes); confirmatory rule §6.2.
- 2d: text-geometry preservation P per layer: activation-Gram overlap(base, PG1-blank-image) on matched
  wikitext windows; CEILING = base split-half self-overlap; FLOOR = window-permuted;
  **P = (ov − FLOOR)/(CEILING − FLOOR)**; VOID if CEILING−FLOOR lacks range (§6.2). Instrument: the
  invcore `_InputCapture` stack (REUSED).
- 2e: raw-ΔW census for π0−PG1, π0.5−PG1, π0.5−π0 (srank, depth, raw out-of-span) — exploratory, labeled RAW.

### 2.3 Arm 3 — action-axis savings

- **Population:** LIBERO-Spatial, 10 tasks × 5 episodes per (unit, budget, seed), official `lerobot-eval`.
- **Treatment/contrast:** units U1 π0_base, U2 π0.5_base, U3 PG1-backbone + fresh action expert (π0-arch),
  U4 random-init VLM + fresh expert (floor); each fine-tuned on the LIBERO dataset
  (`HuggingFaceVLA/libero` via `ctrliface_lerobot.build_loader`) at budgets {B\*/4, B\*} (B\* per §6.3),
  2 seeds.
- **Variable:** `pc_success` per task.
- **Intercurrent:** env/EGL crash → re-run once (EGL-before-CUDA, banked lesson); unit-build failure → the
  pre-registered pivot (§9.3), never improvisation.
- **Summary:** savings(U) = mean pc_success(U) − mean pc_success(U3) at matched budget, bootstrap over
  tasks × episodes × seeds, 95% CI; reported at both budgets.
- **Instrument identity:** `ctrliface_lerobot.{load_policy, build_loader, loss_fn_factory}` (REUSED) +
  `lerobot-eval` (the N5a harness, REUSED); NEW: the U3/U4 constructors (state-dict surgery: π0-arch,
  backbone := PG1 / random, expert reinitialized).

## 3. Design — instruments, the MDE, what each piece adds

**The program MDE (one person, one GPU day): rows R3, R4, R6 of the ladder on VQAv2 {real, gray}.**
Three forwards decide among H_selective / H_uniform / H_shell for π0: PG1-in-shell (ceiling + shell
validity), π0 re-shell (the unknown), matched-random-ΔW (the achievable floor). Everything else in the
program is corroboration or coverage:

- R1/R2 (question-only + stitch) add the **pre-point** that turns PG1's VQA number into an install
  contrast (fills 5A). R5 adds the recipe contrast on the recipe's own training axis. The text battery on
  R3 fills 4A-cloze; on R4/R5 it replicates PCR/RFP inside the same shell (internal consistency check).
- Gray-image pairing adds the perception discriminator the text program never had: consumption can be
  **localized** (image information flows vs does not) rather than only totaled.
- Arm 2 is the cached-weights sweep any weight-side successor will cite; its byte-compare is the
  program's free curiosity shot (epistemics §4) and runs first.
- Arm 3 is the only training arm and the only way "installed" is measurable on the action axis; it is
  gated (F0) and budget-capped because it is the expensive tail, not the decisive head.

## 4. Data & checkpoints

### 4.1 Manifests (content-hashed at freeze; sizes + sha256 in `data_manifest.json`)

- VQAv2 val — **streamed** (never full-load); items sampled by seed=1337 from the streaming order,
  n=4,000; manifest stores question_id list + hash. COCO Karpathy val n=2,000 (ids + hash). TextVQA val
  n=2,000 and RefCOCO val n=2,000 (ids + hash; loaders per `battery_tasks` TaskSpec). MMLU house
  bank (existing hashed artifact, REUSED). RFP bank (existing, REUSED). Wikitext windows (house).
  LIBERO via `DATASET_REPO=HuggingFaceVLA/libero` (episode manifest hashed at freeze).
- Checkpoints: `gemma-2b`; `paligemma-3b-pt-224`; the π0/π0.5 policy checkpoints (**the exact repo ids
  and key manifests are bound at freeze from the OWN-EMBED/PCR job configs** — same artifacts, key-count
  gate: vision tower + projector + 18L LM + tied lm_head all present, else the row is VOID);
  SigLIP-so400m release (config/shape gate vs PG1 vision tower); `lerobot/pi05_libero_finetuned`
  (Arm-3 positive control only — off-chain, never a unit).
- Env: `HF_HUB_DISABLE_XET=1` in every downloading job; `hf_online_setup()` before any
  transformers/datasets import.

### 4.2 Discovery/confirmation split

Per-item parity of sha256(full normalized question ⊕ image_id) — **full-question hash** (the truncated
`q[:64]` key collides; W11 lesson). Even = discovery, odd = confirmation. All tuning (prompts, parsing,
thresholds) happens on discovery + control rows only; the confirmation half is scored once, at §9 step 7.
Arm 3 has no item split (episodes are the unit); its blind is the frozen-rule + registered-prediction kind.

### 4.3 Forward parity

One shell (PG1 VLM arch), eager attention, one processor (PG1, 224px), one prompt per task (the July
battery's, REUSED verbatim), greedy decode, fixed max_new_tokens per task; per-item pairing key = the
§4.2 hash. Policies contribute **weights only** — no policy-side preprocessing enters the shell.

## 5. Controls (each gates a named claim)

| control | gates | FAILURE looks like |
|---|---|---|
| P1 positive: R3 VQA reproduces the July-collateral PG1 VQA (both recomputed, same items) | the harness | mismatch beyond paired-bootstrap CI → halt-fix before freeze completes |
| P2 positive: base `gemma-2b` MMLU/ppl reproduce `compute_baselines.py` anchors | text battery wiring | drift beyond CI |
| P3 positive (Arm 3): `pi05_libero_finetuned` eval is decisively non-floor (recomputed) | the control harness | ≈ floor → harness VOID |
| N1 null: R6 matched-random-ΔW (Frobenius-matched) | "consumed" ≠ "generic damage" | R6 ≈ R3 (null too weak → no floor; verdicts VOID) |
| N2 null: R7 random decoder | scale zero | R7 > R6 (ordering violation → instrument bug) |
| N3 null: R2 random-projector stitch ×2 draws | the install pre-point | stitch ≫ question-only → leak; stitch=null interpretation VOID, pre-point falls back to R1 |
| N4 null (Arm 3): U4 random-VLM + fresh expert | "backbone matters" | U4 ≈ U3 kills H_generic-VLM's contrast |
| S1 shuffle: label/answer shuffle → chance, every scored task | scoring code | shuffle ≠ chance |
| S2 shuffle: caption-target permutation → CIDEr collapse | CIDEr pipeline | no collapse |
| G gray-128 paired forward, every mm row | perception vs prior | Δ_perception(R3) ≈ 0 → shell never used the image → mm verdicts VOID |
| seeds: stitch ×2, Arm-3 FT ×2, bootstrap everywhere | seed-stability | sign flips across seeds → report as unstable, no verdict |

Ceilings exist for every floor (R3 for S; question-only for stitch; U3-vs-U4 sanity for Arm 3), the VOID
branches are named, and the saturation guard is §6.1-G5 — per the one-sided-thresholds rule.

## 6. Metrics + frozen decision rules

### 6.1 Arm 1 gates and labels (order fixed; flags computed last, mechanically)

- **G0 (offline, pre-freeze):** weight-free dry-run of S/CI/label logic on synthetic scores including a
  replayed known event: a synthetic "policy ≈ null" row must emit `consumed`, and a synthetic
  "Δ_perception > 0, S ≈ null" row must emit `perception-alive + consumed` (the two-axis case).
- **G1 shell-identity:** control P1 passes. Else instrument VOID.
- **G2 ppl anchor:** every LM load reproduces the base-ppl artifact digit-exact (recomputed). Else VOID.
- **G3 power (per task):** CEILING − FLOOR ≥ 15pp on VQAv2 (pre-set convention, disclosed as such —
  chosen so the S CI half-width at n=2,000 resolves the label bands); the same gate applies independently
  to TextVQA, RefCOCO-loc, and CIDEr (score-scale equivalent). A task failing its power gate carries no
  confirmatory weight (raw numbers still reported); mm verdicts VOID only if **all** mm tasks fail.
- **G4 shell-perception:** Δ_perception(R3) lower-CI > 0. Else the shell never reads images → VOID.
- **G5 scope cap (saturation guard):** if R4 AND R5 sit inside the null band on **every** task AND both
  Δ_perception lower-CIs ≤ 0, the frozen verdict language is capped at: *"no vision-language function is
  readable through the PG1 shell for either policy"* — the H_uniform vs H_shell residual is disclosed,
  not adjudicated. (Inherited RFP limit; the cap is pre-committed here so it cannot be negotiated
  post-unblind.)
- **Labels (per policy row, per task), computed only if G1–G4 pass:**
  - `consumed`: S ≤ θ_null **and** upper95(S) < 0.5 (AMENDMENT-A5), where θ_null = upper95 of the
    null-band S (R6 split-half against itself — calibrated on control data only). The split-half
    construction makes θ_null *wider* than a same-n band would be, i.e. conservative against
    claiming a row is above the band.
  - `retained`: lower95(S) ≥ 0.5 (pre-set convention: majority of ceiling).
  - `partial`: otherwise — reported **with magnitude** (S + CI), never as a bare flag; carries
    `underpowered=True` when the row is inside the band but its CI cannot exclude retention.
  - `perception-alive`: lower95(Δ_perception) > 0 — orthogonal label, reported alongside.
  - **θ_null saturation guard:** θ_null ≥ 0.5 means the null band has swallowed the `retained`
    band, so `consumed` could not fail → labels VOID for that task (`theta_null.saturated`).

### 6.2 Arm 2 rules

- 2a byte test: max|Δ| = 0 in stored dtype → **H_vision-frozen** for that policy (terminal for that
  sub-arm). Else: preserved iff median top-k subspace overlap > the analytic matched-rotation null band
  upper (k fixed at freeze after the dry-run, before any real Δ is computed); rewritten iff ≤ null band.
- 2c: full-rank-like iff median stable-rank inside the Frobenius-matched random-ΔW null band; low-rank
  iff below. (Random full-rank ΔW is the calibrator — self-contained, no PG2 import.)
- 2d: VOID if CEILING − FLOOR (self-split-half minus permuted) lacks range (lower-CI of the gap ≤ 0);
  else bands preserved P ≥ 0.75 / partial / rewritten P < 0.25 (pre-set convention), per layer + pooled.

### 6.3 Arm 3 rules

- **F0 feasibility preflight (before freeze completes):** each unit builds, runs 1 train step + 1 eval
  episode (EGL smoke). U3 failure → pivot P-A3-1 (§9.3). Harness failure → arm VOID, cell stays open.
- **Budget calibration (frozen procedure, disclosed):** on U1 only, B\* = smallest 2^k steps reaching
  pc_success ≥ 0.5 on a 3-task probe, capped at 16k steps. Cap hit → VOID-budget: learning curves
  reported exploratory, no confirmatory verdict.
- **Range guard:** if all units ≥ 0.8 pc_success at B\*/4 (saturated) → use B\*/8 once; still saturated →
  VOID-range. If U3 ≈ U4 (N4) the H_generic-VLM contrast is dead — disclosed.
- **Verdict:** H_control-installed iff savings(π0) or savings(π0.5) BH-significant positive at either
  budget AND U3 > U4 holds. H_generic-VLM iff savings CIs straddle 0 AND U3 ≫ U4. Magnitudes always
  reported with CIs.

## 7. Statistical analysis plan

- Bootstrap 95% CIs on every reported number (items for accs; items for CIDEr; tasks×episodes×seeds for
  Arm 3); `bootstrap_S_ci` n_boot = 10,000, seed logged.
- **Confirmatory family (BH, q = 0.05, m counted from the tests actually run — AMENDMENT-A7; the
  enumeration below is 19 tests because T9 is two, and any test whose gate VOIDs is excluded by id
  rather than silently dropped):** T1 S_vqa(π0) vs θ_null · T2 S_vqa(π0.5) · T3 paired
  π0.5−π0 VQA (registered direction: positive) · T4/T5 S_cider(π0/π0.5) · T6 Δ_install =
  acc(R3) − max(acc(R2), acc(R1)) > 0 · T7/T8 Δ_perception(π0/π0.5) · T9 vision-overlap vs null (per
  policy, 2 tests) · T10 srank-A vs random band · T11 P(2d) vs floor · T12/T13 savings(π0/π0.5) · T14
  paired savings π0.5−π0 · T15/T16 S_textvqa(π0/π0.5) · T17/T18 S_refcoco(π0/π0.5). Added-task tests
  enter the family only if their G3 per-task power gate passes (a gate-failed test is VOID, not counted). Everything else (censuses 2b/2e, per-layer profiles, per-subject breakdowns) is
  exploratory and labeled so.
- Headline numbers are confirmation-half estimates (Arm 1) / full frozen-family estimates (Arms 2–3).
- Stability: sign consistency across seeds required for any "installed/retained" claim; instability is
  reported as the finding.

## 8. Threats-to-validity budget

| threat | effect | mitigation / disclosure |
|---|---|---|
| re-shell OOD for policy weights (the RFP limit) | consumption over-read | Δ_perception discriminator; G5 pre-committed scope cap |
| π0.5's 27%-moved embedding distorts text IO | policy text rows biased | own-embed extraction (OWN-EMBED, REUSED) — the readout that resolved this before |
| VQA prompt/format sensitivity | level shifts across rows | one frozen prompt (July battery verbatim); paired per-item contrasts |
| gray-128 not a true "no-image" (prior leaks through projector) | Δ_perception under-read | R1 question-only bounds the pure prior; both reported |
| stitch leak (random projector passes signal) | pre-point inflated | N3 two draws + fallback to R1; anomaly branch reported |
| SigLIP release ≠ PG1 vision init | 2b mis-scoped | 2b labeled assumption-gated exploratory, every artifact |
| processor/resolution mismatch for policy vision towers | R4/R5 perception under-read | key/config gate at load; PG1 processor is the fixed instrument — disclosed as shell scope |
| LIBERO env fragility (EGL, versions) | Arm-3 crashes | EGL-before-CUDA; lerobot's own harness (N5a lesson); re-run-once rule |
| U3 surgery subtly wrong (norms/expert wiring) | H_generic-VLM artifact | F0 smoke + U4 sanity ordering + state-dict key-count gate |
| budget calibration on U1 favors π0 | savings over-read | disclosed frozen procedure; both budget points reported; U2/U3 measured at identical budgets |
| VQAv2 answer-space contamination in gemma-2b pretraining | R1 prior inflated | direction is conservative for T6 (raises the pre-point, shrinks Δ_install); disclosed |
| disk/log bloat | dead workers | stream VQA; poll `out/metrics.json` only, never `job.log`; incremental save — bind partial results to the report dict **before** loops (fleet lesson) |

Report `value ± stat` everywhere; systematic bounds (shell scope, calibration choice) disclosed per row above.

## 9. Blind protocol + execution runbook (autonomous; strict order)

1. **Offline gate (local, weight-free):** G0 dry-runs — S/label logic, hash-parity splitter, state-dict
   surgery logic on tiny tensors, `py_compile` everything. No GPU before this passes.
2. **Freeze:** re-verify the reuse ledger (§13) against the `science/lacuna` tree; hash data manifests;
   tag. (Compute: CPU only.)
3. **Curiosity-first free shot:** Arm 2a byte-compare (CPU, r-family). Result logged to the journal
   immediately (it is a verdict either way).
4. **Preflights (P1–P3) + controls (N1–N3, S1–S2, G) on discovery half.** Any FAILURE → the named VOID
   branch, not improvisation.
5. **Arm 2 census jobs** (CPU r-family + one g6e activation job for 2d).
6. **Arm 1 discovery half**, all rows; journal entry with **registered predictions** (per §1.3, written
   before step 7).
7. **Unblind once:** confirmation half scored; grid (§11) filled whatever lands.
8. **Arm 3:** F0 → calibration → the 2×2×4-unit grid → evals; predictions journaled before eval
   aggregation; verdicts mechanical.
9. **Critic pass before belief** (different model), then post-critic regeneration of every downstream
   figure/table if any verdict moves. No post-unblind rule swap: if a frozen rule proves wrong, both
   readings are reported, labeled.

### 9.3 Pre-registered pivots (the executor never stops to ask)

- **P-A3-1:** U3 unbuildable → drop U3; contrast becomes U1/U2 vs U4; H_generic-VLM reported UNTESTABLE.
- **P-A3-2:** lerobot FT harness fails F0 entirely → Arm 3 VOID; matrix cell stays open, disclosed.
- **P-A1-1:** a policy checkpoint lacks vision/projector keys → that row VOID; the other policy proceeds.
- **P-A1-2:** G3 power fails on VQAv2 → primary demotes to CIDEr if its power gate passes; else mm
  verdicts VOID (raw report only).
- Blocked GPU pool → fallback per house preference (p5.4xlarge H100 → g6e L40S); never wait idle.

## 10. Artifacts + figures

- `results/lacuna/{data_manifest,controls,metrics}.json` (+ per-item parquet); every number the writeup
  cites lives in `metrics.json` with run id + SHA; **status flags last** in the dict; artifact registry
  maps every figure/number → script + input hashes + DISCOVERY/CONFIRMATORY tag.
- Figures (each backed by number + CI + null; regenerated post-critic):
  - **F1 THE LADDER** — the program's answer figure: all rows × all tasks, raw + S, null band + ceiling
    shaded, CIs, {real, gray} paired; complete-sweep rule — every measured point appears.
  - F2 Δ_perception per row (paired CIs).
  - F3 vision-tower depth profile (‖Δ‖/‖W‖, overlap vs null band) + byte-verdict banner.
  - F4 A-hop srank/depth profile vs random band; P(2d) per layer with floor/ceiling.
  - F5 Arm-3 curves: pc_success vs budget, all units × seeds, U4 floor + U3 reference shaded.
- Result doc fills this spec's §11 grid 1:1; journal (live from step 3) holds the pre-unblind predictions.

## 11. Pre-registered prediction grid (filled at unblind, whatever lands)

| # | quantity | H_selective | H_uniform | H_shell | observed | verdict |
|---|---|---|---|---|---|---|
| 1 | S_vqa(π0) + CI | above null band | in null band | in null band | | |
| 2 | S_vqa(π0.5) + CI | above | in band | in band | | |
| 2b | S_textvqa, S_refcoco (π0, π0.5) + CIs | above null band (possibly graded by faculty) | in band | in band | | |
| 3 | Δ_perception(π0/π0.5) | > 0 | ≈ 0 or > 0 | ≈ 0 | | |
| 4 | π0.5 − π0 (mm, paired) | (H_recipe-mm: > 0) | ≈ 0 | ≈ 0 | | |
| 5 | Δ_install (T6) | — H_install-binding: > 0 — | | | | |
| 6 | vision byte-compare π0 vs PG1 | — any of frozen / preserved / rewritten — | | | | |
| 7 | srank-A vs random band (T10) | — full-rank-like vs low-rank — | | | | |
| 8 | P(2d) pooled | — preserved / partial / rewritten — | | | | |
| 9 | savings(π0), savings(π0.5) | — installed / generic-VLM / no-transfer / VOID-range — | | | | |
| 10 | gates fired (G1–G5, F0, VOIDs) | — enumerated — | | | | |

## 12. Compute budget + references

- **Budget (GPU-h + run counts only):** Arm 1 ≈ 26 GPU-h (≤ 14 forward-eval runs; L40S g6e.2xlarge
  default, H100 if pool allows). Arm 2 ≈ 6 GPU-h + CPU r-family runs (byte/spectral jobs). Arm 3 ≤ 180
  GPU-h (F0 smokes + 1 calibration + ≤ 16 FT runs + ≤ 20 eval runs; p5.4xlarge preferred). **Program cap
  240 GPU-h**; Arm 3 is the first thing cut if the cap binds (Arms 1–2 decide the map; Arm 3 extends it).
  Curiosity reserve: the byte-compare + the 2e census (≈ free, cached weights) run regardless.
- **References — claim-level cite-verify at freeze; none load-bearing before it:** π0.5 recipe
  (co-train + stop-gradient, NOT frozen) — already claim-verified in the VLAT prereg §recipe table
  (arXiv:2504.16054 + the KI paper 2505.23705); PaliGemma vision init = SigLIP-so400m (the PaliGemma
  report — verify the exact checkpoint claim before 2b runs); VQAv2 soft-accuracy convention (Antol et
  al. — verify against the official eval code the battery vendored); CIDEr-D (already cited in
  `battery_tasks.py:150`). House parents are listed in §0 and were read directly during the audit.

## 13. Reuse ledger (verified against `main` @ `dd787e1` on 2026-07-27; re-verify at freeze)

| surface | status | evidence |
|---|---|---|
| `inherit_pg1.eval_pg1(model, proc, task, rows, device, ...)` | REUSED | `infra/pg/inherit_pg1.py:177` |
| `battery_tasks.bootstrap_S_ci(config_scores, floor_scores, ceiling_scores, n_boot=10000, seed=0)` | REUSED | `infra/pg/battery_tasks.py:61` |
| mm battery `("vqav2","coco_cider")` + `make_battery_ctx` | REUSED | `infra/aws_pg/jobs/_cleave_shared.py:44,142,155` |
| CIDEr-D via pycocoevalcap | REUSED | `battery_tasks.py:150` |
| TextVQA scorer (`_textvqa_{answers,majority,prompt,score}`) | REUSED | `battery_tasks.py:327–349` |
| RefCOCO-loc scorer (`_refcoco_{gt_box,loc_str,expr,target,prompt,score}`, `_decode_loc_box`, `_iou`) | REUSED | `battery_tasks.py:209–271` |
| own-embed extraction + retention | REUSED | `infra/aws_pg/jobs/ownembed_{extract_gate,retention}.py` |
| cloze/MCQ policy shell | REUSED | `infra/aws_pg/jobs/policy_content_readout.py` |
| RFP reading task | REUSED | `infra/aws_pg/jobs/read_from_passage_control.py` |
| matched-random-ΔW null | REUSED | PCR job (same file) — verify the exact helper name at freeze |
| w12 analytic matched-rotation null | REUSED | verify module path at freeze (`memory/reference_w12_weightspace_infra`) |
| invcore activation capture | REUSED | `_InputCapture` (invcore-FUNC prereg §code) — verify path at freeze |
| `ctrliface_lerobot.{load_policy,get_backbone,build_loader,loss_fn_factory,action_fn_factory}` | REUSED | `infra/pg/ctrliface_lerobot.py:21–156` |
| `lerobot-eval` harness + LIBERO env | REUSED | `infra/aws_pg/jobs/n5a_pi0_libero_eval.py` (N5a) |
| `scripts/compute_baselines.py` | REUSED | present at repo root |
| STITCH-0 builder (SigLIP release + random projector + gemma-2b in PG1 arch) | **NEW** | verified absent (no stitch builder in `infra/`) |
| π0/π0.5 re-shell loader (policy weights → PG1 VLM arch, own-embed) | **NEW** (thin: composes ownembed + key surgery) | verified absent as a single entry point |
| U3/U4 constructors (π0-arch state-dict surgery) | **NEW** | verified absent |
| gray-128 paired mm forward wrapper | **NEW** (the text battery has `gray=128` precedent: `mmlu_blankimg`) | `text_eval` precedent verified in VLAT prereg §instruments |
| question-only VQA scorer for `gemma-2b` | **NEW** (thin text-forward wrapper) | verified absent |

## 14. Self-audit vs the 13 principles

1 strong inference — §1.3 opposite-prediction tables per arm · 2 blind analysis — §4.2 split, §6 rules
control-calibrated or pre-set-and-labeled, §11 grid · 3 controls beat the null — R6 achievable-damage
floor, ceilings + VOID branches for every floor · 4 estimand — §2, five attributes + instrument identity
per arm · 5 discovery/confirmation — §4.2, headline = confirmation half · 6 provenance — §0 discipline
block, registry §10 · 7 causal vs descriptive — censuses labeled exploratory; consumption/install claims
ride interventions (re-shell, stitch, FT) against matched nulls · 8 threats — §8 with disclosures · 9
critic-before-belief — §9.9; fail-loud (VOID branches, no fallback data) · 10 honest scope — G5 cap,
firewall, RFP limit inherited explicitly · 11 simplicity — the MDE is 3 forward evals; Arm 3 gated and
first-cut · 12 preflight — P1–P3 reproduce known numbers before any contrast · 13 code provenance —
§13 ledger with line-level evidence + at-freeze re-verification + G0 weight-free dry-run.
