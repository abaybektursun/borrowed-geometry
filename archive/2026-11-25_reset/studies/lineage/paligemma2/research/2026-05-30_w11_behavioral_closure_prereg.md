# PRE-REGISTRATION — W11 / Behavioral closure of two open corners

**Two questions the mission left open are *behavioral*, and the program's geometry instruments
failed on both (W3 projector-artifact, W10-Λ underpowered). Close them with the instrument class
that has worked here — behavioral ablation/competence — not more alignment geometry.**

- **Leg A — LM functional preservation (the forgetting axis):** did the full-rank LM rewrite
  *keep* Gemma 2's native language competence, or degrade it? Closes the third corner of the LM
  triangulation (necessity ✓ A1 · featural ✓ W4/W9 · **functional — empty**).
- **Leg B — Projector information content (SVD-ablation):** what does the learned connector
  carry, and does it *install* the vision→language readability (H_bridge-installs) or merely
  re-address pre-existing SigLIP structure (H_already-readable)? This is the **open vision
  finer-locus W10's Λ could not resolve**, attacked behaviorally.

- **Status:** PRE-REGISTRATION, frozen before the real before→after contrasts are computed (§9).
  Post-freeze **exploratory extension** (workstream W11; executes the deferred §7 W2 LM-side +
  the §7 W5 projector-ablation leg). Carries **NO confirmatory weight** (parent §2.5 hierarchy):
  enriches/qualifies the W7 synthesis only — cannot overturn anchors A1/A2.
- **Parent spec (frozen):** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`
  (`80b1167`). Inherits §2.0 discovery/confirmation split, §4 control trinity, §5 SAP, §6 blind
  protocol, §7.0 lineage-map schema.
- **Sibling pre-regs (discipline reused):** W9 (`3d682da`) — sealed-half + `enforce_split` +
  R_KL; W10 (`e57447d`) — the SigLIP-init gate; GraftLM capability readout — the **KL ≠
  capability** lesson (measure *task capability*, not just distribution).
- **Freeze of record:** tag `w11-behavioral-prereg` at the §9-step-3 commit, UTC-stamped, before
  any real contrast is observed.
- **Compute:** AWS `pg` launcher. ~6–10 GPU-h total (A ~2–4 inference-only; B ~4–6, SVD + ablate +
  eval, no training). Fail-fast preflight (§9 step 1).
- **Design doctrine (inherited):** Platt strong inference · blind analysis · controls-beat-null
  (never zero) · ICH E9 estimand discipline · provenance-first · causal/quantitative claims
  backed by number + CI + null before any figure.

> **Provenance discipline (parent CLAUDE.md).** No baseline number is baked into prose. The base
> gemma-2-2b text metrics (Leg A) and the A1 per-task CEILING/FLOOR (Leg B) are **recomputed from
> their artifacts** at analysis time (`a1_battery/aggregate.json`, the published Gemma-2-2b card
> for the positive control) and cited with the read-time SHA — never transcribed.

> **Split-enforcement.** Both legs route the discovery↔confirmation split through the tested
> `enforce_split()` utility (the "held captured-but-unused" bug hit W9 v1 AND GraftLM E4). The §9
> preflight asserts a non-empty, disjoint held set before any unblind.

> **KL ≠ capability (GraftLM lesson, load-bearing for Leg B).** A distributional/KL metric can be
> largely recovered while task *capability* is ~0 (GraftLM: rank-8 = 58% KL / ~0% RefCOCO). Both
> legs therefore score **task capability** (accuracy / CIDEr / acc@0.5 / ANLS), not divergence, as
> the primary variable. KL/perplexity enters Leg A only as a *secondary* fluency read, never the
> capability claim.

---

## AMENDMENT — pre-freeze refinements (2026-05-30, before tag `w11-behavioral-prereg`)

Recorded transparently before the freeze (W6/W10 discipline). None change the MDE or the competing
hypotheses; they pin construction choices the prose left open and fold the preflight's control-data
calibration. Harness frozen at `w11/behavioral-closure` @ `3374082`.

1. **§9-1b port-check = inference-only AI2D.** A *trained* A1-CEILING reproduce needs the LoRA
   pipeline Leg B never uses (Leg B is no-training). The port check is the inference-only AI2D
   reproduce on PG2-mix (published 74.7±0.5, `eval_p1`) — same PG2-forward + battery-scoring path.
   **PASSED at preflight: 76.20 (|Δ|1.50).**

2. **Perplexity = secondary, finite-only at the harness gate.** No published 2B-base wikitext ppl
   exists; the absolute is uninterpretable for a 256k-vocab SentencePiece model (gemma-2-2b ≈ 64
   per-token). The capability metric (MMLU) is the harness-validity gate (**PASSED 52.98 ≈ 51.3**);
   ppl enters Leg A only as the base-vs-PG2 **ratio** (windowing cancels).

3. **Leg A construction.** L₀-anchor = **BEFORE** = decoder-reset PG2 (decoder+norm = base
   gemma-2-2b, embed/head/forward held identical to AFTER — the A1 PRIMARY-B mechanism); AFTER =
   the real PG2-LM; FLOOR = random-decoder PG2. All run **text-only** (image tokens absent = §4 C2
   "blanked") and all **sdpa** (kernel parity). Extra validity control: BEFORE MMLU must ≈
   standalone base (no embed/head confound). SESOI 0.10 grounded against the deterministic-MMLU
   sampling CI (N1 base-vs-base gap = 0 by argmax determinism). Verdict on the point estimate;
   a CI that straddles `1−SESOI` is flagged "marginal".

4. **Leg B subject = PG2-mix-224** (the only task-ready checkpoint — required for ablation
   *breakage* to be measurable without training). The connector architecture is shared with pt;
   the **pt→mix projector Frobenius drift** is reported as a scoping-disclosure metric. Claims are
   scoped to the mix connector, not transferred to pt without that caveat.

5. **Leg B specifics (frozen):** n_total=640/task (~320 disc / ~320 conf, content-hash dedup,
   `enforce_split`); K_GRID=(1,2,4,8,16,32,64,128,512,1152=all-ablate); 3 random-direction seeds;
   mean-ablation toward h̄ (global mean projector output); N4 = batch-roll of the projector output;
   BH-FDR q=0.05 over the per-item (task×k) family; knee = smallest k reaching 50% of the
   all-ablate structured drop. **COCO-Cap is corpus CIDEr (no per-item bootstrap) → EXCLUDED from
   the concentration vote** (RefCOCO/TextVQA/VQAv2 carry it); its CIDEr CI is resampled-IDF
   descriptive only; CIDEr uses whitespace tokenization (a relative-drop metric, not the published
   PTB absolute).

6. **Gate-bypass closed:** both unblind jobs assert the frozen `CONTROLS_OK` before evaluating the
   treatment (Leg A reads `legA_controls.json`; Leg B reads `controls_ok` from `projector_svd.pt`).

---

## 1. Mission tie-in, questions, competing hypotheses

### Leg A — does the rewritten LM still do language?
The LM rewrite is full-rank (W1) yet pure re-weighting (W4/W9), and W8 shows text-token geometry
is *preserved* (subspace overlap 0.28–0.49). **Prediction from that mechanism:** the LM should
**retain** native language competence. But it is genuinely uncertain — GraftLM shows the install is
a **3× larger behavioral shift** (KL 11.09) than task-tuning, and the W4/W5 mechanism is
*suppress-on-text gain control*, which could itself damage text processing. So this is a real test,
not a foregone conclusion.

| Hypothesis | Meaning | Killed by |
|---|---|---|
| **H_preserve** | the rewrite reuses existing language features → native text competence retained | PG2-LM text capability worse than base gemma-2-2b beyond the pre-set SESOI (§6A) |
| **H_forget** | the full-rank shift / suppress-on-text gating degrades language | PG2-LM text capability ≈ base (within SESOI) |
| **H_null** | any difference is within eval/method noise | the gap exceeds the base-vs-base + eval-noise floor at pre-set FDR |

*Either landing is a mission result:* H_preserve + F3 = a coherent "conservative adaptation"
verdict (re-weighted, no new features, **and** didn't forget); H_forget = a productive tension
with F3 to explain (the suppress-on-text mechanism as the likely culprit).

### Leg B — does the bridge install readability, or pass it through?
W10's Λ locus (geometry) was underpowered. Behaviorally: SVD the connector, ablate its directions,
measure per-task breakage. Concentration of load-bearing information localises the "translation."

| Hypothesis | Meaning | Killed by |
|---|---|---|
| **H_bridge-installs** | the connector does substantial transformation; readability is concentrated in a few bridge directions | top-k structured ablation degrades tasks no more than rank-matched random ablation |
| **H_already-readable** | the bridge is a near-trivial / diffuse re-basis of already-readable SigLIP structure | small-k structured ablation ≫ random-ablation floor (info concentrated in the bridge) |
| **H_null** | ablation effects within noise | structured-ablation drop ≤ random-ablation floor at pre-set FDR |

H_bridge-installs and H_already-readable make **opposite** predictions on the
structured-vs-random ablation concentration curve (§6B) — the crucial cut.

---

## 2. Estimand (ICH E9 attributes, per leg)

### Leg A
- **Population:** held-out **clean text** (post-PG-training-cutoff where possible, content-hashed,
  contamination-disclosed) for fluency; a **knowledge/reasoning probe** (MMLU-style, ≥ the parent
  §5 size) for capability. Image tokens blanked (C2 parity).
- **Treatment:** which LM — **base gemma-2-2b (L₀)** vs **PG2-LM (L₁** = the extracted PG2
  decoder + final norm, reusing the A1 PRIMARY-B validated extraction).
- **Variable (primary):** task **capability** — knowledge-probe accuracy. **Secondary (fluency):**
  per-token cross-entropy / perplexity on clean text. Both reported; the *capability* metric is the
  decision variable (KL ≠ capability lesson).
- **Intercurrent events:** degenerate generation / non-finite loss → scored worst-case for that
  item, never dropped.
- **Summary:** **retained-competence** `S_text = (PG2-LM − FLOOR)/(base − FLOOR)` per metric (FLOOR
  = a random-decoder LM, §5A), bootstrap 95% CI, **and** the worst metric (S_min).

### Leg B
- **Population:** battery-B subset spanning the bridge's plausible content — **RefCOCO** (grounding),
  **TextVQA** (OCR), **VQAv2** (general), **COCO-Cap** (captioning) — discovery/confirmation split.
- **Treatment:** which projector directions are ablated — **structured** (top-k by singular value;
  and, exploratory, task-attributed OCR-/object-/spatial-heavy via CaFE-style attribution) vs
  **rank-matched random** directions — under **mean/resample-ablation** (never zero; W5 lesson).
- **Variable:** per-task **capability drop** under ablation (acc / acc@0.5 / ANLS / CIDEr), vs the
  random-ablation floor; and the **concentration curve** (drop vs #directions ablated).
- **Intercurrent events:** degenerate output → worst-case.
- **Summary:** per-task drop + bootstrap CI vs random-ablation null; the concentration curve's
  knee (how few directions carry the load).

---

## 3. Design and what each leg adds

**Leg A** is the behavioral confirmation of W8's geometric hint (text subspace preserved) and the
direct test of the F3-derived prediction. Pure inference; no instrument to train.

**Leg B** is the behavioral instrument for the question W10's geometry left open. SVD the single
PG2 connector `W_proj`; zero (mean-ablate) singular components and measure task capability. Three
reads: (i) **concentration** — does a few-direction ablation break tasks (bridge-installs) or only
near-full ablation (diffuse re-basis)? (ii) **content** — do OCR-/object-/spatial-attributed
directions break the *matching* tasks selectively (a finer map of what the bridge routes)? (iii)
the **GraftLM parallel** — does the bridge's task-relevant information concentrate in top
directions or spread to the tail (the bridge analog of E4's heavy-tail)?

**MDE (parent §2.4 analog):** Leg A's `S_text` capability readout **and** Leg B's
structured-vs-random concentration curve. Those two close the two open corners; the OCR/object/
spatial content map and the perplexity fluency read are corroboration.

---

## 4. Data

- **Leg A:** clean held-out text manifest (post-cutoff where available; overlap disclosed per
  parent §3 contamination control); the knowledge-probe split, content-hashed, **disjoint from
  battery B**. Tokenizer parity verified: PG2-LM uses Gemma's tokenizer + extended vocab; on clean
  text the shared-vocab tokenization must be identical to base gemma-2-2b (assert at preflight).
- **Leg B:** the battery-B subset (RefCOCO/TextVQA/VQAv2/COCO-Cap), discovery/confirmation split via
  `enforce_split()`; the structured/random ablation sets fit on the **discovery half**, the decision
  curve read on the **confirmation half**.
- **Forward-condition parity (C2):** identical preprocessing, prompt format, prefix-LM mask, and —
  Leg A — image tokens blanked, both models, so the contrast isolates init.

---

## 5. Controls (trinity — per leg)

### 5A (Leg A)
- **Positive control:** base gemma-2-2b reproduces its **published** MMLU / perplexity within
  tolerance (recompute, cite the card SHA) → the text harness is valid. Fail → HALT.
- **N1 identity:** base vs base → S_text = 1.0, zero gap. Sanity floor.
- **FLOOR (N3):** a **random-decoder LM** scores at chance / high perplexity → anchors S_text's 0.
- **Eval-noise floor:** the base-vs-base re-run variance sets the SESOI margin (§6A), on control
  data, before the real contrast.

### 5B (Leg B)
- **Random-direction ablation (N3):** ablate the same NUMBER of *random* projector directions →
  the floor every structured ablation must beat. The decision is structured-minus-random, not
  structured-vs-zero.
- **Mean/resample-ablation (never zero):** off-distribution zero-ablation inflates effects (parent
  §5.1) — ablate to the activation mean / a resampled value.
- **Positive control:** ablating **all** projector directions → projector dead → floor task
  performance (sanity that ablation bites).
- **N4 shuffle:** shuffle the image↔projector-output pairing → structured-ablation signal collapses
  to the random floor.
- Seeds ≥ 3 for the random-direction sets; report across-seed variance.

---

## 6. Metrics and frozen decision rules

Thresholds calibrated on **control data only** before unblinding (§9).

### 6A (Leg A)
- `S_text` (capability) and the perplexity ratio, each with bootstrap CI.
- **SESOI:** a retained-competence drop of **0.10** (pre-set; the margin below which "forgot" is
  declared), calibrated against the base-vs-base eval-noise floor.
- **Rule:** `S_text ≥ 1 − SESOI` (capability within margin of base) → **H_preserve**. `S_text` worse
  beyond SESOI → **H_forget** (report magnitude + which capability + whether fluency or knowledge).
  Report both metrics; if they disagree (fluent but lost knowledge, or vice-versa) that *is* the
  finding.

### 6B (Leg B)
- Per-task capability drop under structured ablation **minus** the random-ablation floor, at each k,
  with bootstrap CI; the concentration curve (drop vs k) and its knee.
- **Rule:** small-k structured drop **≫** random floor (CI-separated, BH-FDR q=0.05) → information
  is **concentrated in the bridge** → leans **H_bridge-installs**. Structured ≈ random until
  near-full k → bridge is a **diffuse re-basis** → leans **H_already-readable**. The selective
  OCR/object/spatial map is exploratory (auto-attribution unreliable — parent §5.1; reported
  descriptively, causal-only via the ablation itself).
- **Honest scoping:** this is *necessity of the bridge directions*, not a clean already-readable
  proof — a diffuse bridge is *consistent with* already-readable but does not prove SigLIP is
  "born linguistic." State which is supported in one line.

---

## 7. Statistical analysis plan (frozen)

- Nonparametric bootstrap (≥ 1000 resamples) CIs on **every** number. No bare point estimates.
- BH-FDR q = 0.05 across the per-task / per-k families.
- Effect sizes vs the FLOOR / random-ablation null, never vs zero (parent §5).
- Seed × (Leg B) k-grid stability reported; a non-stable conclusion is labelled.
- Promotion (parent §2.0): Leg B's structured ablation fit on discovery, decision read **once** on
  the sealed confirmation half.

## 8. Threats to validity (budget; stat ± syst)

| Threat | Leg | Effect | Mitigation |
|---|---|---|---|
| Text contamination (PG2 saw the eval) | A | inflates retained competence | post-cutoff / held-out text; overlap disclosed |
| Tokenizer / extended-vocab mismatch | A | spurious perplexity gap | preflight tokenizer-parity assertion on shared vocab |
| KL/perplexity ≠ capability (GraftLM) | A,B | fluency masks knowledge loss / distributional metric overstates | capability metric is primary; perplexity secondary only |
| Zero-ablation off-distribution | B | inflates ablation effects | mean/resample-ablation only |
| Structured ablation = just removing energy | B | false "load-bearing" | rank-matched **random** ablation is the floor; structured must beat it |
| Auto-attribution unreliable (OCR/object/spatial) | B | false content map | descriptive only; the ablation (not the label) is the evidence |
| Bridge-necessity ≠ already-readable proof | B | over-read | one-line scope statement (§6B) |
| Feature discovery↔validation leakage | A,B | inflated effect | probe/text disjoint from B; `enforce_split` sealed half |

---

## 9. Blind protocol + execution runbook (strict order; fail-fast)

1. **Preflight gate (fail-fast, before any contrast).**
   (a) **Leg A positive control** — base gemma-2-2b reproduces published MMLU/perplexity within tol;
   **tokenizer-parity** assertion on clean text. (b) **Leg B** — reproduce one cached A1 per-task
   CEILING number on AWS (pipeline-port check). (c) **`enforce_split()`** returns a non-empty,
   disjoint held set. Any fail → **HALT** (fail-loud, no try/except swallowing).
2. **Develop on control data only.** Build the text-eval + projector-SVD-ablation harnesses on the
   positive controls, N1/N3 floors, N4 shuffle, and the base-vs-base eval-noise. Freeze the §6
   thresholds + the SESOI here. **No peek at the real PG2-LM / structured-ablation contrast.**
3. **Freeze.** Tag `w11-behavioral-prereg` + commit SHA + UTC + controls SHA.
4. **Controls live (gate).** Positive controls pass; floors measured; N4 collapses. Fail → fix
   harness before the real contrast.
5. **Unblind once.** Compute `S_text` (Leg A) and the structured-vs-random concentration curve
   (Leg B) a single time; apply the frozen §6 rules. Promote Leg B to the sealed half once.
6. **Figures + critic** (§10) on a different base model (parent §10).
7. **Fold into W7.** Update the synthesis: Leg A → the LM "preservation" corner; Leg B → the vision
   finer-locus, tagged DISCOVERY/NULL whichever way it lands.

A **critic subagent on a different base model** reviews steps 4 and 5 before any result is believed.

---

## 10. Artifacts, logs, and the figure suite (the visual editions)

Nothing reported without a script + input hash behind it (parent §9).

### 10.1 Artifacts (canonical, `w11_behavioral/` on the results volume)
- `manifest.json` — text/eval/probe + battery-subset splits: path, content-hash, size, provenance,
  contamination-disclosure flags; tokenizer-parity assertion result.
- Leg A: `text_competence.json` — per-metric base / PG2-LM / FLOOR, `S_text` + CI, perplexity ratio.
- Leg B: `projector_svd.pt` (the connector SVD), `ablation_curve.parquet` — per (task, k,
  structured|random, seed) capability + CI; the concentration-curve knees; the OCR/object/spatial
  selective map.
- `controls.json`, `run.log` (human) + `events.jsonl` (append-only) + realised GPU-h per leg;
  `artifact_registry.json` (figure/number → script + input-hash + DISCOVERY/NULL tag).

### 10.2 Figure suite — highly effective visual editions
Each figure **illustrates a claim independently backed by a number + CI + null** (parent §7.0/W8).
PNG (review) + PDF (paper), colourblind-safe, CI bands + **null/floor overlaid**, plain finding in
the title, "how to read" line, provenance footer, critic-reviewed before W7.

1. **`fig_w11a_retention`** — *the forgetting-axis headline.* `S_text` (capability) + perplexity
   ratio, PG2-LM vs base, with the FLOOR and the SESOI band. Title states "kept its language" or "lost X."
2. **`fig_w11b_concentration`** — *the bridge-locus headline.* per-task capability drop vs #directions
   ablated, **structured vs random** (the null), knee annotated. The "is the bridge load-bearing"
   answer at a glance — and the GraftLM-style heavy-tail parallel.
3. **`fig_w11b_content_map`** — *what the bridge routes.* selective OCR-/object-/spatial-direction
   ablation × task heatmap (exploratory; the ablation is the evidence, the label descriptive).
4. **`fig_w11_controls`** — the instrument-works panel (Leg A positive control + N1=1.0; Leg B
   all-ablation floor + N4 collapse + random-direction floor).

**Deferred-if-needed (logged, not silently dropped):** the Model-Diff-Amplification probe and the
reusable-computation (shared-mediator) test — separate W5 legs, out of scope for this behavioral
pair.

---

## 11. Pre-registered prediction grid (filled at unblinding)

| signal | leg | H_preserve / bridge-installs | H_forget / already-readable | H_null |
|---|---|---|---|---|
| `S_text` capability vs base | A | ≥ 1 − SESOI (preserve) | < 1 − SESOI (forget) | within eval noise |
| perplexity ratio | A | ≈ 1 | ≫ 1 | ≈ base-vs-base |
| small-k structured vs random drop | B | ≫ random (concentrated → installs) | ≈ random until near-full k (diffuse → already-readable) | ≤ random floor |
| OCR/object/spatial selectivity | B | task-specific concentration | diffuse | absent |

Pre-commit to reporting the full grid whichever way it lands (parent §6 step 5). The **MDE** is
`S_text` (A) + the structured-vs-random concentration curve (B).

---

## Appendix — method references
Activation-patching best practices (mean/resample-ablation), Zhang & Nanda ICLR 2024 · CaFE causal
attribution, arXiv:2509.00749 · Gemma-2-2b card (Leg A positive control) · GraftLM capability
readout (KL ≠ capability) · parent spec `prereg-v10` (`80b1167`); siblings W9 `3d682da`, W10
`e57447d`.
