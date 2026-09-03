# W11 — Behavioral closure of two open corners (RESULT, §9.6 deliverable)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Study.** PaliGemma 2 (SigLIP + Gemma 2) lineage. **Workstream.** W11 (exploratory extension;
**no confirmatory weight** — enriches the W7 synthesis only, cannot overturn anchors A1/A2).
**Date.** 2026-05-31. **Discipline.** Provenance-first; every claim carries its caveat; the
discovery↔confirmation firewall (`enforce_split`), controls-beat-null (never zero), and an
adversarial critic on a different base model gate the result (W6/W9/W10 protocol).

**Prereg.** `research/2026-05-30_w11_behavioral_closure_prereg.md` (vla-plan), pre-freeze amendment
`5838884`. **Freeze tag** `w11-behavioral-prereg` @ `3374082` (UTC 2026-05-31T03:14:11Z), before any
real contrast. Harness branch `w11/behavioral-closure`.

---

## 0. Headline

Two behavioral instruments closed the two corners the program's geometry instruments could not:

- **Leg A (LM forgetting axis) → H_forget, GENUINE.** The full-rank LM rewrite did **not** keep
  Gemma 2's free-standing text competence. PG2-pt's language model, run as a text model, scores at
  **MMLU 5-shot chance** (25.4% text-only; **23.9% in-distribution with a blank image** vs base
  gemma-2-2b **53%**), with **9× base perplexity**. A pre-registered-amendment-level adversarial
  critic flagged a text-only out-of-distribution (OOD) confound; the blank-image diagnostic
  **rejected it** (capability does not recover in PG2's native image-token forward). This is the
  sharpest instance in the program of *features/geometry preserved ≠ capability preserved*.

- **Leg B (bridge locus) → H_already-readable (diffuse re-basis).** Behaviorally ablating the
  PG2-mix connector's SVD directions shows task-relevant information is **distributed across the top
  ~200–300 of 1152 singular directions** (knee ~256), **not concentrated in a few "bridge install"
  directions** (top-8 ablation ≈ random floor). This is the behavioral read W10's underpowered Λ
  geometry could not deliver; it **leans the connector toward a diffuse re-addressing of
  pre-existing SigLIP structure**, not a few-direction installation of readability.

**One line.** *The LM rewrite is functionally costly (free-standing text capability is lost, not
just re-weighted), while the vision connector is a diffuse re-basis (no concentrated "install") —
both behavioral results sharpen, and one productively complicates, the W7 two-tower map.*

---

## 1. Leg A — does the rewritten LM still do language? (H_forget, genuine)

**Estimand.** `S_text = (AFTER − FLOOR)/(BEFORE − FLOOR)` on MMLU 5-shot (capability, primary) +
wikitext-2 perplexity ratio (fluency, secondary). AFTER = released PG2-pt LM; BEFORE = decoder-reset
PG2 (decoder+norm = base gemma-2-2b, embed/head/forward held identical — the A1 PRIMARY-B
extraction); FLOOR = random-decoder PG2. All PaliGemma arms sdpa; base eager→sdpa for kernel parity.

### Controls (§9-4, PASSED — `legA_controls.json`, full MMLU n=14042)
| arm | MMLU 5-shot | role |
|---|---|---|
| base gemma-2-2b | **52.89%** | published anchor (card 51.3; preflight 52.98) |
| BEFORE (decoder-reset) | **51.67%** | extraction valid: \|Δ\| 1.22 ≤ 2 → no embed/head confound |
| FLOOR (random-decoder) | **24.68%** | dead: ≈ 4-way chance |
denom = 0.27; SESOI 0.10 grounded (sampling CI half-width 0.008 ≪ 0.10; MMLU argmax deterministic ⇒
base-vs-base eval-noise = 0).

### Unblind (§9-5, registered text-only — `legA_unblind.json`)
- **AFTER MMLU = 25.42%**, `S_text = 0.028`, CI [−0.013, 0.067] (straddles 0; AFTER ≈ FLOOR).
- **perplexity ratio = 9.0×** (AFTER 575.9 / base 64.15), CI [7.9, 10.1].
- Frozen §6A rule `S_text ≥ 0.90 → preserve`: **0.028 ≪ 0.90 → H_forget.** Not marginal.

### Critic + diagnostic (the OOD adjudication)
The adversarial critic (different base model) raised a **fatal** caveat: "image tokens blanked
(C2 parity)" was operationalized as image tokens *absent* (text-only), which is OOD for PG2 (always
trained with 256 image tokens). It predicted — citing W8 (text subspace preserved) — that an
in-distribution forward would recover capability, reframing H_forget as "image-context-dependent,
not forgotten." **The blank-image diagnostic tested this and rejected it** (`legA_diagnostic.json`,
exploratory n=30/subject, gray 224 image present):

| arm (in-distribution: gray image present) | MMLU |
|---|---|
| base gemma-2-2b (text-only, replicate) | 53.39% |
| **AFTER = PG2-LM** | **23.86%** (≈ floor) |
| BEFORE = decoder-reset | **48.83%** (competent) |
| FLOOR = random-decoder | 27.08% |

`S_text_blankimg = −0.148` (AFTER *below* floor). PG2-LM stays at chance **even in its native
image-token forward**, while BEFORE (base-gemma decoder, same harness) recovers to 48.83% — the
in-distribution harness is valid and the differential is purely the PG decoder. **The OOD hypothesis
is rejected: the forgetting is genuine.**

### What this licenses (and the caveats)
- **Licensed:** PG2-pt's LM, evaluated as a standalone text model in *either* forward regime, is at
  MMLU-5-shot chance and 9× base perplexity → the multimodal pretraining **functionally overwrote
  free-standing text knowledge/reasoning + clean-text language modeling**. This is not an artifact
  of dropping image tokens (diagnostic), not a format/harness artifact (BEFORE passes the same
  harness at 48.8%), and not a capability the random floor reaches by construction.
- **Scope:** PG2-**pt** is the pre-instruction-tuned multimodal checkpoint, specialized for short
  image-grounded outputs ("caption en", "answer en {q}"). "Forgot language" is scoped to
  **free-standing text knowledge-probe + fluency**; PG2 plainly retains *grounded* language (it
  captions/VQAs — Leg B baselines: VQAv2 0.84, RefCOCO 0.59). The claim is functional loss of the
  *text-only knowledge/reasoning* mode, not of all language.
- **Reconciliation with the mission (the real contribution).** W8 (text-token subspace preserved
  0.28–0.49), W4/W9 (re-weighting of pre-existing features, no new features), and W5 (suppress-on-
  text gain control) are all **weight/feature-space** statements, measured *with* image context.
  W11 Leg A is a **functional** statement. They cohere: the text features still exist and occupy a
  preserved subspace (no new features), but the rewrite **re-weighted/gain-controlled** them so that
  the *free-standing text-QA function is gone*. Preserved features + preserved geometry **≠**
  preserved capability — the program's recurring lesson (GraftLM rank-8: 58% KL / ~0% RefCOCO; W9
  KL-faithful ≠ capability-faithful), now demonstrated on the forgetting axis.

---

## 2. Leg B — does the bridge install readability, or pass it through? (H_already-readable)

**Method.** SVD the PG2-mix connector `W_proj` (2304×1152, rank 1152); mean-ablate (never zero —
toward the harvested global mean projector output h̄) the span of a direction set; measure per-task
capability drop vs a rank-matched **random-direction** floor (3 seeds). PG2-**mix** is the subject
(only task-ready checkpoint; pt→mix projector Frobenius drift **0.327**, disclosed — claims scope to
the mix connector). Discovery/confirmation split via `enforce_split`; decision read once on the
sealed confirmation half. Capability metrics (not divergence): RefCOCO acc@0.5, TextVQA ANLS, VQAv2
soft-acc, COCO-Cap CIDEr (corpus; excluded from the concentration vote).

### Controls (§9-4, PASSED — `legB_controls.json`, discovery half)
Instrument validated: **all-ablate (Q=U, full rank) → projector dead** (drops 0.42–0.63;
refcoco→0.016, coco→0.010); **N4 image↔text shuffle collapses** (drops 0.17–0.45); **random
ablation is a weak floor** (within ±0.012 of baseline). Baselines strong (refcoco 0.64, textvqa
0.69, vqav2 0.84, CIDEr 1.14).

### Unblind + supplement (§9-5/§9-6 — `legB_unblind.json`, `legB_supplement.json`, confirmation half)
- **Concentration curve:** at small k, structured top-k ablation barely beats the random floor
  (refcoco k8 drop 0.059, textvqa 0.015, vqav2 0.018, coco 0.007). BH-FDR (q=0.05) finds
  structured > random only at k ≥ 8 with *tiny* effect sizes; **n_concentrated = 0** (no task
  reaches FDR-significant structure with a small-k knee).
- **Knee (re-gridded):** the true knee (50% of the all-ablate drop) is at **k ≈ 192–320 of 1152**
  (refcoco ~192, textvqa/vqav2/coco ~256–320) — far from concentrated (would be k ≤ 16), and the
  coarse-grid k=512 was a grid artifact (now pinned).
- **Basis check (bottom-k):** ablating the 128 *lowest*-variance directions has **zero effect**
  (drops ≈ 0). So information is not uniformly spread over all 1152, nor hidden in low-variance
  directions — it is **distributed across the top ~quarter of the singular spectrum**. This rules
  out the "SVD-ordering masks concentration" confound.

**Verdict:** **H_already-readable (diffuse re-basis).** The connector re-addresses pre-existing
(diffuse) structure across a few hundred directions rather than installing readability in a few.
**Honest scope (§6B):** this is *necessity of the bridge directions*, not a positive proof SigLIP is
"born linguistic"; a diffuse bridge is *consistent with* already-readable, not proof of it. Scoped
to the **mix** connector (pt drift 0.327).

---

## 3. §9 runbook execution + provenance

Preflight (MMLU 52.98≈51.3, AI2D 76.20≈74.7, `enforce_split`) → develop-on-control → adversarial
harness critic (2 CRITICAL + 7 MAJOR fixed: CONTROLS_OK gate, sdpa parity, hash-alignment,
per-(task,k) bootstrap seed, blind-tightening) → **freeze** `w11-behavioral-prereg` @ `3374082` →
controls-live gate (both legs PASS; **3 control-driven fixes**: ppl-denom = base not BEFORE-chimera,
VQAv2 streaming loader for disk, random-floor band) → **unblind once** → result critic →
blank-image diagnostic (OOD rejected) + Leg-B supplement → this doc + W7 fold.

**Artifacts (S3 `pg-lineage-769063704696`):** `results/w11_legA_controls`, `…_legA_unblind`,
`…_legA_diagnostic_v3`, `…_legB_controls_v3`, `…_legB_unblind`, `…_legB_supplement`, `…_figures`
(`fig_w11a_retention`, `fig_w11b_concentration`, `fig_w11_controls`; `fig_w11b_content_map`
deferred — exploratory attribution not harvested). **Compute:** AWS `pg` launcher, L40S/A10G,
self-terminating; ~8 GPU-h total. **Critic:** sonnet (different base model), 2 workflows.

## 4. Caveats (travel with every external claim)
1. **Leg A scope:** free-standing text knowledge-probe + fluency lost; grounded language retained.
   Measured on PG2-pt (the lineage subject). MMLU 5-shot is one knowledge-probe; the perplexity
   corroborates the general degradation.
2. **Leg B scope:** characterizes the PG2-**mix** connector (pt drift 0.327); not transferred to pt
   without that caveat. CIDEr uses whitespace tokenization (relative-drop metric); COCO excluded
   from the concentration vote (corpus, no per-item bootstrap).
3. **No confirmatory weight** (parent §2.5): W11 enriches W7; it cannot overturn A1/A2.
