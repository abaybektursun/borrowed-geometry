# NOETHER — pre-registration: is the fine-tune's mid-stack change gauge drift or damage? (aligned bidirectional grafts)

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

## 0. Status + provenance
PRE-FREEZE DRAFT 2026-09-02 (freeze = dry-run gate + BINDs + review → tag `noether-freeze-<date>`).
Parent: BROCA (PR #130; verdict H_reader; artifact `s3://pg-lineage-769063704696/results/broca_sweep/out/metrics.json`),
HELMHOLTZ-1 (the pair, PRs #126–128), HELMHOLTZ-2 (instrument stack, PR #129). Named for Noether:
symmetries vs. conserved quantities — a change along a function-preserving direction costs nothing;
the thing that changes the conserved behaviour is the thing that matters. Generation firewall: a
gemma-2-generation program; Pair B (gemma-3) is a separate within-pair replication, never compared numerically.
Provenance rule: every number below that is not a frozen threshold is read from an artifact at run time
(BROCA's `metrics.json` for the known numbers; `docs/BASELINES.md` is not involved — no training baselines here).

## 1. Mission tie-in, question, decision, hypotheses
**Mission.** What does fine-tuning preserve and what does it change, and by what mechanism (foundation →
production). BROCA showed the PaliGemma-2 install left the knowledge computation intact and broke a late
reader (R = 1.0 by L24). It also left an unexplained asymmetry: the BROKEN model's residual state poisons
the HEALTHY model from L10 on (D ≈ 1.0 at L10–24), while the healthy state rescues the broken model only
from L19+. So for L10–L18 each model's suffix rejects the other's mid-stack state, yet the content is
recoverable (cloze fully restored at L21).

**Question.** In the band where the broken model's state is "poison" to a healthy suffix, is that state
(a) the same content in a drifted coordinate system that the broken model's own downstream layers
co-adapted to — **gauge drift**, function-preserving within the model, fatal only across models — or
(b) genuinely missing content — **damage**? And at what depth does the broken model's residual stream
stop linearly containing what the healthy model computes?

**Decision.** H_gauge ⇒ most of the fine-tune's mid-stack representational change is a reparameterization
that no behaviour depends on; model-diffing instruments that are not gauge-invariant (CKA, per-feature
SAE/crosscoder diffs) are reporting it as "change", and aligning before diffing becomes a required
preprocessing step (Wave 3 tests that directly). H_damage ⇒ the mid-stack change is real content loss
that BROCA's late-reader reading underweighted; the reader lesion story is amended to "content erodes
from L_loss, reader dies at L*". Either way the next instrument (aligned diffing, or an earlier locus) is
determined by which lands — a null and a positive lead to different tools.

**Hypotheses + killers (primary readout: aligned ablation curve D_M(L), see §2).**
- **H_gauge.** A linear (affine) map fitted on unlabeled paired activations removes ≥ 70 % of the
  damage the broken state transports into the healthy model at the band layers {10, 12, 14}
  (G(L) ≥ 0.7 at ≥ 2 of 3), beating the matched-capacity random map and the shuffled-fit map by ≥ T,
  while the same map applied to a WRONG item's state transports damage unchanged (D ≥ 0.7). KILLED by
  G < 0.7 at ≥ 2 band layers, or by failing to beat the nulls, or by the wrong-item control restoring
  (then the map is doing the computation, not revealing it — VOID at that layer).
- **H_damage.** No affine map of any rank recovers: G(L) < 0.3 at all band layers. KILLED by any band
  layer with G ≥ 0.3 beating the nulls.
- **H_partial.** 0.3 ≤ G < 0.7 (part gauge, part damage) — reported by components; the rank ladder and
  the content-persistence depth become the headline instead of a binary.
- **H_trivial (modifier, not a competitor).** A diagonal (per-dimension scale + bias) map achieves ≥ 80 %
  of the full map's G — the drift is a rescaling, not a rotation. Reported either way.
- **H_format-only (the elegant one, listed to be killed).** Aligned RESTORATION (healthy state mapped
  into the broken format, broken suffix) at L ≤ 14 reaches R ≥ 0.6 — i.e. even BROCA's "late reader
  lesion" is format. Predicted FALSE (R ≤ T); if it lands, BROCA's H_reader is re-scoped to
  "co-adaptation, no damage", reported in full. (Exploratory rows; 2 evals.)

**Falsification table.** H_gauge dies on low G / null tie / wrong-item leak. H_damage dies on any real
G ≥ 0.3. The rank claim ("the change is functionally rank-k") dies if the matched-spectrum random rank-k
map reaches half the fitted map's G (capacity, not content). The tooling claim (Wave 3) dies if aligning
does not raise the instrument's agreement with the causal profile above the raw instrument's.

## 2. Estimand + instrument identity
- **Population.** The frozen HELMHOLTZ-1 pair via `diff_harvest.build_before_after(device, pg_key="PG",
  attn_impl="eager")` — AFTER = PG2-install decoder inside the VLM (broken), BEFORE = same shell with
  base gemma-2-2b LM (healthy); 26 layers, d = 2304 (asserted at bind). 285 MMLU items (5/subject,
  `n_per_subject=5`, item order fixed by `mmlu_blankimg`), paired by `per_item_hash`.
- **Contrast.** For direction broken→healthy at layer L and map M:
  `D_M(L) = (acc_before − acc[healthy recipient, broken donor mapped by M at L]) / (acc_before − acc_after)`
  (BROCA's ablation D with the map inserted; M = identity reproduces BROCA). Primary estimand:
  **gauge fraction** `G(L) = (D_I(L) − D_M(L)) / D_I(L)` for M = the full fitted affine map, at the band
  layers {10, 12, 14} (frozen from BROCA's artifact: D_I ≥ 1.0, R ≤ 0.06 there). Secondary: the full
  sweep D_M(L) at stride 2 (+ last layer) = the **content-persistence profile** P(L) = 1 − D_M(L), and
  `L_loss` = first L with D_M(L') > 0.7 for all L' ≥ L (sustained), reported against BROCA's L* = 21.
- **Instrument.** `PatchedLM(donor, recipient, dl, rl, L, mismatch, transform)` — BROCA's wrapper with an
  optional per-token affine `transform` applied to the captured donor residual before it REPLACES the
  recipient's layer-L output (full sequence, image + text positions, identical inputs both sides).
  Scoring: `text_eval.mmlu_blankimg` (5-shot, blank gray-128 image, choice-letter argmax). Maps live in
  `infra/pg/noether_core.py` (pure numpy, dry-run gated): ridge affine fit from streamed sufficient
  statistics, λ chosen by held-out reconstruction MSE (control data only), rank-k truncation of Δ = W − I,
  matched-spectrum random Δ, shuffled-fit map, diagonal and mean-only maps.
- **Intercurrent events.** A layer's aligned readouts are VOID if the wrong-item-through-map control
  restores (D < 0.7) — the map carries content. A run is VOID if the identity-map D at {10, 14, 20}
  fails to reproduce BROCA's artifact within 0.02 (deterministic pair; this is the preflight known number),
  or if any self-patch identity check fails.
- **Summary.** Per-layer D and G with paired item-bootstrap 95 % CIs (2000 resamples, seed 1337);
  null band from the matched nulls; T frozen as in BROCA (max(2 × band, 0.10)).

## 3. Design, MDE, arms
**MDE = Wave 1 (one job, one session):** aligned ablation curve. Fit the broken→healthy affine map at
every sweep layer from unlabeled paired activations (§4), then run D_M(L) for M = full map at
L ∈ {0, 2, …, 24, 25} (13 cuts); at the band {10, 12, 14} additionally: matched-spectrum random map,
shuffled-fit map, wrong-item-through-map, diagonal map, mean-only map; at L_band = argmax_L∈band G(L)
(frozen rule): the rank ladder k ∈ {1, 8, 64, 512} (+ full) and the matched-spectrum random ladder at
the same k. Two exploratory aligned-restoration rows (healthy→broken map) at L ∈ {10, 14}.
What each piece adds: the sweep gives the persistence profile; the band nulls license the G claim; the
ladder gives the dose-response (#7) and the rank; the wrong-item control is the one that can VOID.

**Wave 2 (SESSION 2, gated on H_gauge or H_partial): align-then-diff.** Does aligning make a
state-probing instrument track the causal profile? Per layer: raw CKA(before, after) and aligned
CKA(before, M(after)); raw vs aligned Gemma-Scope-1 (gemma-2-2b residual, the HELMHOLTZ-1 loader path)
JumpReLU rate-diff score. Pre-registered readout: Spearman ρ between the instrument's layer profile and
P(L) — aligned must exceed raw by ≥ 0.3 to claim "align-before-diff"; both reported.

**Wave 3 (SESSION 3, gated on Wave 1 verdict ≠ VOID): the two instrument-discriminating pairs on
gemma-3-4b.** Honest scope note: the gemma-3 program (HELMHOLTZ-2) never studied a PaliGemma-2-class
production fine-tune — it ran pt-vs-it as a positive control plus our own LoRA/full-FT lesions, and its
public-FT survey (A2 list, incl. `google/medgemma-4b-pt`) was PARKED, never run. Wave 3 closes that gap
with two pairs whose answer is known by construction, so the instrument must flip between them:
- **Pair B — damage-positive control:** gemma-3-4b-pt vs the H-2 permuted-label LoRA (16k×6 rung, cloze
  drop 0.997 — content destroyed by the H-2 artifact). Must read H_damage (G < 0.3 at its band).
- **Pair C — gauge-positive control:** gemma-3-4b-pt vs `google/medgemma-4b-pt` (a serious, expensive
  production fine-tune of the same base; the A2 survey's preserved-capability anchor — its MMLU is not
  destroyed). Any raw graft damage D_I > 0 there is co-adapted drift by construction, so the aligned
  graft must drive D → 0 (H_gauge). Gated on HF access to the gated repo (disclose if inaccessible).
If the instrument reads H_gauge on B or H_damage on C, it is broken and Wave 1 is VOID. Within-pair
only; no cross-generation numbers. Layer resolution for gemma-3 reuses the H-2 seed job's bind path.

## 4. Data
- **Eval set:** MMLU test rows[:5] per subject (285 items), the BROCA set; hashes asserted equal to the
  in-run baselines' `per_item_hash`.
- **FIT-A corpus (map fitting, in forward-condition):** MMLU test rows[5:11] per subject (342 prompts,
  disjoint from eval by construction; asserted disjoint by hash), rendered exactly as the eval prompts
  (subject header + 5 dev shots + question + choices + "Answer:"), blank gray-128 image. Labels are never
  read. All real positions (text + image tokens) enter the fit; the map is applied to all positions,
  matching the graft. Held split: sha1(question[:64]) first nibble < 4 (≈ 25 %) → λ selection only.
- **FIT-B corpus (generalization row, secondary):** wikitext-2-raw test text under the same blank-image
  forward, 60k tokens; map fitted on FIT-B and evaluated at {10, 14} only (does a map fitted off-task
  transfer?).
- Content hashes of the prompt lists and the fit statistics written to `out/manifest.json`.

## 5. Controls (each gates a claim)
| control | gates |
|---|---|
| identity map at {10, 14, 20} reproduces BROCA's D within 0.02 | wiring; the preflight known number |
| self-patch identity (before→before, after→after) at L12 | wiring (minute-1) |
| matched-spectrum random Δ_k (same singular values, random U/V) | "any map of this size does it" |
| shuffled-fit map (X rolled by one item within micro-batch during accumulation) | "mean/covariance matching does it" |
| wrong-item donor THROUGH the fitted map | "the map carries the answer" → VOID rule |
| mean-only and diagonal maps | H_trivial modifier |
| FIT-B off-task map | generalization of the map |

## 6. Metrics + frozen decision rules (set before any aligned accuracy exists)
Null band = max over band layers and null types of (D_I − D_null) (how much the nulls "recover");
T = max(2 × band, 0.10). H_gauge ⟺ G ≥ 0.7 at ≥ 2 of {10, 12, 14} AND (D_I − D_full) − max null
recovery ≥ T at those layers AND wrong-item-through-map D ≥ 0.7 at those layers. H_damage ⟺ G < 0.3
at all three. H_partial otherwise. VOID per §2. Rank: k* = smallest k with G_k ≥ 0.8 G_full; the rank is
CLAIMED only if the random matched-spectrum map at k* has G < 0.5 G_full, else DESCRIPTIVE.
H_trivial modifier ⟺ G_diag ≥ 0.8 G_full. L_loss reported descriptively with CI. Verdict function:
`noether_core.noether_verdict` (pure; all branches reachable in the dry-run).

## 7. Statistical analysis plan
Paired item bootstrap (2000, seed 1337) for every acc difference → CIs on D, G. No multiplicity control
needed for the three frozen band layers (one pre-specified rule over them); the 13-layer profile is
descriptive with per-layer CIs. Effect vs. null: the null band above, never vs. zero. Resolution note:
SE(acc) ≈ 0.03 on 285 items ⇒ SE(D) ≈ 0.16; the rules use margins (0.7 vs 0.3) and a 2-of-3 layer
requirement for that reason; the ladder knee is reported with CIs and not over-read.

## 8. Threats-to-validity budget
| threat | effect | mitigation |
|---|---|---|
| map overfits the fit tokens | fake recovery | ridge λ by held-out prompt MSE; N ≈ 3×10⁵ tokens ≫ d; wrong-item control |
| map smuggles content (does the computation) | fake H_gauge | wrong-item-through-map VOID rule; shuffled-fit null |
| map fitted on MMLU-format prompts only | tied to the eval distribution | FIT-B off-task map at 2 layers |
| image-token statistics dominate the fit | text positions poorly aligned | fit MSE reported per position class; single map applied uniformly (matches the graft) |
| the healthy tail is robust to anything | D low for trivial reasons | BROCA raw D ≈ 1.0 and the mean-only null show it is not |
| TF32 / numerics in the fit | ill-conditioned W | stats accumulated fp32 with TF32 off; solve fp64 on CPU; held MSE printed |
| 285-item resolution | knee/rank over-read | margins + 2-of-3 rule; CIs on every number |
| single pair | anecdote | Wave 3 replication on a known-content-loss pair (instrument must flip) |
| a fitted linear map is a strong intervention | "of course something linear helps" | the matched-capacity random and shuffled nulls are the achievable-null floor; the claim is G vs those |

## 9. Blind protocol + runbook (one job; server-side; fail-loud; metrics.json incremental)
1. Preflight (minute 1): bind n_layers=26/d=2304; self-patch identity at L12 on 1 item/subject;
   1-batch eval smoke. 2. Baselines ONCE; assert `per_item_hash` pairing; assert reproduction of BROCA's
   `acc_before/after` within 1e-9 (deterministic pair). 3. Stream fit statistics over FIT-A at all sweep
   layers (both directions from the same stats), λ by held MSE per layer; write `maps/` (W, b, λ, MSE)
   and the manifest. 4. Identity-map D at {10, 14, 20} → must match BROCA's artifact within 0.02 (VOID
   otherwise). 5. CONTROLS BEFORE CONTRAST at the band: random-matched, shuffled-fit, wrong-item-through-map,
   mean, diag → null band, T frozen and written. 6. Full-map sweep (13 cuts). 7. Rank ladder + random ladder
   at L_band (frozen argmax rule). 8. FIT-B map at {10, 14}. 9. Exploratory aligned-restoration rows.
   10. Verdict grid filled by `noether_verdict`; print `NOETHER_OK {...}`.
Session plan: Wave 1 = one session, one job. Waves 2/3 each their own session with a HANDOFF artifact
(ledger state, open jobs, next action). Predictions journaled before launch (journal §pre-unblind).

## 10. Artifacts + figures
`out/metrics.json` (baselines, maps summary, nulls, band, T, curve, ladder, verdict, elapsed),
`out/manifest.json` (prompt hashes, token counts, λ, MSE per layer/position class), `out/maps/*.npz`
(W, b per layer/direction — the reusable object for Wave 2). Figures (Wave 1): (1) D_I(L) vs D_full(L)
with CIs and the null band shaded, BROCA's R(L) overlaid — the persistence profile against the repair
profile; (2) the rank ladder at L_band with the random-matched ladder; (3) band bar chart of all maps.
Registry rows with SHA + input hashes; PNG + PDF.

## 11. Pre-registered prediction grid (fill at unblind)
| readout | H_gauge | H_partial | H_damage | OBSERVED |
|---|---|---|---|---|
| G at {10,12,14} | ≥ 0.7 (≥2/3) | 0.3–0.7 | < 0.3 all | |
| full map vs best null (D units) | ≥ T | ≥ T | < T | |
| wrong-item-through-map D | ≥ 0.7 | ≥ 0.7 | — | |
| diag map G / full G | reported | reported | reported | |
| k* and random-at-k* | reported; claimed iff random < 0.5 G_full | | | |
| L_loss vs BROCA L* = 21 | L_loss ≥ 16 | 10 ≤ L_loss < 16 | L_loss ≤ 10 | |
| aligned restoration R at {10,14} (exploratory) | ≤ T predicted | ≤ T | ≤ T | |

## 12. Mistake ledger (H-1/H-2/BROCA lessons → enforcement here)
1. Naming/shape drift → bind block asserts n_layers/d_model; map shapes asserted against d at load.
2. Late-failing wiring → minute-1 self-patch + smoke before any fit; identity-map reproduction of BROCA
   before any aligned cut.
3. Elementwise-parity traps → TF32 off for the stats; fp64 solve; gates on accuracy equality and
   |Δ| bounds, no big-tensor allclose.
4. Self-clobbering artifacts → maps under `out/maps/` written once; metrics.json appended per cut.
5. Eval cost → baselines once; stats for ALL layers streamed in ONE pass over FIT-A (both directions
   free from the same statistics); every null reuses the fitted W (no refits except shuffled).
6. Capacity thrash → single g6e.2xlarge job (weights cached since H-1), ladder 2xl,xl,4xl,8xl; Vast
   fallback per the compute policy (auto picker, net probe, TTL dead-man, yes-piped destroy).
7. Post-hoc tuning → every threshold in §6 frozen here; L_band and k* by frozen rules; λ by held MSE only.
8. BROCA gap: the ablation direction was computed inline and skipped pass-2 layers → both directions and
   every null go through `noether_core` functions and the same loop; no inline formulas.
9. Session capacity → Wave 1 alone in this session; Waves 2/3 need a HANDOFF.
10. Process: no unrequested subagents; prior-art check done in-thread and recorded in §13.

## 13. Compute budget + references (scoping)
~40 evals × ≈4 min + one streaming stats pass (≈10 min) + preflight ⇒ ≈ 3 GPU-h g6e.2xlarge ≈ **$7**
(≈ $4 on a Vast H100). No new weights.
Prior art (checked 2026-09-02, claim-level): cross-model affine/autoencoder residual maps for steering
transfer incl. fine-tune→base (arXiv 2503.04429 — no capability curves, no matched/shuffled nulls, no
decomposition; NARROWS: "cross-model maps exist"); cross-model layerwise patching to audit unlearning
depth (arXiv 2605.24614, UDS — one direction, no alignment, explicitly assumes "remaining nonlinear layers
realign distorted vectors"; NARROWS the unlearning framing and hands us that assumption as a hypothesis
to test); CMAP (Prakash et al. 2024, arXiv 2402.14811 — cross-model patching for circuits); crosscoder
sparsity artifacts (arXiv 2504.02922 — objective-level artifacts, complementary to the substrate-level
confound tested here); an affine-realignment forgetting claim (arXiv 2601.18699, "38 % recovery" —
UNVERIFIED at claim level, models listed are closed API models; cited only as consistent-with, never
predicted-by). Scoping sentence for the write-up: *we do not introduce cross-model maps or cross-model
patching; we introduce the bidirectional aligned-graft decomposition with matched-capacity and
wrong-item nulls, and use it to separate gauge drift from damage layerwise and to test whether
alignment restores diffing-instrument validity.*
