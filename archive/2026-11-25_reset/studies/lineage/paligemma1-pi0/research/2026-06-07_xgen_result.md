# XGEN — Cross-Generation Seal — result

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Prereg:** `2026-06-07_xgen_crossgen_seal_prereg.md`, frozen `d8caace` (2026-06-07T18:20Z).
**Question:** do the load-bearing PaliGemma-2 (Gemma-2) verdicts recur on the `gemma-2b →
PaliGemma-1` hop (Gemma-1, 18L) — a different architecture the theory never saw?
**Firewall:** PG2 enters as verdict LABELS only; every PG1 threshold is PG1-control-derived or
analytic.

> **CORRECTION (post-unblind, applied 2026-06-07).** An earlier version of this doc reported a
> "both verdicts break → boundary + dissociation" seal. That was **wrong**: it conflated two
> different `f_perp` objects (the `reference_fperp_two_objects` trap). V2 as preregistered measures
> the **raw-ΔW** out-of-span fraction (`gain_routing.decompose`), which is the **W12** object —
> *not* the W15 install-gradient "out-of-span carrier" (a different, gradient-based object). PG1's
> raw-ΔW is at-null, which **matches** PG2's raw-ΔW (W12, ¬H_new) → **V2 REPLICATES W12**. The W15
> carrier was never measured here (it needs the install-gradient machinery = the deferred Phase-2).
> The "dissociation" headline is **retracted**. Corrected seal below.

## Seal (§11 prediction grid, filled)
| readout | object | observed (PG1) | threshold | PG1 label | PG2 label | match? |
|---|---|---|---|---|---|---|
| knowledge headroom | — | base−floor 0.157 | Δ_min 0.10 | power_ok (MMLU primary) | — | — |
| V1 deletion (W11-A) | S_text behavioral | 0.129, CI[0.040, 0.216] | θ_forget 0.1025 | **H_retain** | H_forget | **✗** (PG1 retains more) |
| OOD recovers? | behavioral | 25.49% ≈ chance | — | genuine (not artifact) | genuine | ✓ |
| recovery (any transform recovers?) | behavioral | max_R 0.123 ≪ τ 0.5 | τ 0.5 / δ 0.537 | H_deletion (non-suppression) | — | ✓ |
| V2 (W12) | **raw-ΔW** out-of-span | f_perp 0.8675, CI[0.866, 0.869] | dim-counting null p95 0.8751 | **at-null** | at-null (¬H_new) | **✓ replicates** |
| W15 carrier | **install-gradient** f_perp | **NOT MEASURED** | — | — | out-of-span (0.81) | — (Phase-2) |

**Corrected verdict (mixed): the W12 raw-ΔW structural signature REPLICATES cross-generation; the
W11-A behavioral deletion is substantial but INCOMPLETE on Gemma-1 (partial retention, H_retain);
the W15 out-of-span carrier was NOT tested (different object — the deferred install-gradient Phase-2).**

## V1 — decoder-isolated deletion (behavioral, CONFIRMATORY)
PG1's LM decoder run as a standalone Gemma-1 text model (swap-back shell: PG1 decoder + base
gemma-2b embed_tokens/lm_head), MMLU 5-shot:

| arm | MMLU % |
|---|---|
| positive control (standalone base gemma-2b) | 40.54 (vs cite-verified anchor 42.3, \|Δ\|=1.76 ≤ 3.0 → PASS) |
| BEFORE = swap-back(base decoder) | 40.54 (extraction \|Δ\|=0.0 → the shell is faithful) |
| AFTER = swap-back(PG1 decoder) | 27.16 |
| FLOOR = swap-back(random decoder) | 24.79 (≈ 4-way chance) |

**Binding label: H_retain.** Under the frozen, firewall-clean §6 rule (S_text upper-CI < θ_forget;
θ_forget = FLOOR + eval-noise band on the discovery half = 0.1025), confirmation-half S_text = 0.129
(upper-CI 0.216) does **not** clear the gate. PG1's decoder retains a small but **statistically
detectable** residual above floor (AFTER 27.16 vs FLOOR 24.79, +2.37pp; McNemar z ≈ 4.66; S_text CI
lower bound 0.040 excludes floor) — ~13–15% of the base→floor headroom. A large loss, but **not**
deletion-to-floor; PG2's W11-A verdict was H_forget. **So V1 does not cleanly replicate: the
behavioral deletion is incomplete on Gemma-1.** (Power is modest — headroom 0.157 — so the residual,
while significant, sits on a limited dynamic range; disclosed.)

The loss that *did* occur is genuine, not an instrument artifact:
- **Recovery gate (W14-R, reused): H_deletion.** No frozen prompt transform recovers — max-over-
  transforms R_recover = 0.123 ≪ τ_rec 0.5 (confirmation and held-out); nothing beats baseline →
  weight-level loss, not inference-time suppression.
- **OOD (blank-image, native PG1): no recover** — released PG1 scores 25.49% ≈ chance (below the
  swap-back AFTER) → not a swap-back/embed artifact.
- Perplexity (corroborating only): AFTER/base = 30.1×.

## V2 — raw-ΔW out-of-span (structural, DESCRIPTIVE) — this is the W12 object
ΔW₁ = W(PaliGemma-1 LM) − W(gemma-2b), `gain_routing.decompose(base, PG1)` on the 18×7 decoder
matrices (recon 6.6e-16; square attention f_perp ≡ 0, excluded; rectangular MLP only).

**Binding label: at-null (replicates W12).** Median MLP f_perp = 0.8675, full CI[0.866, 0.869]
**below** the dimension-counting null p95 = 0.8751 (3/3 seeds); enrichment 0.991; 0/54 MLP matrices
clear the null. PG1's raw weight delta is **unenriched — at random expectation**. This is exactly
PG2's raw-ΔW finding (W12: ¬H_new, 0/7 types enriched). So **the W12 raw-ΔW verdict is
generation-invariant.** (The shape-matched analytic null adapts per architecture: Gemma-1's 8× MLP
expansion → null 0.875; Gemma-2's 4× → 0.75. The absolute number is meaningless without its null —
which is the whole point.)

**What V2 does NOT test:** the **W15** "out-of-span carrier" (f_perp = 0.81, enriched) is a *different
object* — the install-gradient (cotangent / ∂RefCOCO-loss) out-of-span, computed from gradients, not
from `decompose` on raw weights. The numbers 0.75 (raw null) and 0.81 (W15 carrier) are coincidentally
close, which is what makes the conflation seductive. **The W15 carrier was not measured on PG1**; doing
so requires the install-gradient machinery (the optional Phase-2). No claim is made here about W15's
generation-invariance.

## What this result is (and is not)
- **Replicates:** the W12 raw-ΔW structural verdict (ΔW₁ at the dimension-counting null) — a genuine
  out-of-sample (cross-generation) confirmation, firming W12's predictive reach.
- **Partially breaks:** the W11-A behavioral deletion — present and genuine (non-recoverable, non-
  artifact) but **incomplete** on Gemma-1 (PG1 retains a detectable residual; H_retain vs PG2 H_forget).
- **Untested:** the W15 install-gradient out-of-span carrier (needs Phase-2).

There is **no** "dissociation of behavioral loss from out-of-span carrier" claim — that earlier
headline was an artifact of comparing the raw-ΔW object to the W15 carrier object. To make any
dissociation claim, the W15 install-gradient f_perp must be measured on PG1.

## Controls (trinity)
Positive: base reproduces the Gemma-1 anchor (40.54 vs 42.3). Extraction: BEFORE = base (Δ=0.0) → the
swap-back shell does not corrupt competence. Floor: random decoder = 24.79 ≈ chance. Denom:
BEFORE−FLOOR = 0.157 > 0.05. Power: headroom 0.157 > Δ_min 0.10 (MMLU primary; modest range, disclosed).
CONTROLS_OK. V2: recon 6.6e-16 < 1e-10.

## Disclosures (critic `wf_f36505af` + the f_perp-object correction)
1. **V1 θ_forget firewall catch (critic).** An earlier reading bound V1 on `S_text < 1−SESOI = 0.90`
   → H_forget. The critic refuted it: 0.90 is absent from the prereg, was a pre-freeze figure bug, and
   `1−SESOI` is a **transported PG2 number = firewall threat #3**. Binding V1 = H_retain on the PG1-
   control θ_forget. The strict-vs-W11A θ_forget ambiguity is a §6 mis-specification (flagged pre-freeze
   `wf_acdd2958`), disclosed not overwritten.
2. **V2 f_perp-object conflation (this correction).** V2 measures raw-ΔW (W12), not the W15 install-
   carrier; PG1 at-null replicates W12, and the "boundary/dissociation" headline is retracted. (Per
   `reference_fperp_two_objects`; the §9.7 critic verified V2's mechanics but was not asked to check
   cross-study object identity, so it did not catch this — the memory did.)
3. **down_proj row-shuffle is structurally vacuous** (wide-matrix row-span permutation-invariant); the
   V2 (W12) verdict rests on observed-vs-null (enrichment 0.991), not the shuffle.
4. **BH-FDR** is degenerate here (verdicts decided by CI-vs-threshold, single frozen application) →
   disclosed, not computed.
5. **Provenance:** `carrier.json` is a post-freeze re-run (`3f88b79`, SVD-reuse, f_perp bit-identical
   |Δ|=0). Recovery confirmation universe (n=821) differs by design from the S_text universe (n=7453).

## Honest scope
A cross-generation replication of PG2's behavioral (W11-A) and *raw-ΔW structural* (W12) verdicts.
Result: **W12 raw-ΔW replicates; W11-A behavioral deletion is incomplete on Gemma-1; the W15
install-gradient carrier remains untested (Phase-2).** It firms W12's predictive reach and bounds
W11-A's completeness; it is not a new method, and the W15 carrier verdict's generation-invariance is
an open question requiring the install-gradient machinery.

## Artifact registry
| artifact | source | input | tag |
|---|---|---|---|
| F1 S_text deletion | `infra/aws_pg/jobs/xgen_figures.py` | `deletion.json` @ d8caace | BEHAVIORAL · CONFIRMATORY |
| F2 raw-ΔW f_perp vs null | `xgen_figures.py` | `carrier.json` @ 3f88b79 | WEIGHT (W12 object) · DESCRIPTIVE |
| F3 seal table | `xgen_figures.py` | both | FIREWALL:labels-only · V2=raw-ΔW(W12)≠W15 carrier |
| `deletion.json` (V1) | `infra/aws_pg/jobs/xgen_deletion.py` | gemma-2b + paligemma-3b-pt-224 @ HF | run i-0a3c20df, d8caace |
| `carrier.json` (V2 raw-ΔW) | `infra/aws_pg/jobs/xgen_carrier.py` | same | run i-08045b62, 3f88b79 |
| `metrics.json` / `controls.json` | extracted from the two JSONs | — | provenance-tagged |
| `BASELINES_XGEN.md` | recomputed comparators | both | rendered baselines |
| swap-back shell | `infra/pg/swap_back.py` | dry-run `test_xgen_swapback.py` 19/19 | NEW instrument |
| recovery battery | `infra/pg/recovery_transforms.py` + `recovery_eval.py` | `test_recovery_transforms.py` 8/8 | REUSE (W14-R) |

## §9.8 STOP / next
The deliverable is the mixed cross-generation result above. The **open** item is the W15 install-
gradient carrier on PG1 (the genuine Phase-2): port the W15 cotangent/install-gradient f_perp
machinery and measure it on PG1 — only then can the W15 verdict's generation-invariance (and any
behavioral-vs-carrier dissociation) be claimed. V1 ∧ V2-as-W15 did not both replicate as originally
framed, so the entanglement carrier gate is not triggered on the current (raw-ΔW) evidence.
