# XGEN — Cross-Generation Seal — result

**Prereg:** `2026-06-07_xgen_crossgen_seal_prereg.md`, frozen `d8caace` (2026-06-07T18:20Z).
**Question:** do the two load-bearing PaliGemma-2 (Gemma-2, 26L) verdicts recur on the
`gemma-2b → PaliGemma-1` hop (Gemma-1, 18L) — a different architecture the theory never saw?
**Firewall:** PG2 enters as verdict LABELS only; every PG1 threshold is PG1-control-derived or
analytic. **Verdict: a sharp BOUNDARY — neither half is generation-invariant.**

## Seal (§11 prediction grid, filled)
| readout | observed (PG1) | null / threshold | PG1 label | PG2 label | match? |
|---|---|---|---|---|---|
| knowledge headroom (base−floor) | 0.157 | Δ_min 0.10 | power_ok (MMLU primary) | — | — |
| S_text (deletion), confirmation | 0.129, CI[0.040, 0.216] | θ_forget 0.1025 (FLOOR+noise) | **H_retain** | H_forget | **✗** |
| OOD diagnostic recovers? | 25.49% ≈ chance | — | genuine (not artifact) | genuine | ✓ (corroborating) |
| recovery gate (no transform recovers?) | max_R 0.123 ≪ τ 0.5 | τ_rec 0.5 / δ_rec 0.537 | H_deletion (non-suppression) | — | ✓ (corroborating) |
| median MLP f_perp (carrier) | 0.8675, CI[0.866, 0.869] | dim-counting null p95 0.8751 | **not-out-of-span** | out-of-span | **✗** |
| **the seal** | — | — | **{H_retain, not-out-of-span}** | **{H_forget, out-of-span}** | **BOUNDARY** |

Both verdicts break. The boundary theory's behavioral deletion verdict and its out-of-span
structural-carrier verdict are **both bounded to Gemma-2**; neither replicates on Gemma-1's PG1.

## V1 — decoder-isolated deletion (behavioral, CONFIRMATORY)
Running PG1's LM decoder as a standalone Gemma-1 text model (swap-back shell: PG1 decoder + base
gemma-2b embed_tokens/lm_head), MMLU 5-shot:

| arm | MMLU % |
|---|---|
| positive control (standalone base gemma-2b) | 40.54 (vs cite-verified anchor 42.3, \|Δ\|=1.76 ≤ 3.0 → PASS) |
| BEFORE = swap-back(base decoder) | 40.54 (extraction \|Δ\|=0.0 → the shell is faithful) |
| AFTER = swap-back(PG1 decoder) | 27.16 |
| FLOOR = swap-back(random decoder) | 24.79 (≈ 4-way chance) |

**Binding label: H_retain.** Under the frozen, firewall-clean §6 rule (S_text upper-CI < θ_forget,
θ_forget = FLOOR + eval-noise band set on the discovery half = 0.1025), the confirmation-half
S_text = 0.129 with upper-CI 0.216 **does not clear** the gate. PG1's isolated decoder retains a
small but **statistically detectable** residual of free-standing knowledge above floor: AFTER 27.16
vs FLOOR 24.79 (+2.37pp; positional McNemar z ≈ 4.66; S_text CI lower bound 0.040 excludes floor).
This is ~13–15% of the base→floor headroom — a large loss, but **not** deletion-to-floor.

The loss that *did* occur is genuine, not an instrument artifact:
- **Recovery gate (W14-R, reused): H_deletion.** No frozen prompt transform recovers the lost
  capability — max-over-transforms R_recover = 0.123 ≪ τ_rec 0.5 on the confirmation half (and ≪ τ
  on held-out); nothing beats baseline. So the loss is weight-level, not inference-time suppression.
- **OOD (blank-image, native PG1): no recover.** The released PG1 in its own in-distribution forward
  scores 25.49% ≈ chance — *below* the swap-back AFTER — so the loss is not a swap-back/embed artifact.
- Perplexity (corroborating only): AFTER/base = 30.1×.

So PG1 underwent **substantial, genuine, non-recoverable partial capability loss** — but it retains
more free-standing knowledge than PG2 did (PG2 label: H_forget). On the firewall-mandated same-rule
comparison, **V1 does not replicate.**

## V2 — out-of-span carrier (structural, DESCRIPTIVE)
ΔW₁ = W(PaliGemma-1 LM) − W(gemma-2b), per the 18×7 decoder matrices (recon residual 6.6e-16; 126
matched; square attention f_perp ≡ 0, excluded; read on the rectangular MLP only).

**Binding label: not-out-of-span (f_perp at the dimension-counting null).** Median MLP f_perp =
0.8675, CI[0.866, 0.869] — the **entire** CI sits below the dimension-counting null p95 = 0.8751
(3/3 seeds); enrichment 0.991; 0/54 MLP matrices clear the null. PG1's ΔW₁ shows **no out-of-span
enrichment** beyond a shape-matched random matrix. (Per §1, V2-break = "f_perp at the null"; this is
not a claim of positive in-span structure — the ordering observed 0.867 < shuffle 0.871 < null 0.875
shows essentially no structure of either sign.)

This is architectural, and the test is fair like-for-like: the analytic null f_perp = 1 − r²/(m·n)
adapts to shape. Gemma-1's MLP expansion is 8× (intermediate 16384 / hidden 2048) → null 0.875;
Gemma-2-2b's is 4× → null 0.75, the geometry where W15 read out-of-span. The break is **decisive,
not a dynamic-range failure**: to match W15's enrichment PG1 would need f_perp ≈ 0.945, and observed
0.867 is nowhere near it.

## The mechanistic finding (the headline)
The *same* ΔW₁ produces large, genuine, non-recoverable behavioral capability loss (V1) **while its
structural carrier is at the dimension-counting null** (V2, in-span/at-null). **Behavioral loss and
out-of-span carrier geometry are dissociable across generations.** The W15 "out-of-span carrier" is
therefore **not a universal precondition** for capability loss — it is Gemma-2-specific (or at least
not generation-invariant). This bounds the boundary theory's structural mechanism to Gemma-2.

## Controls (trinity)
Positive: base reproduces the Gemma-1 anchor (40.54 vs 42.3). Extraction: BEFORE = base (Δ=0.0) → the
swap-back shell does not itself corrupt competence. Floor: random decoder = 24.79 ≈ chance. Denom:
BEFORE−FLOOR = 0.157 > 0.05. Power: headroom 0.157 > Δ_min 0.10 (MMLU primary; modest range, disclosed).
CONTROLS_OK. V2: recon 6.6e-16 < 1e-10.

## §9.7 critic disclosures (folded; critic run `wf_f36505af`)
1. **A real error, corrected.** An earlier interpretation tried to bind V1 on a `S_text < 1−SESOI =
   0.90` bar → H_forget ("replicates"). The critic refuted this on three grounds, all correct: (a)
   0.90 appears nowhere in the frozen prereg; (b) it was a figure-code bug deleted *pre*-freeze; (c)
   **1−SESOI is a transported PG2 number → the exact firewall violation (threat #3)** the project
   exists to prevent. The binding V1 label is **H_retain** under the PG1-control θ_forget. The strict
   θ_forget vs a W11-A-style preservation bar is a §6 mis-specification flagged pre-freeze
   (`wf_acdd2958`) and frozen knowingly; it is disclosed here, not silently overwritten
   (`deletion.json.descriptive_v1_label = "H_retain"` stands).
2. **The seal is a BOUNDARY regardless of V1.** V2 breaks two-sided-decisively (even the f_perp
   upper-CI is below null), so "generation-invariant" was never tenable.
3. **down_proj row-shuffle is structurally vacuous** (a wide matrix's row-span is permutation-
   invariant → shuffle == observed). The V2 verdict rests on observed-vs-null (enrichment 0.991),
   not the shuffle; the shuffle is informative only for up/gate_proj.
4. **BH-FDR.** §6 mandates non-waivable BH-FDR; the verdicts here are decided by CI-vs-threshold
   (a single frozen application), so there is no family of p-values to correct — the FDR step is
   degenerate, disclosed rather than computed.
5. **Provenance.** `carrier.json` is a post-freeze re-run (`3f88b79`, SVD-reuse perf fix); the f_perp
   math is provably algebraic (SVD reuse cannot change it; verified bit-identical |Δ|=0 locally).
   The recovery confirmation universe (n=821, 13-transform subset) differs by design from the S_text
   confirmation universe (n=7453).

## Honest scope
A two-verdict cross-generation replication of PG2's behavioral (W11-A) and structural (W15) verdicts.
Result: a **clean boundary** — both break — plus the dissociation of behavioral loss from out-of-span
geometry. It is a gate-1 (predictive/generation-invariance) result that **bounds** the theory to
Gemma-2; it is not a new method, and it does not run the full entanglement carrier gate (optional
Phase 2, not triggered: V1 ∧ V2 did not replicate).

## Artifact registry
| artifact | source | input | tag |
|---|---|---|---|
| F1 S_text deletion | `infra/aws_pg/jobs/xgen_figures.py` | `deletion.json` @ d8caace | BEHAVIORAL · CONFIRMATORY |
| F2 carrier f_perp vs null + shuffle | `xgen_figures.py` | `carrier.json` @ 3f88b79 | WEIGHT · DESCRIPTIVE |
| F3 seal table | `xgen_figures.py` | both | FIREWALL:labels-only |
| `deletion.json` (V1) | `infra/aws_pg/jobs/xgen_deletion.py` | gemma-2b + paligemma-3b-pt-224 @ HF | run i-0a3c20df, d8caace |
| `carrier.json` (V2) | `infra/aws_pg/jobs/xgen_carrier.py` | same | run i-08045b62, 3f88b79 |
| `metrics.json` / `controls.json` | extracted from the two JSONs | — | provenance-tagged |
| `BASELINES_XGEN.md` | recomputed comparators | both | rendered baselines |
| swap-back shell | `infra/pg/swap_back.py` | dry-run `test_xgen_swapback.py` 19/19 | NEW instrument |
| recovery battery | `infra/pg/recovery_transforms.py` + `recovery_eval.py` | `test_recovery_transforms.py` 8/8 | REUSE (W14-R) |

## §9.8 STOP
V1 ∧ V2 did **not** replicate → the optional Phase-2 entanglement carrier gate is **not** triggered.
The deliverable is the seal: **a generation BOUNDARY** (behavioral deletion partial-not-full; out-of-
span carrier absent), with the dissociation finding bounding the W15 mechanism to Gemma-2. STOP.
