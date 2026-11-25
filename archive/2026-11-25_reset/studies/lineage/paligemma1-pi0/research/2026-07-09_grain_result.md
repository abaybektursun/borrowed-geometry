# GRAIN — results: the block-grain re-adjudication closed at its faithfulness gate

**Status:** CLOSED 2026-07-09. Spec `2026-07-08_grain_spec.md`; journal
`2026-07-08_grain_journal.md` (E1–E8); branch `science/grain`.
Freeze tags: `grain-T-freeze-2026-07-08` (fc3270d), `grain-T3v2-refreeze-2026-07-09`
(cb4cc14, labeled instrument re-freeze), `grain-G-freeze-2026-07-09`.

## Question

Is "no compact handle / distributed" a property of the program's capability reads, or of the
grain every prior instrument measured at? GRAIN trained the program's first in-house
featurizer — a block-sparse TopK dictionary on PG1's own multimodal residual stream (m=1
exactly the house BatchTopK SAE; 17/17 weight-free equivalence suite) — to re-adjudicate the
standing distributed verdicts at block grain.

## Setup

W=16384 latents, matched active rank K_blk·m = 96, m ∈ {1,4,8,16}, W9 training recipe, T1
harvest of 200k entering-residual rows/site at the frozen 4:1 VL:text mix. Sites resolved from
artifacts: L0 (S_action, the sealed ENDOW-O origin read) and L14 (S_vl home). PG1 sha
`35e4f464…`, eager; grain|-salted halves (VQA 2400 = 1246/1154, COCO 1024 = 491/533); RF =
dead-model-floor convention (replace-at floor = 0.0 at both sites; intact 0.6285; ppl gate
reproduced the invcore-FUNC artifact exactly, Δ=0.0). T3 fidelity gates behavior-calibrated
(FLENS rule), v2 = em-calibrated on BOTH legs (journal E6, frozen blind to the diagnostic).

## Results (each number recomputed from its artifact, cited inline)

**R1 — In-distribution training featurizes the stream at the reconstruction level,
everywhere.** Held-out FVU 0.014–0.033 at L0, 0.070–0.093 at L14; cosine(x̂,x) 0.95–0.99;
block-L0 ≈ R_active/m as designed (grain_t2/out/train_primary/gates.json;
grain_ts2/out/gates.json). The FLENS OOD failure (text-SAE EV<0 on the multimodal forward) is
defused by in-distribution training — at the reconstruction level.

**R2 — The v1 ppl gate was unpassable-by-construction; the em-calibrated v2 replaced it
(labeled).** Benign energy-matched random ablations at the splice's own residual energy cost
+1.8 to +5.6 ppl at L0 (grain_t3diag/out/gates.json) — no lossy featurizer could pass a ±0.5
reproduction tolerance. The v2 rule (Δppl ≤ em_ppl_mean + max(halfwidth, 0.5)) was frozen in
journal E6 BEFORE the diagnostic ran, with the blind prediction that m1 passes and m>1 fail —
which landed. The v1 INSTRUMENT-NULL verdict is preserved per config in the artifact.

**R3 — At L0 the BLOCK class is behaviorally unfaithful while 1-D grain is faithful; the VQA
damage is monotone in m.** Splice ΔVQA: m1 −0.010 (inside the ±0.02 em band) vs m4/m8/m16
−0.075/−0.125/−0.233 (4–10× outside), at near-identical reconstruction energy (1.3–3.1%).
Verdict at the primary site: `grain1_only` — H_instrument-unfaithful(grain-m)@L0, a real bound
on block-sparse-featurizer transfer to the embedding layer of a multimodal LM: block-quantized
reconstruction loses behavior that FVU and cosine cannot see, and loses more of it the coarser
the grain.

**R4 — At L14 BOTH grains fail: the splice's text-stream fidelity collapses while its VL
fidelity is adequate.** Δppl +15.97/+24.90/+31.13/+41.67 (m1→m16) against em-ppl bands of
+3–6, while m1/m4 sit INSIDE the em-VQA band (−0.055/−0.047 vs a band reaching −0.053)
(grain_ts2/out/gates.json). INSTRUMENT-NULL at the secondary site: featurizability of the PG1
stream at this budget/mix is stream- and site-dependent — VL-adequate, text-broken at
mid-stack.

**R5 — The confirmatory block-grain adjudication is UNRUN at both reads; the question stands
open, now with a measured boundary.** No H_block-grain / H_oblique / H_distributed-all-grains
label was issued (spec §5 requires a faithful dictionary as precondition). GAUGE's
block-sparsity hole is NOT closed: grain-mismatch remains a live escape, but it is now bounded
by "the natural constructive instrument for it fails behavioral faithfulness at the spec's
frozen training budget (W=16384, 4000 steps, 200k rows, 4:1 VL:text), in a characteristic
two-site, two-stream pattern".

**R6 — DESCRIPTIVE grain-1 screening of the sealed L0 read** (grain_gdisc_saction/out/
g_disc.json; no null, no sealed pass — E8 pivot): full-read (k=128) ablation effect 0.51
(intact 0.5917 → 0.29, dead floor 0.0); strongest single latents 0.079/0.053/0.043; the
cumulative union of 40 alignment→effect-selected latents reaches effect 0.60, exceeding the
full 128-dim read-span effect (0.52) at ~1/3 the rank. Uncontrolled (a capacity-artifact null
was not run in the descriptive branch); a cheap sealed+nulled successor cell exists on cached
banks.

**R7 — DESCRIPTIVE S2: the two independent S_action draws agree at latent grain far beyond
chance while disagreeing at subspace grain** (grain_s_atlas/out/metrics.json): top-8-aligned
latent sets Jaccard 0.6 vs permutation-null p95 = 0.0 (13,918 active latents); recomputed
subspace canonicity (k_can=16) 0.55. Six specific latents ({8327, 9524, 9639, 9949, 10234,
13411}) are shared across draws, and the behaviorally strongest screening latents in R6 are
among them. This is the direction of the pre-registered H_basis-ambiguity (P7) —
family-valuedness partly coordinate ambiguity inside shared structure — UNADJUDICATED
(2 draws, grain-1 fallback).

## What we do not know

- Whether a text-heavier mix, larger budget, per-stream dictionaries, or other sites yield
  block-faithful dictionaries (the INSTRUMENT-NULL is "at this budget/mix", as pre-registered).
- WHY block-quantization at L0 damages VQA monotonically in m at fixed reconstruction quality
  (hypothesis-to-kill for a successor: block selection quantizes embedding-cluster identity).
- Whether R6's 40-latent compactness survives a random-union null and a sealed pass.
- Whether R7's latent-set agreement survives ≥3 draws and an adjudicated rule.

## Prediction grid (§13, filled 1:1)

| # | prediction | result | verdict |
|---|---|---|---|
| P1 | both grains pass T3 at ≥1 config | grain-1 only, L0 only; L14 none | **MISS** |
| P2 | m* = 8; blocks cost nothing at matched rank | no m* anywhere; block FVU ≈ m1 FVU (recon leg was right) but behaviorally blocks cost a lot | **MISS** (partial: recon sub-claim held) |
| P3 | median block stable rank 2–5; image > text | atlas UNRUN (no faithful m* dict) | UNRUN |
| P4 | G primary H_oblique-leaning, compact rule does not clear | adjudication UNRUN — the gate closed before the adjudicator | UNRUN |
| P5 | m=1 union clearly worse than B* | UNRUN; the dry-run toy already showed the m=1 span MATCHING blocks (journal E3) | UNRUN (foreshadowed miss) |
| P6 | secondary same pattern, weaker | opposite: secondary failed HARDER (text collapse) | **MISS** |
| P7 | S2 H_basis-ambiguity fires | descriptive Jaccard 0.6 ≫ null 0.0 at low subspace canonicity — directionally supported, unadjudicated | PARTIAL |
| P8 | S3 monotone dose-response | UNRUN | UNRUN |
| P9 | X1 damage more block-concentrated | UNRUN | UNRUN |
| P10 | atlas + basis-ambiguity land either way | atlas did NOT land; basis-ambiguity signal did (descriptive) | **HALF-MISS** |

Score: 0 clean hits, 3 misses, 1 partial, 6 UNRUN — the grid earned its keep by showing how
far execution diverged from expectation, and WHERE (the faithfulness precondition, not the
science rules).

## Caveats (after the claims)

- The T3-v2 rule was authored after v1 fired (labeled re-freeze, journal E6); the v1 verdict
  is preserved in every artifact. The em-ppl calibration itself was blind-predicted.
- R6/R7 are DESCRIPTIVE: no matched nulls, no sealed exposure, no multiplicity control.
- One model (PG1), two sites, one training budget/mix; the ppl leg uses n_seq=60 in T3
  (n_seq=120 at Gate-0) — Δppl values are within-job consistent.
- S_action S2 runs on 2 banked draws at grain-1 (Gate-0 §C + E7 fallback).
- The em-noise null is an ABLATION perturbation; the splice is a RECONSTRUCTION perturbation —
  energy-matched but not shape-matched (disclosed at freeze, E1 #3).

## Provenance + compute

- Artifacts (pg-lineage S3, `results/`): grain_dryrun (17/17), grain_offline, grain_gate0,
  grain_t (harvest + site_stats + svl_draws), grain_t2 (primary grid + banks),
  grain_t3diag (v2 gates), grain_ts2 (secondary grid + banks), grain_gdisc_saction,
  grain_s_atlas, grain_figs. Dictionaries banked with config + data-manifest sha
  (d10a74da…) — all reusable for successors.
- Realized compute ≈ 2.5 GPU-h (g6e.8xlarge) + ~0.5 CPU-h — far under the §14 22–35 GPU-h
  envelope because the frozen pivots closed the confirmatory arms early; unspent budget does
  not roll (spec §14).
- No baseline number in this document is quoted from prose; every value traces to the named
  metrics.json.
