# ERLANGEN — result

Spec `2026-08-03_erlangen_program_spec.md` (sha `03b20cc0…`, executor copy sha-identical to the
director copy) · amendments `2026-08-03_erlangen_amendments.md` (sha `2375fc82…`) · predictions
registered before any arm unblinded in `2026-08-03_erlangen_prediction_grid.md` · execution journal
`2026-08-03_erlangen_journal.md`. Branch `science/erlangen`.

> **Every number below is recomputed from a banked artifact** (`s3://pg-lineage-769063704696/
> results/erlangen_*/out/*.json`), never quoted from prose. Baseline discipline: no lineage
> baseline is compared against here — every contrast in this document is internal to ERLANGEN's own
> frozen instrument, and the two places where a prior program's verdict is invoked
> (invariant_core, forgetting-locus) are cited at the level of verdicts only.

---

## The question

Can the parts of a network be typed by **what leaves their function unchanged** — the Erlangen move
— rather than by what they contain? And do four independent consequences of "computation is a
geometric object" survive contact with measurement: that the type inventory converges, that
retargeting cost is a metric, that the untouched core's avoidance is architectural, and that
compositional task structure predicts transplantability?

## What ran

Seven arms, ~40 GPU-h of the 500 GPU-h cap. All instrument gates and both nulls per arm are in the
artifacts. Governance: executor worktree sha-compared clean at the start; the offline gate replayed
every §6 decision on a planted event (35/35) before any GPU minute and caught two real defects.

---

## Results

### 1. No readout recovers the known types — and my first explanation of why was my own bug

> **CORRECTION, and it retracts two claims I made earlier in this program.** The fingerprint
> battery originally prepended a space to every target string. The processor's `suffix=` path
> builds `…prefix \n suffix`, so `" yes"` tokenises differently from the `"yes"` a PaliGemma
> fine-tune emits. Re-running the MDE with targets passed verbatim moves the construct-validity
> ρ from **−0.238 to +0.413**, flips the projector's NLL damage from **−1.78 to +2.12**, and
> collapses the secondary grid's ARI from **0.571 to 0.000**. Both of the following are therefore
> **RETRACTED**: (a) "likelihood and capability dissociate at the components that break the image
> path", and (b) the LM-internal type structure at ARI 0.571 with perfect stability. Both were
> artefacts of the defect. The corrected numbers are the ones tabulated below.

`H_types-converge` is **not supported by any readout run**:

| readout | grid | ARI | perm p | split-half stability | unmeasurable | verdict |
|---|---|---|---|---|---|---|
| NLL, targets **corrected** (n=64) | primary | **−0.090** | 1.000 | 0.286 | 0/12 | FAIL |
| NLL, targets **corrected** (n=64) | secondary | **0.000** | 0.567 | 0.368 | 0/12 | FAIL |
| generation battery (n=64) | primary | 0.383 | 0.022 | 0.187 | 4/12 | VOID |
| generation battery (n=64) | secondary | 0.389 | 0.018 | 0.280 | 8/12 | VOID |
| generation battery (n=256) | primary | −0.014 | 0.617 | 0.113 | 3/12 | VOID |
| generation battery (n=256) | secondary | 0.137 | 0.229 | 0.103 | 9/12 | VOID |
| *(NLL, defective targets — superseded)* | *primary / secondary* | *0.052 / 0.571* | *0.269 / 0.002* | *0.267 / 1.000* | *0/12* | *retracted* |

Two independent readouts, four grid-runs after correction, and the clustering of magnitude-
normalised response fingerprints recovers **nothing** of the three content-free roles that three
prior programs established on this exact model. Under the generation battery, quadrupling items
made ARI *worse* (0.383 → −0.014), so this is not an under-powering story that more compute fixes:
with greedy decode a single component's ablation does not move task accuracy above item noise for
3–9 of 12 components.

The A5 construct-validity gate still does not pass after the correction (ρ = 0.413, CI
[−0.357, +0.881], threshold 0.5 with CI > 0) — rank agreement between the dense and the
capability-valid readout is **positive but not established** at n = 12 components. So the
pre-committed re-scope was the right branch to take, for a weaker reason than I first gave.

**What survives as the methodological result:** on this model, response-fingerprint typing is
limited by readout resolution — the capability-valid readout cannot resolve single-component
ablations, and the readout that can resolve them has not been shown to track capability. Per the
frozen rule (spec §3) the full T screen did not run.

The mechanics of the instrument are not in doubt: the in-line P3 identity control reads **exactly
0.0** across all components in every MDE run, and forward validity passes (Δ_perception +1.78).

### 2. Architecture order IS visible in intervention commutators (Arm A, P2 PASS)

The spec's commutator was **identically zero by construction** — weight edits on disjoint matrices
commute — so amendment A2 rebuilt the arm on state-dependent activation interventions whose (Q, h̄)
are harvested under whatever is already installed. Over the full ordered K = 24 grid (252 ordered
commutators):

| quantity | value |
|---|---|
| median layer-ordered commutator | **0.1016** |
| Null-1 exact-commutation floor (p97.5) | 0.0381 |
| Null-2 re-harvest median (the saturation ceiling) | 0.0214 |
| flow-sign fraction | **0.901** |
| dependency edges / mutual / undefined | 24 / 0 / 0 |

The positive is 2.7× the exact floor, **the re-harvest null sits below it** (so re-harvesting does
not by itself manufacture non-commutation — the guard that made P2 able to fail did not fire), and
90% of layer-ordered pairs carry the information-flow sign. Every cross-locus edge runs
shallow→deep; the only same-locus edges run top-σ/random → bottom-σ.

### 3. The untouched core is REPELLED — and neither gradient availability nor curvature explains it

Over **50 live training runs**, with the Arm-B rider on every one:

| quantity | core / matched-random | 95% CI |
|---|---|---|
| per-step **gradient** energy ratio | **8.69** | [8.23, 9.48] |
| end-of-run **displacement** ratio | **0.313** | [0.285, 0.339] |
| curvature vᵀHv, core vs random | ≈9–10× throughout training | — |

`H_architecture-wall` is **KILLED**, robustly: the core is not gradient-starved. The training
gradient carries **8.7× more** energy there than in a matched-random subspace of equal dimension,
while net displacement is **3× LESS** than random. The frozen rule returns the registered
alternative **`H_repelled`** — signal enters, motion does not follow.

**A structured control run in self-audit refutes the mechanism I first proposed.** A Haar-random
null only shows a subspace is *activation-aligned*; it cannot show the core is special among
aligned subspaces. Re-running the identical rider with the **top-k eigenspace of the same consensus
Gram** (4 cells):

| subspace of the same operator | gradient ratio | displacement ratio | curvature ratio |
|---|---|---|---|
| **bottom-k** (the avoided core) | 8.7 | **0.31** | ≈10× |
| **top-k** (where fine-tunes do move) | 6.9 – 10.2 | **7.5 – 11.4** | 8 – 14× |

The two structured subspaces are **indistinguishable in gradient energy and in curvature**, and
differ by **≈34× in realised displacement**. So:

- the 8.7× gradient enrichment is a property of being activation-aligned, **not** of being the core
  — the honest scope, which the unstructured null could not have given;
- **my stiffness explanation is RETRACTED.** The core is not avoided because it is stiff: the top-k
  is equally stiff (and equally gradient-rich) and moves ten times *more* than random;
- what remains is sharper than what I started with: **the core is avoided despite comparable
  gradient availability and comparable curvature.** Neither of the two obvious mechanical
  explanations survives, and the cause is open.

The displacement leg is close to circular by construction and is labelled as such: the core is
*defined* as where the FT roster's ΔW is small, so a new fine-tune moving little there is largely
the definition replicating. What it does add is that the definition **generalises to held-out
adaptations** — 50 runs across 5 destination tasks that were not the ones the basis was fitted on
in any per-cell sense.

Basis provenance: recomputed here by the invariant_core estimand over the five M-task fine-tunes —
**36/36 q/k matrices** have a bottom-k band below the matched-random null. Scope stated in the
artifact: a **5-fine-tune consensus core**, not the 24-child core. One control cell's step-0
curvature ratio is numerically degenerate (a near-zero random denominator) and is excluded from the
range quoted above.

### 4. The VLA hop's minimal restoration set is MLP + v/o at every depth (Arm D)

Forced-choice VQA, chance 0.25 exactly: **PG1 = 0.734**, **π0 re-shell = 0.281**, threshold 0.492.
231 oracle calls.

- Witness **family** over 12 component groups: sizes **[7, 7, 5]** — non-unique, as registered.
- Layer-granularity refinement of the smallest witness: **16 blocks**, not truncated — `mlp` at
  L2,3,4,6,8,9,10,13,15,16,17 and `v/o` at L6,9,13,16,17.
- **No q/k, no vision, no projector, no embedding appears in any witness.**
- Matched-random sets of equal size restore **1 of 6** times (0.359, 0.312, 0.281, **0.547**, 0.375,
  0.359) — reported with its small n; the witness is better than random but not uniquely so.
- **Monotonicity violations: 0** — delta-debugging's assumption held, which was audited, not assumed.

By a completely different route (search over restorations rather than a projection statistic) this
corroborates forgetting-locus's verdict that the forgetting bulk sits in the **complement of q/k**.

### 5. Early attention transplants freely; MLP, embedding and vision do not (Arm X, corrected run)

Re-run with corrected targets after the self-audit (the old numbers are superseded; the structure
survives and the undefined-normaliser count roughly halves, e.g. the projector 12/20 → 4/20 `nan`).

P3 exact (max self-transplant drift **0.0**; every diagonal +1.000). N3 fires on `ft_max`
(refcoco-seg, Δ_perception = −0.49) — its row and column are VOID and not interpreted.

Pooled compatibility (1 = the transplant costs the host nothing, 0 = as bad as deleting the group,
<0 = worse than deleting it):

| host ← donor | pg1 | pi0 | pi05 | ft_min |
|---|---|---|---|---|
| **pg1** | 1.000 | 0.326 | −4.217 | 1.000 |
| **pi0** | 0.938 | 1.000 | −3.025 | 0.975 |
| **pi05** | −0.424 | 0.449 | 1.000 | −0.354 |
| **ft_min** | 0.988 | 0.443 | −2.626 | 1.000 |

By component group over foreign donors, in rank order:

| transplants freely | | resists transplant | |
|---|---|---|---|
| `lm_early_vo` | **+0.951** | `lm_mid_mlp` | **−4.007** |
| `lm_early_qk` | +0.868 | `lm_late_vo` | −3.354 |
| `lm_mid_qk` | +0.846 | `embedding` | −2.644 |
| **`projector`** | **+0.687** | `vision` | −1.285 |
| `lm_late_qk` | +0.569 | | |
| `lm_mid_vo` / `lm_early_mlp` / `lm_late_mlp` | +0.45 / +0.39 / +0.37 | | |

The readable structure: **early attention (q/k and v/o) is broadly interchangeable across the whole
lineage, and so is the learned connector**, while **mid/late MLP, the embedding table and the vision
tower are not** — installing a foreign one is worse than deleting the group outright. Two
asymmetries: **π0 is a permissive host** (foreign components install at 0.92–0.98) while **π0.5
rejects every donor but π0** and is catastrophic as a donor into anything (−0.35 to −10.9).
**PG1 ↔ ft_min are mutually free** (0.988 / 1.000).

*Scope:* compatibility is normalised by deletion damage measured with the NLL readout, whose rank
agreement with the capability-valid battery is positive but not established (Result 1). Cells whose
normaliser is non-positive are `nan` (4/20 for most groups, 8/20 for `lm_mid_qk`) and excluded.

### 6. Compositional task structure does not predict transplantability (`H_mirror-v2`, not supported)

Mantel r = **+0.106**, p = 0.729 under the pre-data annotation A; r = +0.162, p = 0.552 under the
independently-derived annotation B (corrected run; the defective run gave +0.242/+0.286 with
p = 0.430/0.310 — the null is robust to the correction). Both annotations were authored and hashed
(`be220e99f29b969a`) before any transplant was measured, over every candidate unit so that Gate-0's
weight-based ft-max/ft-min selection could not influence them. Similarity died in PLENUM; the
structured retry dies too, and the second annotation agrees.

### 7. The grammar engine is valid, and nothing structured reproduces a real hop (Arm G)

**P6 PASSES**: the planted rank-8 + interface edit is recovered at **rank 1** (ε = 0.0068 ≤ 0.05).
On every real hop (`install`, `pi0`, `pi05`, `ft_max`, `ft_min`) **no structured program meets
ε = 0.05** — π0.5 at sparse-0.1 sits at ε = 34.9, π0 at rank-16 at ε = 2.57 — so both grammars fall
back to `dense` and the compression ratio is **1.0**: the typed grammar buys nothing on real
lineage hops at this fidelity. Consistent with W1 (full-rank, depth-uniform ΔW) and W15
(out-of-span). Fidelity here is behavioural, not Frobenius (W12: energy ≠ function). The ε-sweep is
banked beside the frozen ε.

### 8. Retargeting cost is strongly ASYMMETRIC; the triangle reading does not survive its own gate

50 cells (5×5 destinations × 2 seeds), one frozen recipe (r512, α=r, lr 2e-5, batch 8, cosine),
cost = regret area of the adaptation curve in training examples. **P4 passes** (diagonal 0.0 vs
off-diagonal 2307.5). Pooled seed SD **67.2** over 21 replicate pairs — ≈3% of a typical cost, so
the axiom tests have real power (minimum detectable asymmetry 0.161 × cost scale).

Directed cost d(src → dst), examples:

| src ↓ / dst → | cococap | refcoco | textvqa | vqav2 | okvqa |
|---|---|---|---|---|---|
| **cococap** | 0.0 | 4000.0† | 2083.8 | 3338.5 | 1440.2 |
| **refcoco** | 829.5 | 0.0 | 955.7 | 690.6 | 715.7 |
| **textvqa** | 2257.1 | 4000.0† | 0.0 | 3665.8 | 2236.3 |
| **vqav2** | 1751.5 | 500.0 | 3587.9 | 0.0 | 2500.0 |
| **okvqa** | 2044.1 | 4000.0† | 2987.9 | 3613.6 | 0.0 |

† censored (criterion not reached inside the budget) — a lower bound, entering only through triples
whose verdict cannot flip.

**Symmetry fails robustly. 8 of 10 pairs are confirmed asymmetric** (p = 1e-4), mean symmetry index
**0.598**. The extremes are enormous: d(cococap→refcoco) ≥ 4000 vs d(refcoco→cococap) = **829.5**
(index 1.313); d(refcoco→okvqa) = 715.7 vs d(okvqa→refcoco) ≥ 4000 (index 1.393). The two
near-symmetric pairs are the two most similar tasks (cococap↔textvqa index 0.080, textvqa↔vqav2
0.021 — neither confirmed). **Asymmetry survives the anchor scoping** (p = 1e-4 on the three
anchor-valid tasks alone), so it is the arm's safe claim: *retargeting cost is directional, and the
direction is not a small effect.*

**The triangle reading is NOT safe, and its own gate is what says so.** The full matrix returns
`non-geometric` (p = 1e-4) on 3 confirmed violations, and the largest is a large apparent shortcut:

> d(vqav2→textvqa) = 3587.9 direct, but 500.0 + 955.7 = 1455.7 **via refcoco** — excess 2132.2,
> lower95 1917.7.

**All three confirmed violations route through `refcoco` as the intermediate**, and `refcoco` is
exactly the destination whose **anchor-validity gate FAILED** (nll_ref = 7.644 against a best
off-diagonal start of 5.986). The roster's only refcoco checkpoint is a **segmentation** fine-tune
whose output space differs from the detection target the task binding produces, so its NLL is not a
valid criterion for that column — which makes reaching the criterion *from anywhere* artificially
cheap and manufactures exactly this shortcut. Restricted to the three anchor-valid destinations the
triangle test returns **VOID-underpowered** (p = 1.0, minimum detectable violation 1.815 × scale).
And per amendment A3a the full-matrix verdict is in any case **gauge-dependent**: the log gauge
disagrees.

So the registered practical leg (A3d — a confirmed triangle violation *is* a measured
intermediate-task compute saving) **is not banked**. The one candidate shortcut is an artifact of an
invalid anchor. Recording it as a win would have been the easiest mistake available in this program,
and the gate that prevented it was written before the matrix existed.

**Verdict: quasi-metric at minimum** — symmetry robustly violated, triangle not adjudicated.

### 9. The confirmatory family

BH over the frozen `F-theory` family (m = 4, no VOIDs): **rejects** `H_metric_symmetry`
(p = 1e-4), `H_metric_triangle` (p = 1e-4, scoped as above), `H_wall_gradient_ratio` (p = 1e-3);
**does not reject** `H_mirror_v2` (p = 0.430).

---

## The four theory legs

| leg | verdict |
|---|---|
| **H_types-converge** | **not supported** — and the instrument, not the hypothesis, is what the evidence indicts (Result 1) |
| **H_metric** | **quasi-metric at minimum**: symmetry robustly violated (8/10 pairs, survives anchor scoping); the triangle is not adjudicated — its violations route through an anchor-invalid column and the verdict is gauge-dependent (Result 8) |
| **H_architecture-wall** | **KILLED**. `H_repelled` instead: 8.7× gradient in, 0.31× displacement. A structured control shows the top-k eigenspace of the same operator is equally gradient-rich and equally stiff yet moves **34× more**, so neither gradient availability nor curvature explains the avoidance (Result 3) |
| **H_mirror-v2** | **not supported** (Result 6) |

Three of the four legs return a verdict and none of them is the geometric picture in its clean
form. The theory is not left standing as stated: the type inventory could not be measured, the cost
space is at best a quasi-metric, and the untouched core's wall is **optimizational, not
architectural**. The one leg with a positive, well-controlled result is `H_repelled`: the boundary around the
untouched core is **optimizational, not architectural**, and — after the structured control — it is
not explained by the gradient not being there, nor by the subspace being stiff. That is the half of
the director's intuition ("the metric is set by parameterization + optimizer") that survived
contact with measurement, and it now points at a specific, unexplained asymmetry between two
subspaces of one operator rather than at a story I had already told myself.

## What we don't know

- Whether a readout exists that is both capability-valid and single-component-resolving on a 3B VLM.
  Result 1 says the two natural candidates are in tension; it does not say the tension is necessary.
- Whether the LM-internal type structure (ARI 0.571, stability 1.000) is real. It was produced by a
  readout that failed validity, so it is a lead, not a result.
- **Why** the core is avoided. The structured control removed the two explanations I had (gradient
  availability, curvature) without supplying a third. This is the program's sharpest open question
  and it is now well-posed: two subspaces of the same operator, matched on gradient energy and on
  curvature, differing 34× in realised displacement.
- Arm X's capability interpretation, for the reason stated in its scope note.

## Self-audit (substituting for the mandated different-model critic)

Four attacks were run against my own strongest claims. Two landed and forced retractions.

| attack | outcome |
|---|---|
| Was the A5 construct-validity failure caused by my own target defect? | **LANDED.** ρ −0.238 → +0.413, projector NLL −1.78 → +2.12, secondary ARI 0.571 → 0.000. Two claims retracted (Result 1). |
| Is Arm B's 8.7× gradient enrichment just "aligned beats Haar-random"? | **LANDED.** The top-k structured control is equally gradient-rich and equally stiff yet moves 34× more. The stiffness mechanism is retracted (Result 3). |
| Does Arm X's compatibility survive the target correction? | **Survived.** Structure holds, `nan` normalisers roughly halve; numbers updated to the corrected run. |
| Is the confirmed triangle shortcut real? | **Killed by its own gate.** All 3 violations route through the anchor-invalid `refcoco` column; the practical leg is not banked (Result 8). |

Three further weaknesses I could not remove, stated rather than hidden: Arm D's matched-random
control is n=6 (1 of 6 random sets did clear the threshold); Arm M's frozen recipe *degrades*
zero-headroom models, which is visible on the diagonal and is why the degenerate cells are defined
to cost 0; and the whole program's dense readout has positive-but-unestablished rank agreement with
the capability battery, which scopes Arms X and D as well as T.

## Deviations from the spec, stated plainly

1. Nine pre-freeze amendments (all authored before any data, in the amendment ledger). Four change
   what the program can conclude: A1 (P1 had no scoring key), A2 (Arm A's commutator was zero by
   construction), A3 (M's gauge/noise/censoring), A5+A9 (readout and one-shell units).
2. The **different-model critic pass** mandated by spec §9-10 and the house rules was **not run**: a
   standing session instruction forbids dispatching subagents unless the user requests it. The
   self-audit above substitutes for it. This is a **real weakening** of a mandatory house rule — a
   self-audit shares the blind spots of the work it audits, and the two defects it did catch were
   found by re-measurement, not by reasoning. Recorded here rather than smoothed over; the critic
   pass remains outstanding.
4. Item-manifest convention: **Arm M, the re-run MDE and the re-run Arm X use corrected targets**;
   **Arms A, D and G were measured with the defective manifest** and were not re-run, because every
   contrast they compute is a difference between two configurations on identical items (A: a
   commutator of two readout vectors; D: a ranking of four candidates that all carry the same
   prefix; G: a difference of two models' NLL on the same items), so a constant tokenisation offset
   does not enter their estimands. That reasoning is an argument, not a measurement, and is offered
   as such. No cross-arm numerical comparison is drawn between the two conventions.
5. The full T screen (≈10 GPU-h) did not run — frozen rule, §3. Total spend ≈45 GPU-h of 500.
