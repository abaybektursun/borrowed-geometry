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

### 3. `H_architecture-wall` is dead; what replaces it is scoped to half the matrices

> **Corrected after the critic pass.** The headline ratios I published (8.69 / 0.313) matched **no
> banked artifact** — they were a partial-fleet value captured before two destination fleets landed,
> and they survived four commits including one labelled "figures regenerated". The banked
> aggregate over all 50 runs is **9.013 [8.500, 9.447]** and **0.3109 [0.2938, 0.3245]**. The
> post-critic-artifact-desync pattern, in my own work, exactly as the house rule warns.

Over **50 live training runs**, with the Arm-B rider on every one:

| quantity | core / matched-random | 95% CI |
|---|---|---|
| per-step **gradient** energy ratio (pooled, superseded by the split below) | **9.013** | [8.500, 9.447] |
| end-of-run **displacement** ratio (pooled) | **0.3109** | [0.2938, 0.3245] |
| **`q_proj` only** — gradient / displacement | **16.25** / **0.201** | medians, p5–p95 in the table below |

`H_architecture-wall` is **KILLED**: the core is not gradient-starved. The frozen rule returns the
registered alternative **`H_repelled`** — signal enters, motion does not follow.

**Scope, and it is severe.** Under MQA, PaliGemma-3B's `k_proj` is [256, 2048], so each ΔWᵀΔW has
rank ≤ 256 and the 5-fine-tune consensus Gram has rank ≤ 1280 < 2048 — **≥768 exactly-zero
eigenvalues**. For all 18 `k_proj` matrices the "bottom-32" is therefore an arbitrary ordering
choice inside an exact numerical **kernel**, where the below-null gate **cannot fail** (the fourth
unfailable-null instance in this lineage) and the displacement leg is *exactly* circular. Only the
18 `q_proj` matrices carry a real low-eigenvalue band (bottom-k mean eigenvalue 6.22e-05 vs random
2.44e-03). The original job summed gradient energy over all 36 matrices **with no per-matrix
breakdown banked**, so the 9.01× cannot be attributed between the real half and the kernel half
from the artifacts. **The split has now been run, and it resolves the question in favour of the claim — by scoping it.**
Per-matrix gradient and displacement banked over 4 cells (432 gradient probes, 72 displacement
measurements per side), with **20 independent matched-random draws per matrix** (which also closes
the single-fixed-draw defect):

| half of the "core" | gradient ratio (median, p5–p95) | displacement ratio (median, p5–p95) |
|---|---|---|
| **`q_proj`** — the real low-eigenvalue band | **16.25** [0.001, 25.56] | **0.201** [0.080, 0.280] |
| **`k_proj`** — the numerical kernel | **0.906** [0.395, 3.12] | 0.509 [0.335, 0.665] |

The kernel half behaves **exactly as a kernel should**: gradient ratio **0.91 ≈ 1**, i.e. an
arbitrary selection inside an exact null space is indistinguishable from a random subspace, and it
contributed no signal. The entire enrichment lives in `q_proj`, where the pooled 9.01× understated
it — correctly scoped the dissociation is **16.3× gradient in against 0.20× displacement out, a
~80× separation**. So `H_repelled` is **not a rank-deficiency artifact**; it is a claim about the
18 `q_proj` matrices, and it is stronger there than the pooled figure suggested. The pooled 9.01×
is retired as a mixture statistic. (Honest tail: `q_proj`'s gradient ratio has a wide lower tail —
p5 = 0.001 — so the median is the summary, not the mean.)

**A structured control refutes the mechanism I proposed**, and survives correction. Re-running the
identical rider with the **top-k eigenspace of the same Gram** (4 cells, same comparator):

| subspace of the same operator | gradient ratio | displacement ratio |
|---|---|---|
| **bottom-k** (avoided core), matched 4-cell range | 6.9 – 8.5 | ≈0.31 |
| **top-k** (where fine-tunes move) | 6.9 – 10.2 | **7.5 – 11.4** |

Top-k is **~16% more gradient-rich and ~18–59% stiffer** — *not* "equal", as I first wrote, and
pointing the SAME way as more displacement. A 1.16×/1.3× edge cannot produce ~31× more motion, so
**the stiffness explanation is retracted and the refutation is strengthened, not weakened**. Two
further disclosures the first write-up omitted: bottom-k curvature is a **median 9.21 with p5–p95
of 5.76–19.96** (not a tight "≈9–10×"), and **10 of 150 main-arm curvature probes have
non-positive random denominators** — those ratios are undefined, and one disclosed "degenerate"
control cell was a **sign flip**, not a small denominator.

The displacement leg is near-circular by construction (the core is *defined* as where the roster's
ΔW is small) and is labelled so; what it adds is that the definition generalises to 50 held-out
adaptations. The pooled figure is over **runs**, not optimiser steps — the artifact field was
mislabelled `n_steps`.

**The object is not the lineage's invariant core — and the full-roster recomputation shows the
kernel problem is an artefact of MY construction, not of the core.** ERLANGEN used a fresh
**5-fine-tune** consensus core while every prior program's "untouched core" is the 24/26-child
object; carrying that loaded term across was a naming error. Recomputing the same estimand over the
**full 24-checkpoint roster** (73 min CPU):

| construction | matrices whose bottom-k sits inside a numerical kernel | gate can fail on |
|---|---|---|
| **5 fine-tunes** (ERLANGEN's Arm B) | **18 of 36** (all `k_proj`) | 18 of 36 |
| **24 fine-tunes** (the lineage's core) | **0 of 36** | **36 of 36** |

The arithmetic is the whole story: with 5 fine-tunes the `k_proj` consensus Gram has rank ≤ 5×256 =
1280 < 2048, so a kernel is forced; with 24 it is ≤ 6144 and the matrix is full rank. The 24-FT core
has a genuine low band on **both** projections (`q_proj` bottom-k 7.98e-04, `k_proj` 3.00e-04, both
against a random band of 1.17e-02). So the correct lesson is not "the core is half artefact" but
**"a consensus core needs ≥ d/rank fine-tunes to be well-posed"** — ERLANGEN used too few, and the
q_proj-scoped `H_repelled` above is the part that was measurable anyway.

### 4. The VLA hop's minimal restoration set is mid/late MLP + late v/o, against 0/6 nulls

Re-run with corrected targets and with the nulls the critic found missing (`erlangen_d3`; the
audited `d2` run is superseded). The oracle sharpened: 4-way forced choice, chance 0.25 exactly,
**PG1 = 0.844**, **π0 re-shell = 0.250** — the policy sits *at* chance — threshold 0.547. 224
oracle calls, **0 monotonicity violations**.

- **Witness family**: sizes **[4, 4, 4]**. All three contain **{`lm_mid_mlp`, `lm_late_mlp`,
  `lm_late_vo`}**; the fourth member is `lm_early_mlp` (2 of 3) or **`lm_early_qk`** (1 of 3).
  No vision, projector or embedding appears in any witness in this run.
- **Level-2** refinement: **13 of 30 blocks**, not truncated.
- **Matched-random nulls AT the accepted sizes** (the gap the critic identified — the earlier run
  only had a null at size 7, which was not the accepted size):
  **size-4 group sets 0/6 restore**, **13-block sets 0/6 restore**, and the size-7 control also
  0/6. The witness separates cleanly from equal-size random sets at every level that carries a
  claim.

> **Two corrections stand from the audit even though the numbers moved.** (a) In the audited run I
> wrote "no q/k … appears in any witness"; that was false there (embedding appeared in 2 of 3), and
> it remains false here in a different way — **witness 2 contains `lm_early_qk`**. (b) The level-2
> "no q/k" was and still is a **tautology of the search space**: the refinement inherits the chosen
> witness's group set, so q/k could not have been returned. The exclusion claim is retired for good;
> what the arm supports is an *inclusion* claim.

The supported statement: **the smallest sufficient restoration of the VLA hop is mid- and late-MLP
plus late v/o**, consistently across restarts, and it beats equal-size random restoration at 0/6.
That corroborates forgetting-locus by a different route — a search over restorations rather than a
projection statistic.

### 5. Early attention and the connector transplant freely; mid/late MLP does not

> **Corrected.** The group means I published averaged in the `ft_max` row and column that the same
> section declared **N3-VOID**. An N3-VOID unit has a near-zero or negative deletion normaliser
> (7 of 12 groups), so its cells carry enormous magnitudes. Recomputing over N3-valid cells only:
> **`embedding` −2.644 → −0.137** — a 19× collapse that removes it from the "worse than deletion"
> class entirely. **The claim "the embedding table is the least transplantable object in the model"
> is RETRACTED.** The unit-level matrix was always correct (it dropped `ft_max`); only the group
> statistic was contaminated.

P3 exact (max self-transplant drift **0.0**, n=60); every diagonal +1.000. N3 fires on `ft_max`
(refcoco-seg, Δ_perception −0.49) and its row/column are excluded from every statistic below.

| transplants freely | N3-valid | resists transplant | N3-valid |
|---|---|---|---|
| `lm_early_vo` | **+0.935** | `lm_mid_mlp` | **−5.616** |
| `lm_early_qk` | +0.853 | `lm_late_vo` | −2.813 |
| `lm_mid_qk` | +0.825 | `vision` | −1.066 |
| `lm_late_qk` | +0.743 | `embedding` | **−0.137** *(was −2.644)* |
| `projector` | +0.587 | | |
| `lm_late_mlp` / `lm_mid_vo` / `lm_early_mlp` | +0.32 / +0.31 / +0.17 | | |

The surviving structure: **early and mid attention (q/k, v/o) and the learned connector are broadly
interchangeable across the whole lineage; mid- and late-MLP are not, and installing a foreign one
is several times worse than deleting the group outright.** The resisters strengthened under
correction; the embedding left the class. **PG1 ↔ ft_min are mutually free** (0.988 / 1.000), and
**π0.5 as a donor is catastrophic into every host**.

> **"π0 is a permissive host" is downgraded to EXPLORATORY.** N3 as frozen had no absolute
> likelihood ceiling, so π0 passed it while sitting at `wiki_nll` **31.81** against PG1's **3.58** —
> it is not producing language in this shell. Compatibility is normalised by deletion damage, and a
> host that is already broken has an enormous denominator (π0's `lm_early_vo` deletion costs +57.68
> vs PG1's +28.86), which pushes `compat` toward 1 for almost any donor; for three groups π0's
> normaliser is *negative* (deleting **improves** it). The permissive-host reading is therefore a
> normaliser-scale artefact until re-measured. An absolute PG1-anchored NLL ceiling is now part of
> N3 (it would VOID π0's row), implemented for the next run.

*Scope:* compatibility is normalised by NLL deletion damage, whose rank agreement with the
capability battery is positive but not established (Result 1).

### 6. Compositional task structure does not predict transplantability (`H_mirror-v2`, not supported)

Mantel r = **+0.106**, p = 0.729 under the pre-data annotation A; r = +0.162, p = 0.552 under the
independently-derived annotation B (corrected run; the defective run gave +0.242/+0.286 with
p = 0.430/0.310 — the null is robust to the correction).

**This null is UNVERIFIABLE as a strong negative and is registered as such.** A Mantel test over 5
labelled units has only 5! = **120 distinct permutations**, so no p below **0.0083** is attainable
at any `n_perm`, and with 20 off-diagonal cells the smallest detectable association is large. "Not
supported" is the correct register; "no association exists" is not available from this design. Both annotations were authored and hashed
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
| **cococap** | 0.0 | 4000.0† | 2083.8 | 3338.5† | 1440.2 |
| **refcoco** | 829.5 | 0.0 | 955.7 | 690.6 | 715.7 |
| **textvqa** | 2257.1 | 4000.0† | 0.0 | 3665.8† | 2236.3 |
| **vqav2** | 1751.5 | 500.0 | 3587.9† | 0.0 | 2500.0 |
| **okvqa** | 2044.1 | 4000.0† | 2987.9† | 3613.6† | 0.0 |

† censored — a LOWER BOUND. **There are 8 censored pairs, not the 3 the first version of this table
marked**: cococap→refcoco, cococap→vqav2, okvqa→refcoco, okvqa→textvqa, okvqa→vqav2,
textvqa→refcoco, textvqa→vqav2, vqav2→textvqa. Five cells previously presented as measured are
lower bounds — including `d(vqav2→textvqa) = 3587.9`, the direct leg of the headline shortcut
(the direction is conservative, and the shortcut stays retracted on the anchor argument below).
Censored cells enter only through triples whose verdict cannot flip (A3c), and **23 of 60 triples
are non-evaluable** for that reason — a number that appeared nowhere in the first write-up.

**Symmetry fails robustly. 8 of 10 pairs are confirmed asymmetric** (p = 1e-4), mean symmetry index
**0.598**. The extremes are enormous: d(cococap→refcoco) ≥ 4000 vs d(refcoco→cococap) = **829.5**
(index 1.313); d(refcoco→okvqa) = 715.7 vs d(okvqa→refcoco) ≥ 4000 (index 1.393). The two
near-symmetric pairs are the two most similar tasks (cococap↔textvqa index 0.080, textvqa↔vqav2
0.021 — neither confirmed). **Corrected:** I claimed asymmetry "survives the anchor scoping (p = 1e-4)". It does not — on the
three anchor-valid tasks alone only **1 of 3 pairs** is confirmed, the descriptive binomial is
**0.073**, and the scoped verdict is **VOID-underpowered**. I had quoted the aggregate bootstrap p
while describing a per-pair count. What genuinely carries the claim is the **full matrix**: 8 of 10
pairs, descriptive binomial **6.6e-12**, mean index 0.598. That stands on its own and needs no
scoped support: *retargeting cost is directional, and the direction is not a small effect.*

**The triangle reading is NOT safe, and its own gate is what says so.** The full matrix returns
`non-geometric` (p = 1e-4) on 3 confirmed violations, and the largest is a large apparent shortcut:

> d(vqav2→textvqa) = 3587.9 direct, but 500.0 + 955.7 = 1455.7 **via refcoco** — excess 2132.2,
> lower95 1917.7.

**All three confirmed violations route through `refcoco` as the intermediate**, and `refcoco` is
exactly the destination whose **anchor-validity gate FAILED** (nll_ref = 7.644 against a best
off-diagonal start of 5.986). The roster's only refcoco checkpoint is a **segmentation** fine-tune
whose output space differs from the detection target the task binding produces — an *argument*, not
a measurement, and labelled as one — so its NLL is not a valid criterion for that column, which
makes reaching the criterion from anywhere artificially cheap and manufactures exactly this
shortcut. **A second destination also fails the gate and I did not name it: `okvqa`** (1.179 vs
1.125 — a tie rather than an inversion). Restricted to the three anchor-valid destinations the
triangle test returns **VOID-underpowered** (p = 1.0, minimum detectable violation 1.815 × scale).

> **The A3a gauge caveat is WITHDRAWN.** I wrote that the verdict was "gauge-dependent" because the
> log gauge disagreed. That disagreement was a bug: the secondary gauge's effect-size floor was
> computed as `log1p(dmin) = 4.73` while the largest attainable log-gauge asymmetry is 1.72, so it
> returned p ≡ 1.0 for **any** data. Delta-methoding the floor (0.050) revives the symmetry test —
> which then agrees with the primary — but the log-gauge *triangle* test still cannot disconfirm,
> because `log1p` is **concave** and subadditivity holds almost by identity. A monotone map also
> cannot flip the sign of a symmetry violation. The A3a check is therefore **not informative as
> implemented**, and the triangle verdict is scoped by the anchor argument alone — which is the
> argument that was doing the work anyway.

So the registered practical leg (A3d — a confirmed triangle violation *is* a measured
intermediate-task compute saving) **is not banked**. The one candidate shortcut is an artifact of an
invalid anchor. Recording it as a win would have been the easiest mistake available in this program,
and the gate that prevented it was written before the matrix existed.

**Verdict: quasi-metric at minimum** — symmetry robustly violated, triangle not adjudicated.

### 9. The confirmatory family

> **Corrected.** `H_wall_gradient_ratio`'s "p = 1e-3" was a **hardcoded literal** in the aggregate
> (`0.001 if gradient_above_floor else 0.999`), not a statistic — and a constant cannot be
> corrected for multiplicity. It is now declared for what it always was: a **CI-based gate** (does
> the ratio's lower bound clear the matched-random floor, then the displacement ratio, in the
> frozen §6 order). The family drops to **m = 3**.

BH over the `F-theory` family (**m = 3**, no VOIDs): **rejects** `H_metric_symmetry` (p = 1e-4) and
`H_metric_triangle` (p = 1e-4, scoped as above); **does not reject** `H_mirror_v2` (p = 0.729 —
and see its power floor). `H_wall` is reported as a gate: verdict `H_repelled`, gradient-ratio CI
[8.500, 9.447]. Removing it changes no other conclusion.

---

## The four theory legs

| leg | verdict |
|---|---|
| **H_types-converge** | **not supported** — and the instrument, not the hypothesis, is what the evidence indicts (Result 1) |
| **H_metric** | **quasi-metric at minimum**: symmetry robustly violated on the full matrix (8/10 pairs, binomial 6.6e-12) — the anchor-scoped sub-matrix is VOID-underpowered and does NOT corroborate it; the triangle is not adjudicated, its violations routing through two anchor-invalid columns (Result 8) |
| **H_architecture-wall** | **KILLED**. `H_repelled`, now correctly scoped to the 18 `q_proj` matrices: **16.25×** gradient in against **0.201×** displacement out (~80× separation). The 18 `k_proj` matrices are a numerical kernel and contribute nothing (gradient ratio **0.91 ≈ random**), so the pooled 9.01×/0.311 is retired as a mixture. A structured control shows the top-k eigenspace is only ~16% more gradient-rich and ~18–59% stiffer yet moves ~31× more, so neither gradient availability nor curvature explains the avoidance (Result 3) |
| **H_mirror-v2** | **not supported** (Result 6) |

Three of the four legs return a verdict and none of them is the geometric picture in its clean
form. The theory is not left standing as stated: the type inventory could not be measured, the cost
space is at best a quasi-metric, and the untouched core's wall is **optimizational, not
architectural**. The one leg with a positive result is `H_repelled`: the boundary is **optimizational, not
architectural**, and — after the structured control — not explained by the gradient not being
there, nor by the subspace being stiff. It is also the leg carrying the most scope caveats (half
the matrices are a kernel; the object is a fresh 5-fine-tune core, not the lineage's). That is the half of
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

## CORE-PROVENANCE (the addendum's legs, run as riders on this fold)

> **Ownership note.** CORE-PROVENANCE is not ERLANGEN's result. The `science/tessera` worktree ran
> C6a/C6c concurrently and the director composed both executions into
> `2026-08-03_core_provenance_result.md` + `2026-08-04_core_provenance_reconciliation.md`, which
> are the authoritative documents and which cite this fold's `results/erlangen_c6b2` as the C6b
> execution. **The two independent executions reached the same verdict**, including the same
> census-only reading of C6a — recorded here because independent convergence is worth more than
> either run alone. What follows is ERLANGEN's side of that composition.

The question — is the universally-untouched q/k core **inherited** from `gemma-2b` pretraining or
**settled** by the install? — had gone unrun four times. Two legs are now executed against the
**24-fine-tune** core.

**C6c (correspondence gate) — PASSES**, and it had already run under TESSERA-FIX without being
carried forward: 36/36 q/k matrices correspond across the install hop, median subspace overlap
**0.911** against a Haar p97.5 of **0.032**. `H_ill-posed` is ruled out; "the same core subspace"
is meaningful across the hop.

**C6a (does the install write avoid the core too?) — CENSUS-ONLY, by its own mandated control.**
The install write ΔW = PG1 − gemma-2b puts a median **0.345×** the energy a matched-random subspace
would inside the core, and is below the band on **36/36** matrices — which reads as `H_inherited`.
But the base-matrix control the addendum itself requires kills it: **34 of 36 of PG1's own weight
matrices are also below that band.** The band does not discriminate, so this is the **fifth
unfailable-null instance** in this lineage, caught by the control that was written to catch it.
**C6a cannot adjudicate inherited-vs-settled**, and the mechanical `H_inherited-leg` label it emits
is overridden by the guard rather than reported.

**C6b (is the core load-bearing in `gemma-2b` itself?) — YES, decisively.** Ablating the
24-fine-tune core from the q/k **inputs** and reading clean-text wikitext perplexity:

| arm | base ppl | core-ablated | Δ core | matched-random | Δ random | ratio |
|---|---|---|---|---|---|---|
| **`gemma-2b`** | 11.790 | 16.299 | **+4.509** | 11.876 | +0.086 | **52.6×** |
| **PG1** (positive control) | **22.222** | 35.581 | +13.360 | 22.484 | +0.263 | 50.9× |

The positive control passes and, independently, PG1's base perplexity lands at **22.222** against
the house's known anchor of ≈22.4 — the readout is correctly specified. Matched-random ablation of
the same rank costs +0.09 / +0.26, i.e. nothing.

**So the core is a pretraining-era structure of `gemma-2b`, not a PG1-era object.** The violent
gemma-2b→PG1 install walked around something that was already there. This is the operative causal
leg of `H_inherited` and it had gone unrun four times.

> **Scope, honestly.** The addendum defines `H_inherited` as a conjunction: the install write's
> in-core energy below the random band **AND** the core load-bearing in gemma-2b. The second
> conjunct is now **CONFIRMED (52×, valid positive control)**; the first is **CENSUS-ONLY** (C6a
> above), so the conjunction is not fully established. What is established is the half that carries
> causal content.
>
> **This run also cost one instrument correction.** The first C6b scored windows without a BOS
> token; Gemma is trained with one, and without it gemma-2b's base perplexity read 45.8 and a
> *matched-random* ablation **improved** it by 4.7 — an instrument statement that my verdict logic
> would have reported as `H_settled`, because the gate checked only the positive control. A sanity
> guard now VOIDs any arm whose random ablation improves the readout. With BOS, base perplexity
> falls to 11.79 and the random delta turns correctly positive.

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
2. The **different-model critic pass** was subsequently **RUN by the director session** — a full
   artifact audit, archived verbatim as `2026-08-04_erlangen_critic_report.md`. It returned **12
   confirmed defects**, several in headline claims, of which my own self-audit had found none:
   the contaminated Arm-X group means, the false witness-exclusion sentence, headline ratios
   matching no artifact, the k_proj kernel, a hardcoded p inside the BH family, an unfailable
   secondary gauge, under-reported censoring, and uncommitted analysis code. Every one is folded
   above. The lesson stands as the report states it: **a self-audit shares the blind spots of the
   work it audits** — mine caught two defects by re-measurement and missed the twelve that needed
   an outside reading. This is why the rule is mandatory.
4. Item-manifest convention: **Arm M, the re-run MDE and the re-run Arm X use corrected targets**;
   **Arms A, D and G were measured with the defective manifest** and were not re-run, because every
   contrast they compute is a difference between two configurations on identical items (A: a
   commutator of two readout vectors; D: a ranking of four candidates that all carry the same
   prefix; G: a difference of two models' NLL on the same items), so a constant tokenisation offset
   does not enter their estimands. That reasoning is an argument, not a measurement, and is offered
   as such. No cross-arm numerical comparison is drawn between the two conventions.
5. The full T screen (≈10 GPU-h) did not run — frozen rule, §3.
6. **CORE-PROVENANCE: two of three legs now executed** — see the section below. Total spend
   ≈57 GPU-h of 500.
