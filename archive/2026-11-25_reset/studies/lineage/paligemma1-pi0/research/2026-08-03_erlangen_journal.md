# ERLANGEN — execution journal (live, appended at every milestone)

Spec `2026-08-03_erlangen_program_spec.md` · amendments `2026-08-03_erlangen_amendments.md`
Worktree `../ntm-frozen-gemma-erlangen`, branch `science/erlangen`.

---

## 2026-08-03 — §0 governance

Executor worktree created from `main` (47a299b). **Sha-compare PASS**: the executor copy of the
spec and the director copy are byte-identical,
`03b20cc06e6ca29ce040560f85caabd3c5ddeb9ca3bfb12df441b8fb75d82489`. The C6-incident rule (one
spec, one blessed copy, freeze HALTS on mismatch) is satisfied at the start rather than asserted at
the end. Amendment ledger sha `2375fc82e525c9f0…`, annotation sha `be220e99f29b969a`.

## 2026-08-03 — pre-freeze amendments (9)

Nine defects found before any data. The four that change what the program can conclude:

1. **A1 — P1 had no scoring key.** The gate that can kill the whole typing paradigm named no
   component→type map, no statistic and no threshold; it would have been adjudicated after seeing
   the dendrogram. Frozen: a 12-component grid with in-program provenance for every label, ARI of a
   3-cluster Ward partition on **magnitude-normalized** fingerprints, 10k label permutations, a
   split-half stability leg, and a VOID branch for components under the repeat-measurement noise
   floor. A harder LM-internal secondary grid (addressing vs knowledge vs routing, where
   compartment identity is unavailable as a shortcut) runs beside it and is reported either way.
2. **A2 — Arm A's commutator was zero by construction.** Weight-space edits on disjoint matrices
   produce the same state-dict in either order, so ‖b(i∘j) − b(j∘i)‖ ≡ 0 and P2's positive control
   could not fire. Arm A is now built on state-dependent **activation-space** interventions whose
   (Q, h̄) are harvested under whatever is already installed; a **re-harvest null** was added as the
   saturation guard, without which the positive control still could not fail.
3. **A3 — Arm M's axiom tests.** Gauge-dependence of the triangle inequality is now scoped in the
   verdict wording; the noise band carries a pooled **seed-variance** term (item-only would bias the
   test toward killing H_metric); censored cells enter only through triples whose verdict cannot
   flip; and every confirmed violation banks its realised shortcut saving — a triangle violation
   *is* an intermediate-task compute saving, which is the arm's only route to the practical leg.
4. **A5/A9 — the instrument.** The fingerprint readout is teacher-forced NLL on the battery's own
   items (the generation battery floors on exactly the units of interest, and 4·10⁴ decode
   evaluations do not fit the budget), gated on rank agreement with the generation battery; and all
   five units are measured through ONE PG1 shell so a fingerprint dimension means the same thing
   everywhere and cross-unit transfer is defined at all.

## 2026-08-03 — offline gate: 35/35, two real defects caught before any GPU minute

`python -m infra.pg.tests.test_erlangen_core` — every §6 decision replayed on a planted event, and
for every gate the event that must make it FAIL:

- **Defect 1 (statistical).** The axiom tests were counting confirmed violations against a
  binomial null. With 5 tasks there are 10 unordered pairs, so a single asymmetry — however large —
  tops out at p = 0.22 and **could never reach significance**. Worse, triples share edges, so the
  independence the binomial assumes is false. Replaced with the spec's own "vs bootstrap null",
  built on the **metric closure** (the largest triangle-satisfying matrix ≤ D, i.e. the axiom
  holding as tightly as possible) and resampling **edges**, which carries the dependence for free.
  A power gate was added on top: a "geometric" verdict whose minimum detectable violation exceeds
  the cost scale is **VOID-underpowered**, not a negative result.
- **Defect 2 (implementation).** `ddmin` mishandled its chunk indices and only ever tested
  complements; the planted-witness replay caught it. Now both ddmin phases run and the planted
  3-element witness is recovered exactly, with truncation reported rather than presented as
  minimality.

Two test-construction errors of my own were also instructive and are recorded in the tests: a
violation of size ε means the direct edge exceeds the **shortest** two-hop path by ε (not the path
through an arbitrary node), and a *pure* quasi-metric needs a path-additive potential (inflating
individual directed edges breaks symmetry AND the triangle at once).

## 2026-08-03 — Gate-0 (CPU)

First run failed at the *fallback* dataset probe (`lmms-lab/GQA` requires a config name) even
though the first-choice 5th task had already resolved. Fixed to walk the frozen fallback order
lazily and stop at the first that resolves — so an unreachable later fallback can never block a
working earlier one, and the choice still cannot be made after seeing data.

Second run: ledger **19/19** surfaces verified, 10 repo shas pinned, item manifest hashed, and all
five M-task datasets bind. Frozen M tasks: `cococap, refcoco, textvqa, vqav2, okvqa`.

Split reality (recorded because it changes the design): `lmms-lab/VQAv2` exposes no train split and
`lmms-lab/OK-VQA` has only `val2014`, so three of five tasks take train and eval from **disjoint
deterministic slices** of one split — the convention `COCO_TASK` already carries.

## 2026-08-03 — GPU smoke: the readout instrument works

First smoke died in the `noise` intervention: the seeded draw is generated on CPU while the target
weight lives on the GPU, and the Frobenius-matching scale crossed as a 0-dim CUDA tensor. Fixed to
cross as a Python float.

Before it died it reported the number that matters most: on the PG1 unit the forward-validity gate
passes with `wiki_nll = 3.4139` and **Δ_perception = +1.6721** — the gray-image control is far
harder than the real image, so the perception channel is alive and the teacher-forced NLL readout
has real dynamic range. That is the A5 instrument working.

## 2026-08-03 — Arm B prerequisite: the consensus core replicates on this population

`erlangen_basis` (CPU, 18.5 min): the invariant_core estimand recomputed over the five M-task
fine-tunes. **36/36 q/k matrices** have a bottom-k band BELOW the matched-random null. Scope stated
in the artifact and carried into every downstream claim: this is a **5-fine-tune consensus core**,
not the 24-child core — the same estimand over a smaller, explicitly named population.

## 2026-08-03 — MDE: P1 FAIL, and the instrument gate that caught why

> ⚠️ **PARTLY SUPERSEDED by the 2026-08-04 self-audit at the end of this journal.** The numbers in
> this entry were measured with a leading-space target defect. The dissociation story and the
> secondary-grid PASS are **RETRACTED**; the corrected run gives ρ = +0.413 and secondary ARI 0.000.
> The entry is kept unedited because a journal is a record of what was believed when.

Two verdicts landed together, and the ORDER they are read in matters.

**A5 construct validity FAILED.** ρ = −0.238, CI [−0.825, +0.566]. Post-hoc, no individual channel
passes either (best: `cap_real` ρ = +0.608 with CI crossing 0). The reason is a finding in its own
right, visible in one row of the table:

| component | generation damage | teacher-forced NLL damage (vqa channel) |
|---|---|---|
| `multi_modal_projector.linear` | **+0.578** (the entire score) | **−1.78** (NLL *improves*) |
| `language_model.embed_tokens` | +0.578 | +5.58 |

Zeroing the projector destroys generation and *improves* likelihood, because a model that cannot
see falls back on a strong short-answer language prior that scores the majority answer well while
decoding the wrong thing. **Likelihood and capability dissociate exactly at the components that
break the image path** — the readout-level form of the GraftLM KL≠capability lesson, and precisely
what a construct-validity gate exists to catch.

**P1 primary FAILED** (ARI 0.052, p = 0.27, stability 0.267). **P1 secondary PASSED** — ARI 0.571,
p = 0.0022, split-half stability **1.000** — on the harder LM-internal grid where compartment
identity is unavailable as a shortcut (q/k `addressing` vs mlp `knowledge` vs v/o `routing`).

The frozen rule makes the primary grid the gate, so the MDE verdict is **FAIL** and it stands; the
secondary result is reported beside it exactly as A1 pre-registered ("reported either way, cannot
change the P1 verdict"). The honest diagnosis of the primary failure is that my `interface` class
lumped four very different objects (projector, embedding, and two vision blocks) whose response
patterns do not cohere — a defect in the label map I froze, not evidence about types. That reading
does not rescue the verdict and is not allowed to.

Because the science gate was measured with an instrument that failed its own validity check, the
pre-committed A5 branch runs: **the MDE re-scoped to the generation battery**, same grids, same
labels, same rule, only the readout axis changed.

Also banked: the in-line P3 identity control is **exactly 0.0 across all 16 components** (the swap
is bit-exact), and π0.5's re-shell forward is valid with Δ_perception = +1.28 — the policy re-shell
does carry a live perception channel under a dense readout even though LACUNA found it at floor on
generation.

A measured architectural identity worth recording: zeroing `q_proj` and `k_proj` at the same layer
gives **bit-identical** behaviour (either zero sends the attention logits to 0 → uniform attention),
as does zeroing `gate_proj` vs `down_proj` (either sends the MLP output to 0). Different weights,
identical function — the Erlangen premise showing up as a measurement artefact of the `zero`
intervention rather than as a discovery.

## 2026-08-03 — Arm D: the VLA hop's restoration set is MLP + v/o at every depth

Oracle range is clean: 4-way forced-choice VQA, chance 0.25, **PG1 = 0.734**, **π0 re-shell = 0.281**,
threshold 0.492. 231 oracle calls.

- **Level-1 witness family** over the 12 component groups: sizes **[7, 7, 5]** — non-unique, as
  predicted (row 18). Core intersection = {`lm_early_mlp`, `lm_mid_mlp`, `lm_late_mlp`, `lm_late_vo`}.
- **Level-2** refinement of the smallest witness to layer granularity: **16 blocks**, not truncated —
  `lm_*_mlp` at L2,3,4,6,8,9,10,13,15,16,17 and `lm_*_vo` at L6,9,13,16,17.
- **No q/k, no vision, no projector, no embedding appears in any witness.**
- **Matched-random control:** equal-size random sets restore **1 of 6** times (accuracies 0.359,
  0.312, 0.281, **0.547**, 0.375, 0.359) — the witness is not unique, and one random draw did clear
  the threshold, so the control is reported with its small n rather than as a clean separation.
- **Monotonicity violations: 0** — delta-debugging's assumption held on this object, which is not
  guaranteed and is why it was audited.

This corroborates forgetting-locus (the forgetting bulk sits in the COMPLEMENT of q/k) by a
completely different route — a search over restorations rather than a projection statistic — and it
lines up with the secondary P1 grid separating exactly those three compartments.

A design error of mine cost one run: level 2 first tried to refine the *intersection* of the three
level-1 witnesses, and an intersection of witnesses is generally not itself a witness (it scored
0.469 against the 0.492 threshold and tripped ddmin's precondition). Fixed to refine the smallest
actual witness, with a non-reproducing witness recorded as a result rather than raised.

## 2026-08-03 — Arm G: the engine works and nothing structured compresses a real hop

**P6 PASSES** — the planted rank-8 + interface edit is recovered at **rank 1** (ε = 0.0068 ≤ 0.05),
so the engine is valid. On every real hop (`install`, `pi0`, `pi05`, `ft_max`, `ft_min`) **no
structured program meets ε = 0.05**: π0.5 at sparse-0.1 still sits at ε = 34.9, π0 at rank-16 at
ε = 2.57. Consistent with W1 (full-rank, depth-uniform ΔW) and W15 (out-of-span).

The search loop enumerated {rank, sparse, gain} but not the grammar's `dense` fallback, which left
the compression ratio undefined rather than the correct 1.0 ("the typed grammar buys nothing
here"). Dense's cost and fidelity are analytic, so the aggregate completes it from banked numbers
and reports an ε-sweep beside the frozen ε — no re-run, no rule change.

## 2026-08-03 — Arm A: architecture order IS visible in the commutators (P2 PASS)

The arm the A2 amendment rescued from being identically zero returns a clean positive:

| quantity | value |
|---|---|
| median layer-ordered commutator | **0.1016** |
| Null-1 exact-commutation floor (p97.5) | 0.0381 |
| Null-2 re-harvest median (saturation ceiling) | 0.0214 |
| flow-sign fraction | **0.901** |
| directed dependency edges / mutual / undefined | 24 / 0 / 0 |

The positive sits 2.7× above the exact floor; **the re-harvest null is BELOW the positive**, so
re-harvesting parameters does not by itself manufacture non-commutation — the guard that made P2
able to fail did not fire. 90% of layer-ordered pairs carry the information-flow sign. Every
cross-locus edge runs shallow→deep (L0→L9, L2→L6, L2→L15, L4→L6, L4→L15…); the only same-locus
edges run topk/rand → botk, i.e. removing the dominant subspace absorbs removing the low-σ one.
252 ordered commutators over the full K=24 grid.

## 2026-08-03 — the A5 re-scope: the typing instrument does not deliver a verdict

> ⚠️ The NLL rows of the table below carry the same target defect; see the 2026-08-04 self-audit.
> The generation rows are unaffected (they never used my targets).

The generation-battery re-scope was run twice, at n = 64 and then at n = 256 items (the VOID
branch means "the instrument cannot see the grid", and the remedy for that is precision, not a new
rule):

| readout | grid | ARI | perm p | stability | unmeasurable | verdict |
|---|---|---|---|---|---|---|
| NLL (n=64) | primary | 0.052 | 0.269 | 0.267 | 0/12 | FAIL |
| NLL (n=64) | secondary | **0.571** | **0.0022** | **1.000** | 0/12 | PASS |
| generation (n=64) | primary | 0.383 | 0.022 | 0.187 | 4/12 | VOID |
| generation (n=64) | secondary | 0.389 | 0.018 | 0.280 | 8/12 | VOID |
| generation (n=256) | primary | **−0.014** | 0.617 | 0.113 | 3/12 | VOID |
| generation (n=256) | secondary | 0.137 | 0.229 | 0.103 | 9/12 | VOID |

Quadrupling the items made the generation ARI **worse**, not better, so this is not an
under-powering story that more compute fixes. The two readouts disagree, and each fails a
different requirement:

- the **NLL** readout has resolution but fails construct validity — it dissociates from capability
  exactly at the components that break the image path;
- the **generation** readout is the capability-valid one but cannot resolve a single component's
  ablation above item noise for 3–9 of 12 components, even at 256 items.

Neither delivers a PASS under the frozen rule, so **H_types-converge is not supported** and, per
spec §3, the full T screen does not run (≈10 GPU-h not spent). The finding is sharper than "types
don't converge": *response-fingerprint typing needs a readout that is simultaneously
capability-valid and single-component-resolving, and on this model those two properties are in
tension.* That is a general statement about the method, and it is what §1.3's "typing instrument
VOID" branch exists to record.

The one positive inside it stays labelled as what it is: under the NLL readout the **LM-internal**
grid (q/k vs mlp vs v/o) separates at ARI 0.571 with **perfect split-half stability**, on the
harder grid where compartment identity is unavailable as a shortcut. It cannot be promoted to a
verdict, because the readout that produced it failed its own validity gate.

## 2026-08-03 — Arm X: the projector is swappable, the embedding is not

> ⚠️ Measured with the defective targets; re-run as `erlangen_x2`. Superseded numbers below.

P3 exact (max self-transplant drift **0.0**); every diagonal cell reads **+1.000**.

N3 fires on one unit: `ft_max` (refcoco-seg) has Δ_perception = **−0.48** — gray images are EASIER
than real — so its row and column FAIL forward validity and are not interpreted.

Pooled compatibility (1 = the transplant costs the host nothing, 0 = as bad as deleting the group,
<0 = worse than deleting it):

|host ← donor| pg1 | pi0 | pi05 | ft_max | ft_min |
|---|---|---|---|---|---|
| **pg1** | 1.000 | 0.446 | **−3.294** | 0.976 | 1.000 |
| **pi0** | 0.960 | 1.000 | −0.017 | 0.860 | 0.960 |
| **pi05** | −1.131 | 0.431 | 1.000 | −0.983 | −1.008 |
| **ft_min** | 0.973 | 0.467 | −2.068 | 0.978 | 1.000 |

Two asymmetries stand out. **π0 is a permissive host** — foreign components install into it almost
free (0.86–0.96) — while **π0.5 rejects every donor except π0** and is itself catastrophic as a
donor into anything (−1.0 to −8.4). And **PG1 ↔ ft_min are mutually near-free** (0.97–1.00).

By component group, over foreign donors: `lm_early_vo` +0.95, `lm_mid_qk` +0.92, `lm_early_qk`
+0.87, `projector` +0.86 transplant broadly; `vision` −2.83, `embedding` −2.33, `lm_late_vo` −2.25,
`lm_mid_mlp` −2.20 do not. The projector/embedding split is the sharpest single result in the arm:
**the learned connector is interchangeable across the whole lineage while the embedding table is
the least transplantable object in the model.**

**Scope, stated up front:** Arm X's compatibility is normalised by deletion damage measured with
the NLL readout — the same readout whose construct validity failed in the MDE. Where deleting a
group does not damage NLL at all the normaliser is undefined and the cell is `nan` (12/20 for the
projector, 8/20 for three LM groups, 4/20 for four more). The compatibility *structure* above is
read only off the cells with a positive normaliser, and its link to capability is not established
by A5's gate.

**H_mirror-v2: not supported.** Mantel r = +0.242 (p = 0.430) under annotation A and r = +0.286
(p = 0.310) under the independent annotation B. Compositional task structure does not predict
transplant compatibility — the registered prediction (row 10), and the second annotation agrees.

## 2026-08-03 — Arm M: two instrument defects found and fixed before any matrix

1. **Adapters were built on CPU.** `attach_adapters` creates fresh `nn.Parameter`s while the shell
   is already on the GPU; the first adapter matmul died on the device mismatch. Moved before the
   optimiser is constructed.
2. **A leading space in every target.** I prepended `" "` to each target string, but the
   processor's `suffix=` path builds `…prefix \n suffix`, so `" yes"` tokenises differently from
   the `"yes"` a PaliGemma fine-tune actually emits. That mis-tokenisation punishes a
   **sharply-fitted** model much more than a loose one — which is how the first run produced a
   criterion anchor WORSE than its own starting points (ft-vqav2 read 5.20 on VQAv2 while
   ft-cococap read 4.11). Fixed to pass `target_fn` verbatim, as `battery_tasks.collate` does;
   textvqa's anchor then reads a healthy 0.4436. An **anchor-validity gate** now makes an inverted
   anchor observable rather than something to be inferred from a strange matrix.
3. **The diagonal is degenerate by construction.** d(A→A) starts at its own anchor, so headroom is
   exactly 0 and s = 0/0; the generic path scored that as no progress and returned the full budget,
   which would have inverted P4. The aggregate completes it to cost 0 from the cell's own
   `degenerate_headroom` flag, which was written before any matrix existed.

---

*(appended as each arm lands)*

## 2026-08-04 — self-audit: two of my own claims retracted

Before writing the closeout I attacked the two strongest things I had said. Both attacks were
cheap and both landed.

**Attack 1 — was the A5 construct-validity failure my own bug?** The fingerprint battery carried
the same leading-space target defect Arm M had already been caught by. Re-ran the MDE with targets
passed verbatim:

| quantity | defective targets | corrected targets |
|---|---|---|
| A5 construct validity ρ | −0.238 | **+0.413** |
| projector NLL damage (VQA channel) | −1.78 (likelihood *improves*) | **+2.12** (expected sign) |
| P1 secondary ARI / stability | 0.571 / 1.000 | **0.000 / 0.368** |
| P1 primary ARI | 0.052 | −0.090 |

Two claims **RETRACTED**: (a) "likelihood and capability dissociate exactly at the components that
break the image path" — with correct targets the projector damages likelihood as it should, and my
mechanism story was an artefact; (b) the LM-internal type structure at ARI 0.571 with perfect
split-half stability — it goes to zero. The A5 gate still does not pass (ρ = 0.413, CI crossing 0),
so the re-scope branch was right, but for a weaker reason than I gave. The corrected picture is
simpler and less flattering: **no readout recovers the known types.**

This is the process working as intended, and the defect was mine, in code I wrote, found by a test
I chose to run against my own favourite result.

**Attack 2 — is Arm B's 8.7× gradient enrichment just "aligned beats Haar-random"?** The null is an
unstructured random subspace, so the result as stated shows the core is activation-ALIGNED, not
that it is special among aligned subspaces. Added the TOP-k eigenspace of the same consensus Gram
as a structured control and ran it through the identical Arm-B rider.

**Consequence for Arm X:** its compatibility metric is normalised by deletion damage measured with
the same defective targets, and the projector — one of its headline rows — is exactly the component
whose NLL behaviour flipped. Re-running Arm X with corrected targets rather than reporting the old
numbers.

## 2026-08-04 — the mandatory critic pass ran, and it found twelve defects my self-audit missed

The director dispatched the different-model critic I had recorded as outstanding. It performed a
full artifact audit (S3 under `AWS_PROFILE=fuelos`, every number recomputed from banked files) and
returned **12 confirmed defects**, archived verbatim as `2026-08-04_erlangen_critic_report.md`.

**Cleared:** amendment ordering to the second (all nine amendments precede all data by 2m16s,
hashes verified, director copy byte-identical); Arm A entirely — every number matches and its
saturation guard could have fired and didn't; the tokenization fix and both of my mid-program
retractions; the mirror-v2 annotation freeze.

**The defects that changed what the documents say**, all now folded:

| # | defect | fold |
|---|---|---|
| 1 | `embedding` −2.64 was produced by the N3-VOID row the section itself declared excluded | recomputed over N3-valid cells: **−0.137**; the "least transplantable object" claim RETRACTED |
| 2 | "no q/k, no vision, no projector, no embedding in any witness" is false | embedding is in 2 of 3 witnesses; level-2's "no q/k" was a **tautology of the search space** |
| 3 | Arm B's 8.69/0.313 match no artifact — a partial-fleet value that survived four commits | **9.013 [8.500, 9.447] / 0.3109 [0.2938, 0.3245]** everywhere |
| 4 | half the "core" is a numerical kernel (MQA ⇒ k_proj rank ≤ 256), where the gate cannot fail | scope stated; per-matrix banking + q/k split running |
| 5 | `H_wall`'s BH p-value was a hardcoded literal | declared a CI gate; family **m = 3** |
| 6 | the log gauge was unfailable (floor `log1p(dmin)`=4.73 vs max 1.72) | delta-methoded; still uninformative for the triangle (log1p is concave) ⇒ **caveat withdrawn** |
| 7 | "asymmetry survives anchor scoping" selected the favourable statistic | scoped verdict is **VOID-underpowered**; the full matrix carries the claim alone |
| 8 | the final aggregate/figures ran from **uncommitted** code reading superseded arms | committed; repointed to `d2`/`agg2`; §9's stale p = 0.430 → 0.729 |
| 9 | 8 censored pairs reported as 3; 23 non-evaluable triples unmentioned; okvqa's anchor failure unnamed | all three reported |
| 10 | N3 has no absolute ceiling, so π0 "passes" at wiki_nll 31.81 vs PG1's 3.58 | permissive-host downgraded to **exploratory**; PG1-anchored ceiling added |
| 11 | "equally gradient-rich and equally stiff" — the equalities are ~16%/~30% | wording fixed; **the refutation strengthens** (a 1.16× edge cannot buy ~31× motion) |
| 12/13/14 | one fixed null draw shared by 50 runs; no Arm-D null at the accepted sizes; mirror-v2's null has p ≥ 1/120 | 20-draw resampling + both nulls running; power floor stated |

**What this says about my process.** My own self-audit found two defects — both by
**re-measurement** (re-running with corrected targets, running a structured control), neither by
reading. Every one of the twelve above was available to a careful reading of my own artifacts, and
I found none of them. Re-measurement catches what you thought to re-measure; an outside reading
catches what you did not think about. The house rule that the critic pass is mandatory before DONE
is not bureaucracy, and I recorded its absence as a deviation while believing the self-audit was a
reasonable substitute. It was not.

The three riders the report identified as decisive are running: the per-matrix q_proj/k_proj split
(which decides whether `H_repelled` is a scoped finding or a rank-deficiency artifact), Arm-D nulls
at the accepted sizes, and CORE-PROVENANCE — whose correspondence gate C6c turns out to have run
under TESSERA-FIX and **PASSED** (36/36, median overlap 0.911 vs Haar 0.032), with C6a and C6b
never executed. A full-roster (24-checkpoint) core recomputation runs alongside, because ERLANGEN's
Arm B used a fresh 5-fine-tune core while carrying the lineage's loaded name for it.

## 2026-08-04 — the fold's riders: what the three control runs decided

**(c) The decisive q/k split — `H_repelled` SURVIVES, correctly scoped.** 432 gradient probes and
72 displacement measurements per side, 20 independent null draws per matrix (which also closes the
single-fixed-draw defect):

| half | gradient ratio (median) | displacement ratio (median) |
|---|---|---|
| `q_proj` — real low-eigenvalue band | **16.25** | **0.201** |
| `k_proj` — MQA numerical kernel | **0.906** ≈ random | 0.509 |

The kernel half behaves exactly as a kernel must — indistinguishable from a random subspace — and
contributed nothing. All the enrichment is in `q_proj`, where the pooled 9.01× *understated* it:
scoped correctly the dissociation is **16.3× in against 0.20× out, ~80×**. The pooled figure is
retired as a mixture statistic.

**The kernel problem was mine, not the core's.** Recomputing the same estimand over the **full
24-checkpoint roster**: **0 of 36** matrices have their bottom-k inside a kernel and the gate can
fail on **36/36** — because 24×256 = 6144 > 2048 while 5×256 = 1280 < 2048. The rule worth keeping:
**a consensus core needs ≥ d/rank fine-tunes to be well-posed.** ERLANGEN used five.

**CORE-PROVENANCE — the four-times-unrun question is answered.** C6c had already passed under
TESSERA-FIX (36/36 correspond, overlap 0.911 vs Haar 0.032) and was never carried forward. C6a is
**CENSUS-ONLY**: the install write sits below the matched-random band on 36/36 matrices, but **34 of
36 of PG1's own matrices are also below it** — the fifth unfailable null in this lineage, killed by
the base-matrix control the addendum itself mandated. **C6b is decisive: the core is INHERITED** —
ablating it from `gemma-2b`'s q/k inputs costs **+4.509** wikitext ppl against **+0.086** for
matched-random (**52.6×**), with a valid PG1 positive control (50.9×) whose base perplexity lands at
**22.222** against the house anchor ≈22.4.

**And it cost one more instrument correction of my own.** The first C6b scored windows without a
BOS token. Gemma is trained with one; without it gemma-2b's base perplexity read 45.8 and a
**matched-random** ablation *improved* it by 4.7. My verdict logic gated only on the positive
control, so it would have reported **`H_settled`** off an arm that was mis-specified — the wrong
answer to the question, from a gate that could not see the anomaly. A sanity guard now VOIDs any arm
whose random ablation improves the readout. That is the third time in this program that a gate I
wrote could not fail in the direction that mattered.
