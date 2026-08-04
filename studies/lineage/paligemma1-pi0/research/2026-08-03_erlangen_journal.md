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

---

*(appended as each arm lands)*
