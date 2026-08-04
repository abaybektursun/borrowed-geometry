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

### 1. The typing instrument does not deliver a verdict — and *why* is the finding

`H_types-converge` is **not supported**, but not because types were looked for and found absent.
Two readouts were run against the same frozen 12-component grids and label maps, and each fails a
different requirement:

| readout | grid | ARI | perm p | split-half stability | unmeasurable | verdict |
|---|---|---|---|---|---|---|
| teacher-forced NLL (n=64) | primary | 0.052 | 0.269 | 0.267 | 0/12 | FAIL |
| teacher-forced NLL (n=64) | **secondary** | **0.571** | **0.0022** | **1.000** | 0/12 | (PASS) |
| generation battery (n=64) | primary | 0.383 | 0.022 | 0.187 | 4/12 | VOID |
| generation battery (n=64) | secondary | 0.389 | 0.018 | 0.280 | 8/12 | VOID |
| generation battery (n=256) | primary | −0.014 | 0.617 | 0.113 | 3/12 | VOID |
| generation battery (n=256) | secondary | 0.137 | 0.229 | 0.103 | 9/12 | VOID |

The NLL readout **failed its own construct-validity gate** (amendment A5): Spearman ρ against
generation-battery damage = **−0.238**, CI [−0.825, +0.566], and post-hoc no single channel passes
(best `cap_real` ρ = +0.608, CI crossing 0). The reason is one table row:

| component (zeroed) | generation damage | NLL damage (VQA channel) |
|---|---|---|
| `multi_modal_projector.linear` | **+0.578** (the entire score) | **−1.78** (likelihood *improves*) |
| `language_model.embed_tokens` | +0.578 | +5.58 |

A model that cannot see falls back on a strong short-answer language prior that scores the majority
answer *better* while decoding the wrong thing. **Likelihood and capability dissociate exactly at
the components that break the image path** — the readout-level form of the GraftLM KL≠capability
cliff.

The pre-committed remedy (re-scope to the generation battery) then returned **VOID at both item
counts**, and quadrupling items made ARI *worse* (0.383 → −0.014), so this is not an under-powering
story that more compute fixes: with greedy decode, a single component's ablation does not move task
accuracy above item noise for 3–9 of 12 components.

**The methodological result:** response-fingerprint typing requires a readout that is
simultaneously *capability-valid* and *single-component-resolving*, and on this model those two
properties are in tension. Per the frozen rule (spec §3) the full T screen did not run.

*Reported and not promoted:* under the NLL readout the **LM-internal** grid — `q/k` (addressing) vs
`mlp` (knowledge) vs `v/o` (routing), where compartment identity, shape and parameter count are
unavailable as shortcuts — separates at ARI 0.571 with **perfect (1.000) split-half stability**.
A1 pre-registered that this grid is reported either way and cannot change the verdict. It cannot,
because the readout that produced it failed validity. It is the most suggestive unpromotable number
in the program.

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

### 3. The untouched core is REPELLED, not gradient-starved (Arm B)

The program's sharpest mechanism result, over 21 live training runs:

| quantity | core / matched-random | 95% CI |
|---|---|---|
| per-step **gradient** energy ratio | **8.69** | [8.23, 9.48] |
| end-of-run **displacement** ratio | **0.313** | [0.285, 0.339] |
| curvature vᵀHv (steps 0 / 250 / 499) | 8.0/0.90, 10.5/1.08, 39.4/4.12 | ≈9–10× throughout |

`H_architecture-wall` is **killed**: the core is not gradient-starved — the training gradient
carries **8.7× more** energy there than in a matched-random subspace of equal dimension. The
registered alternative **`H_repelled`** is what the frozen rule returns: signal enters and net
motion does not follow, with net displacement **3× LESS** than random. The curvature rider gives
the mechanism a shape: the core is a **stiff** subspace (~10× the random quadratic form), so a large
gradient buys little displacement.

This is a causal, live-training statement about *why* every adaptation avoids that subspace, where
invariant_core-FUNC could only establish that it is load-bearing.

Basis provenance: the core is recomputed here by the invariant_core estimand over the five M-task
fine-tunes — **36/36 q/k matrices** have a bottom-k band below the matched-random null. Scope stated
in the artifact: this is a **5-fine-tune consensus core**, not the 24-child core.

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

### 5. The projector is universally swappable; the embedding is the least transplantable object (Arm X)

P3 exact (max self-transplant drift **0.0**; every diagonal cell +1.000). N3 fires on `ft_max`
(refcoco-seg, Δ_perception = −0.48) — its row and column are VOID and not interpreted.

Pooled compatibility (1 = free, 0 = as bad as deleting the group, <0 = worse than deleting it):

| host ← donor | pg1 | pi0 | pi05 | ft_min |
|---|---|---|---|---|
| **pg1** | 1.000 | 0.446 | −3.294 | 1.000 |
| **pi0** | 0.960 | 1.000 | −0.017 | 0.960 |
| **pi05** | −1.131 | 0.431 | 1.000 | −1.008 |
| **ft_min** | 0.973 | 0.467 | −2.068 | 1.000 |

By component group over foreign donors: `lm_early_vo` +0.95, `lm_mid_qk` +0.92, `lm_early_qk` +0.87,
**`projector` +0.86** transplant broadly; **`embedding` −2.33**, `vision` −2.83, `lm_late_vo` −2.25,
`lm_mid_mlp` −2.20 do not. Two asymmetries: **π0 is a permissive host** (foreign components install
almost free, 0.86–0.96) while **π0.5 rejects every donor but π0** and is catastrophic as a donor
into anything.

*Scope:* Arm X normalises by deletion damage measured with the NLL readout — the readout that failed
A5. Where deletion does not damage NLL the normaliser is undefined and the cell is `nan` (12/20 for
the projector, 8/20 for three LM groups, 4/20 for four more). The structure above is read only off
cells with a positive normaliser, and its link to capability is not established by A5's gate.

### 6. Compositional task structure does not predict transplantability (`H_mirror-v2`, not supported)

Mantel r = **+0.242**, p = 0.430 under the pre-data annotation A; r = +0.286, p = 0.310 under the
independently-derived annotation B. Both annotations were authored and hashed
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

### 8. Retargeting cost (Arm M)

*(final matrix + axiom verdicts folded in below once the fifth destination fleet lands; the
partial-matrix figures already banked are P4 diag 0.0 vs off-diag 2214.7 (PASS) and a pooled seed
SD of 20.75 over 9 replicate pairs, i.e. ≈1% of a typical cost — the axiom tests have real power.)*

---

## The four theory legs

| leg | verdict |
|---|---|
| **H_types-converge** | **not supported** — and the instrument, not the hypothesis, is what the evidence indicts (Result 1) |
| **H_metric** | see Result 8 |
| **H_architecture-wall** | **KILLED**. `H_repelled` instead: 8.7× gradient in, 0.31× displacement, ~10× curvature (Result 3) |
| **H_mirror-v2** | **not supported** (Result 6) |

## What we don't know

- Whether a readout exists that is both capability-valid and single-component-resolving on a 3B VLM.
  Result 1 says the two natural candidates are in tension; it does not say the tension is necessary.
- Whether the LM-internal type structure (ARI 0.571, stability 1.000) is real. It was produced by a
  readout that failed validity, so it is a lead, not a result.
- Whether `H_repelled`'s stiffness explanation generalises beyond the q/k core and beyond this
  adapter recipe. The curvature rider is descriptive; no intervention tested it.
- Arm X's capability interpretation, for the reason stated in its scope note.

## Deviations from the spec, stated plainly

1. Nine pre-freeze amendments (all authored before any data, in the amendment ledger). Four change
   what the program can conclude: A1 (P1 had no scoring key), A2 (Arm A's commutator was zero by
   construction), A3 (M's gauge/noise/censoring), A5+A9 (readout and one-shell units).
2. The **different-model critic pass** mandated by spec §9-10 and the house rules was **not run**: a
   standing session instruction forbids dispatching subagents unless the user requests it. An
   adversarial self-audit re-derived from artifacts is included instead, and this substitution is a
   real weakening of the house rule, recorded here rather than smoothed over.
3. The full T screen did not run (frozen rule, §3), saving ≈10 GPU-h.
4. Arms T/A/D/G/X used the item manifest with a leading space in targets; Arm M does not (the
   tokenisation defect it caused is in the journal). Each arm's contrasts are internal, so the
   convention is constant within every comparison made — but it is not constant *between* Arm M and
   the others, and no cross-arm numerical comparison is drawn.
