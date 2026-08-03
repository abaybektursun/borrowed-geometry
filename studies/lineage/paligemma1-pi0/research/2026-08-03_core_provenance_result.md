# CORE-PROVENANCE — result

> **Status: EXECUTING.** C6c (the gate) has landed; C6a is streaming its 26 units; C6b is built and
> gated behind C6a's banked basis. Rows not yet measured say so and are never inferred from silence.
>
> Spec: `2026-08-03_core_provenance_addendum_spec.md`, frozen `core-provenance-freeze-2026-08-03`,
> sha256 `72dc62c6abe5af72511e3cd450f1f00bcacfbcc9925b74eaa753c038cf937c6a`.
> **Registered prediction: ABSTAINED** (§1) — no favorite between `H_inherited` and `H_settled`.
>
> **Not a TESSERA or FIX result.** C6 was added to the FIX spec's authoring copy after that program
> was frozen and executed; per its fork notice it was never part of it. This is a separate
> pre-registration with its own freeze.

## 1. The question

TESSERA Result 3: a q/k input subspace exists that all 26 children of `paligemma-3b-pt-224` leave
untouched, and the VLA writes enter it at 0.388× the matched-random rate. **Whose property is it?**

- **`H_inherited`** — a pretraining-era structure of `gemma-2b` that even the violent gemma-2b→PG1
  install walked around, making it a true lineage invariant.
- **`H_settled`** — created or reorganised BY the install, and sacred only to the children.
- **`H_ill-posed`** — the core basis does not survive transport across the hop, so the question does
  not have the form it appears to.

They imply different next programs: a cross-family test versus a settled-model-only claim.

## 2. Results

### CP-1. C6c — PG1 and `gemma-2b` read the same q/k input subspaces at 91%, so the question is well-posed.

*Source: `results/coreprov_c6ac`.*

| | |
|---|---|
| matrices corresponding | **36/36** |
| median overlap | **0.9109** |
| spread | 0.7535 – 0.9622 |
| Haar p97.5 | 0.0325 |

`H_ill-posed` is **not supported**: the two models' top-64 q/k right-singular subspaces overlap at
**28× the Haar null** on every matrix. **C6b is well-posed and will run.**

**This is a SUBSTITUTE statistic, and that is not a detail.** §2 asks for principal angles between
the core basis in PG1 coordinates and *"its transport to `gemma-2b` coordinates"*, but **defines no
transport map**. Between two 2048-wide residual streams of one lineage the only natural map is the
**identity on coordinate indices** — under which the comparison is a basis against itself and returns
**1.0 by construction**, a gate that passes whatever the models do. **AF-7** therefore substitutes
the non-degenerate question the gate exists to ask — *do the two models actually READ comparable
input subspaces?* — and the two rejected alternatives are banked in the artifact, including transport
by the install write's own singular vectors, rejected as circular because that is what C6a measures.
If a specific transport was intended, this reading should be discarded and the gate re-run.

**Worth keeping whichever statistic is right:** the install hop rewrites the decoder substantially
and **barely rotates the input geometry those weights read**.

### CP-2, CP-3 — C6a, C6b: NOT YET REPORTED

C6a (install-write energy in the 26-child core, with the base-matrix control and both ratio forms) is
streaming. C6b (FUNC ablation on `gemma-2b`, with the PG1 positive control) is gated behind C6a's
banked basis.

## 3. Amendments

| id | what the spec left open | resolution |
|---|---|---|
| **AF-7** | C6c's statistic is named but not fixed, and its literal reading is degenerate (see CP-1) | substitute the read-comparability test; label it a substitute; bank the rejected alternatives |
| **AF-8** | C6b says "the invcore-FUNC instrument verbatim", but that instrument runs blank-image *multimodal* forwards because PG1 is a VLM | `gemma-2b` is a plain causal LM, so the forward is text-only wikitext; the ablation, controls, sweep and verdict rule are FUNC's verbatim, and the readout is the same windowed ppl |

**A value I invented and the artifact corrected.** I set C6b's ACT threshold at 1.10. FUNC's banked
`act_live_ratio_threshold` is **2.0**, read from
`results/invcore_func/out/invariant_core_func.json`. The same read supplied the anchors the positive
control needs: PG1 at ACT mean ratio **43.97** (k=8), `dppl_unt` **+49.138** vs random **+2.063**
(23.82×), verdict LIVE.

## 4. Prediction grid (spec §6)

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | C6c gate (angles vs rotation null) | passes / `H_ill-posed` | 36/36 corresponding, median overlap 0.9109 vs Haar p97.5 0.0325 | **PASSES** — C6b well-posed |
| 2 | C6a install in-core energy vs band | below (inherited-leg) / at-above (settled) | NOT YET MEASURED | — |
| 3 | C6b base-LM ablation vs matched-random | load-bearing / not | NOT YET MEASURED | — |
| 4 | joint verdict | `H_inherited` / `H_settled` / `H_ill-posed` / split | — | — |

## 5. Scope this does not fix

The core-universality ladder (spec §4). Result 3 rests on **26 children of one checkpoint, 24 of them
plausibly one Google recipe** — *unanimous within one family*, not universal. This addendum funds
**rung 2 only**. Rung 1 (house-trained PG1 full-FTs, ≈free, *verify unit type first — adapters are
trivially avoidant*) and rung 3 (house-made Gemma-2 full-FTs, CPU-only) remain listed and unfunded;
rung 4 is priced only after 1–3 hold. **Rung 1's low cost is not a reason to fold it in silently: it
is a separate claim and needs its own registration.**
