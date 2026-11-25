# CORE-PROVENANCE — result

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **Status: ANSWERED — `H_inherited`.** Resolved by a composition of two independent executions,
> per the director's reconciliation note (`2026-08-04_core_provenance_reconciliation.md`). The
> addendum was executed twice in two worktrees; the repo carries **one** record for the question.
>
> | leg | authoritative execution | verdict |
> |---|---|---|
> | **C6c** correspondence | **this worktree** — 36/36, overlap 0.9109 vs null 0.0325 | PASSES |
> | **C6a** install-in-core | both executions, independently | **CENSUS-ONLY** — base-matrix control vetoed the band |
> | **C6b** load-bearing | **ERLANGEN** (`results/erlangen_c6b2`) | **the core is load-bearing in `gemma-2b`** |
> | joint | — | **`H_inherited`**, resting on the C6b causal leg **alone** |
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

### CP-2. C6a — CENSUS-ONLY. The base-matrix control vetoed a result that looked decisive.

*Source: `results/coreprov_c6ac`, 36/36 matrices, 26/26 units.*

| k | median-of-ratios | ratio-of-medians | install below band | **BASE below band** |
|---|---|---|---|---|
| 8 | **0.1774** | 0.1776 | 36/36 | **36/36** |
| 32 | 0.3599 | 0.3599 | 36/36 | **36/36** |
| 128 | 0.4914 | 0.4916 | 36/36 | 33/36 |

The install write appears to avoid the core overwhelmingly. **PG1's own weight matrices avoid it
just as much.** The band does not discriminate, so no verdict is read from it (§3). The mechanism is
plain in hindsight: the core is the **bottom**-k eigenvector subspace — low-σ directions — and any
matrix with energy concentrated in its top singular directions puts little energy there. *"Little
energy in the core" is a generic property of structured matrices.*

**Without the mandated base-matrix control this would have shipped as `INHERITED-leg SUPPORTED` at
0.1774, 36/36.** It is the fifth unfailable null this lineage has caught.

*This does not touch TESSERA Result 3.* Arm S's null is a **matched-rotation** null — it rotates each
unit's actual spectrum, holding spectral structure fixed and randomising only orientation, which is
exactly the control C6a's band lacked.

### CP-3. C6b — the core IS load-bearing in `gemma-2b`. (ERLANGEN execution; this worktree's attempt is superseded.)

*Source: `results/erlangen_c6b2/out/erlangen_c6b.json`, verified directly from S3.*

| arm | base ppl | core ablation | matched-random | ratio |
|---|---|---|---|---|
| **PG1 positive control** | **22.222** (anchor ≈ 22.4) | +13.360 | +0.263 | **50.88×** |
| **`gemma-2b`** | 11.790 | **+4.509** | +0.086 | **52.58×** |

`instrument_valid: true` · `gemma1_arm_sane: true` · `gemma1_load_bearing: true`. The positive control
recovers the known-LIVE band at 50.9×, which is what licenses reading the test arm at all.

**This worktree's C6b attempt is `VOID-INSTRUMENT-SUPERSEDED`, not an open leg.** Two defects, both
mine: no BOS on the windows (base ppl **51.8**, the same pathology ERLANGEN measured at **45.8**
pre-fix, with the identical random-ablation-improves signature), and the PG1 positive-control arm was
described in the artifact but never wired into the pipeline — `load_lm` was defined and only ever
called with `"gemma2b"`. Its honest self-VOID was correct; the valid execution elsewhere resolves the
question.

*A correction to that VOID diagnosis, from the note:* I compared the 51.8 baseline to "~13.7 the repo
records" — conflating two objects. **13.7 is `gemma-2b`'s own text ppl** (ERLANGEN's corrected base is
11.79, the same ballpark); **22.4 is PG1's blank-image anchor.** The baseline was wrong, but not for
the reason I gave.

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
| 2 | C6a install in-core energy vs band | below (inherited-leg) / at-above (settled) | install 36/36 below band **and BASE 36/36 below it too** | **CENSUS-ONLY** — contributes nothing |
| 3 | C6b base-LM ablation vs matched-random | load-bearing / not | +4.509 vs +0.086 (52.58×); PG1 control valid at 50.88× | **LOAD-BEARING** (ERLANGEN) |
| 4 | joint verdict | `H_inherited` / `H_settled` / `H_ill-posed` / split | C6c passes · C6a census-only · C6b load-bearing | **`H_inherited`** — on the causal leg alone |

## 5. Scope this does not fix

The core-universality ladder (spec §4). Result 3 rests on **26 children of one checkpoint, 24 of them
plausibly one Google recipe** — *unanimous within one family*, not universal. This addendum funds
**rung 2 only**. Rung 1 (house-trained PG1 full-FTs, ≈free, *verify unit type first — adapters are
trivially avoidant*) and rung 3 (house-made Gemma-2 full-FTs, CPU-only) remain listed and unfunded;
rung 4 is priced only after 1–3 hold. **Rung 1's low cost is not a reason to fold it in silently: it
is a separate claim and needs its own registration.**
