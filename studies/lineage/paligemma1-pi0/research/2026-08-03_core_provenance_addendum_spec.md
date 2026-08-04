# CORE-PROVENANCE — addendum pre-registration: is the untouched core inherited or settled?

> **Why this exists as an addendum.** This test was added to the director's copy of
> `2026-08-03_tessera_followup_fix_spec.md` (as "C6") AFTER the executor's copy was taken — the two
> copies forked across worktrees and the executed/frozen spec never contained it. This is the
> **third** time the question has gone unrun (TESSERA scoped the core to the 26 children; the FIX
> executed a stale spec). Recorded plainly; the fork-prevention rule is §5.
> **The question (the matrix's sharpest open cell):** the q/k input subspace that all 26 children of
> PG1 avoid — is it (a) **inherited**: a pretraining-era structure of `gemma-2b` that even the
> violent gemma-2b→PG1 install walked around, making it a true lineage invariant; or (b)
> **settled**: created/reorganized BY the install and only sacred to the children? These imply
> different theories of why writes avoid it and different next programs (cross-family test vs
> settled-model-only claim).

## 0. Status & provenance

- **Type:** mini pre-registration (one arm, three legs). NOT YET FROZEN. Freeze: tag
  `core-provenance-freeze-<date>` + sha256 + UTC on `science/tessera`; **freeze step MUST
  sha-compare this file against the director-session copy** (§5 rule) before any data.
- **Parents (verdicts only):** TESSERA Result 3 + FIX C3 (26-child core, avoidance ratio 0.3883,
  banked bases in `tessera_s_full2`/`tessera_derived`) · invcore-FUNC (the ablation instrument +
  ppl anchor, verbatim) · FIX C4 (**hop writes are spectrally FLATTER than FT writes** — the
  flatness confound bounds overlap comparisons; note §2-C6a why it cuts the safe way here) ·
  FIX C2 (N4-style positive-control discipline).
- Baseline discipline, firewall, quotas: per the executed FIX spec §0. Base-matrix control on any
  band statistic.

## 1. Hypotheses (each can lose)

| id | hypothesis | killed by |
|---|---|---|
| **H_inherited** | the install write's energy in the core sits BELOW the matched-random band (the install avoids it too) AND the core is load-bearing in `gemma-2b` (ablation ppl ≫ matched-random, FUNC-style) | install in-core energy at/above the random band, or base-LM ablation ≈ matched-random |
| **H_settled** | the install WROTE into the core (energy ≥ random band); the core is a child-era object | install energy below the band |
| **H_ill-posed** | the core basis does not survive transport across the install hop (correspondence gate fails) | principal angles under transport beat the rotation null (gate passes) |

H_inherited and H_settled are exhaustive given the gate passes; the registered prediction is
**abstained** (both parents' evidence is consistent with either; no favorite).

## 2. The three legs (est. ≤ 3 GPU-h + CPU total)

- **C6a — install-write-onto-core projection (CPU, banked weights).** Energy fraction of
  ΔW_install = PG1 − gemma-2b inside the 26-child core, per q/k matrix (36), vs the Frobenius-
  matched random band + **base-matrix control**. Flatness note (FIX C4): a spectrally flat write
  puts ≈ k/d of its energy in ANY fixed k-subspace — i.e. flatness pushes the ratio TOWARD 1
  (random), so flatness cannot manufacture avoidance; a below-band reading is conservative
  against this confound. Report per-matrix ratios (median-of-ratios AND ratio-of-medians).
- **C6b — base-LM load-bearing test (1 GPU forward job).** Ablate the (transported) core basis
  from `gemma-2b`'s q/k inputs, text-only wikitext ppl, vs matched-random + bottom-σ controls —
  the invcore-FUNC instrument verbatim, text-shell. Positive control: the same job on PG1 must
  reproduce the banked FUNC effect (recompute, digit-anchored) else instrument VOID.
- **C6c — correspondence gate (CPU, runs FIRST).** Principal angles between the core basis in PG1
  coordinates and its transport to `gemma-2b` coordinates vs the matched-rotation null; fail →
  C6b is VOID (H_ill-posed) and only C6a reports (C6a needs no transport — it projects the
  install write expressed in PG1 coordinates onto the core in the same coordinates).

## 3. Frozen rules

Verdict = the §1 table applied mechanically; every band two-sided with its FAILURE named
(band that base matrices also fail → census-only, no verdict). BH not needed (m=2 confirmatory:
the C6a band test, the C6b effect test; C6c is a gate). Report magnitudes with CIs; flags last.

## 4. Census riders (listed, priced, not funded here)

Rung 1 of the core-universality ladder: house-trained PG1 fine-tunes (SAV family, banked) IF
full-FT — verify unit type first; adapters are trivially avoidant. Rung 3: consensus over
house-made Gemma-2 full-FT writes (deletion/RMU/recovery, banked), n≈3–5, CPU. Rung 4 (external
family) priced only after rungs 1–3.

## 5. The fork-prevention rule (adopted as standing MAP governance, this doc is its record)

1. **One spec, one blessed copy.** A spec's authoritative copy lives in the WORKTREE THAT WILL
   EXECUTE IT; director-session amendments are made there or explicitly synced; the freeze step
   sha-compares executor copy vs director copy and HALTS on mismatch.
2. **One question, one execution owner** (clause 3, adopted 2026-08-04 — the fork rule stopped
   divergent *copies*, this incident showed it does not stop divergent *executions*). When a spec or
   addendum is dispatched, its registry/MAP row gains a **`claimed-by`** marker (worktree + date). A
   second executor encountering the claim **verifies-and-cross-references instead of re-running** —
   the duplicate C6 execution cost a full GPU cycle and produced two contradictory C6b verdicts that
   a human had to adjudicate. *What the system got right:* neither executor smoothed the conflict
   over — one caught the BOS trap and fixed it, the other hit it, could not adjudicate, and VOIDed
   loudly rather than shipping the opposite answer.
3. **Coverage enumeration at freeze** (the rule promised on 2026-08-03 and not written until now):
   every probe family in a spec must enumerate its coverage against the full UNITS table — every
   unit and every hop marked measured / impossible / VOID-expected / pending — so an under-scoped
   probe (core × install, three times now) renders as a visible `pending` cell at freeze instead
   of silently not existing.

## 6. Prediction grid

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | C6c gate (angles vs rotation null) | passes / H_ill-posed | | |
| 2 | C6a install in-core energy vs band | below (inherited-leg) / at-above (settled) | | |
| 3 | C6b base-LM ablation vs matched-random | load-bearing / not | | |
| 4 | joint verdict | H_inherited / H_settled / H_ill-posed / split (2 vs 3 disagree — reported as-is) | | |
