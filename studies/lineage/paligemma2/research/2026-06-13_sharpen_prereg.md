# SHARP — two post-program sharpeners: the rank gate + the π0 asymptote (pre-registration)

> **Status: PREREG. Both analysis plans frozen BEFORE any new cell is read; freeze tag
> `sharpen-prereg` after the critic note.** Provenance: 2026-06-13, worktree
> `../ntm-frozen-gemma-sharpen`, branch `sharpen/rank-gate-pi0-asymptote`, base
> `main@5f5aa40` (program sealed, PRs #69/#71/#72/#73 merged). Operator directive
> 2026-06-12: "protect claims already made" — (1) tighten the W17 rank gate bracket,
> (2) pressure-test SAV-A's consumed-to-floor at a larger data radius.
> Confirmation-half read ledger (disclosed): these are reads #3 (W17 family) and #3
> (SAV family) of the respective sealed halves, each under a NEW frozen plan — the
> two-stage discipline is per-prereg; serial re-reads are listed, never hidden.

## SHARP-1 — tighten the rank gate (W17 extension)

**Claim protected.** W17 DISCOVERY: "recovery appeared at no rank below 512 at the
frozen recipe" — an 8×-wide bracket (64, 512]. New ranks r ∈ {128, 256} close it to 2×.

**Units.** 6 NEW cells: decoder=pg, arm=cap, r ∈ {128, 256}, n = 16,000, seeds
{1337, 1338, 1339}, eval-split=confirmation, W17 FROZEN recipe B (lr 5e-6 × 1 ep ×
batch 8 × warmup 0.03 × α=r), `w17_cell` verbatim (REUSED, merged main; recipe assert
in-job). Anchors (cited by pointer, NOT re-read): r512 cap@16k conf S_seed_mean =
0.6455 (BH-sig, W17 sealed); r64 dead = DISCOVERY-grade (bucket grid).

**Frozen tests (m = 2, BH q = 0.05).** Per rank: T_r = P(S(r, 16k, conf) ≥ 0.5),
one-sided, items+seeds bootstrap (shared-index `_boot_draws`, seed-resample child rng —
the W18 `cross_test` pattern; 2,000 draws, seed 1337). Fit qualifier per rank (reported,
not a test): mean last-epoch train CE ≤ 0.8 (the W17 fit-form amendment).

**Mechanical bracket emission:**
- both BH-sig → gate ∈ (64, 128] *(lower edge DISCOVERY-grade by the r64 anchor)*
- r256 only → gate ∈ (128, 256]
- neither → gate ∈ (256, 512] *(upper edge confirmation-grade by the r512 anchor)*
- r128 sig but r256 not → **MONOTONICITY HALT** (harness-indicted; no bracket).

**Scope.** Own-scale only. The GraftLM data-free graft cliff is a DESCRIPTIVE pointer
for the discussion — no cross-system arithmetic (§3.6 firewall). Budget ≈ 3 GPU-h.

## SHARP-2 — the π0 asymptote at 4× radius (SAV-A extension)

**Claim protected.** SAV-A: "consumed-to-floor" scoped to a 16k radius; π0 left raw S
rising 0.052 → 0.090 → 0.149 (1k/4k/16k conf, seed means). Terminal vs slower-not-
terminal are different conclusions; test at n = 64,000 (pool allows: 99,833 deduped;
in-aggregate assert n_examples == 64,000 per cell).

**Units.** 6 NEW cells: checkpoint ∈ {pi0, random(seed 1337)}, r = 512, n = 64,000,
seeds {1337, 1338, 1339}, eval-split=confirmation, SAV FROZEN recipe E (lr 1e-5 × 3 ep
× batch 8 × micro-batch 2 × α=r), `sav_cell` verbatim (REUSED; recipe assert in-job).
REUSED sealed arrays (re-read disclosed): π0 + random 16k×3-seed conf cells (T_trend).

**Frozen tests (m = 2, BH q = 0.05; items+seeds bootstrap, 2,000 draws, seed 1337).**
- T_sav64 = P(savings(64k) > 0), savings = paired (S_pi0 − S_rand) at 64k (same-index
  denominator discipline as SAV; den ≤ 0 draws dropped + counted, ≥50% gate).
- T_trend = P(S_pi0(64k) − S_pi0(16k) > 0), paired vs the sealed 16k arrays.

**Mechanical verdict map:**
- **SLOWER-NOT-TERMINAL** iff BOTH sig — savings exist and grow with radius; the
  SAV-A headline's consumed-to-floor qualifier is RE-SCOPED (re-priced, not destroyed)
  for radius ≥ 64k; descriptive log-linear n_half extrapolation from {4k, 16k, 64k}.
- **LEAK-ONLY (consumed STANDS)** iff T_trend sig but T_sav64 not — S rises with data
  but is indistinguishable from scratch-training at matched n.
- **STATIC-SAVINGS (ambiguous)** iff T_sav64 sig but T_trend not — small latent
  remnant, not growing; consumed-to-floor keeps its 16k phrasing, remnant noted.
- **TERMINAL-CONFIRMED** iff neither sig AND S_pi0(64k) seed-mean point < 0.25 —
  the asymptote read; power note mandatory (a true 10×-slower world predicts
  savings(64k) ≈ +0.15–0.25, well above the ±0.06-wide 16k CIs; a true terminal
  world predicts ≈ +0.05 ns).
- Neither sig AND point ≥ 0.25 → **INDETERMINATE** (drift without significance).

**Budget.** 6 × 64k×3-ep cells ≈ 4.3 h each ≈ **26 GPU-h** (operator's ~12 GPU-h
estimate predates the recipe-E 3-epoch cost; disclosed here, not silently cut to
fewer seeds). Total SHARP ≈ 29 GPU-h.

## Execution plan + instrument provenance

4 pipelines (exact 32-vCPU G-quota fit): P0 = SHARP-1's 6 cells (one g6e.2xlarge);
P1–P3 = one {pi0, random} 64k pair per seed. New code: `infra/pg/sharpen.py` (pure
verdict/stat helpers) + `infra/aws_pg/jobs/sharp_unblind.py` (ONE read, both blocks)
+ weight-free tests. Cells run UNMODIFIED `w17_cell` / `sav_cell` (frozen instruments;
SHAs in cell rows). Controls: `w17_controls_a3` / `sav_controls_a2` S3 paths verbatim.
Verdict-bearing runs g6e-pinned (cross-arch determinism, W17 critic).

## Critic note (single-pass, scope-matched)

1. [verified] `w17_cell`/`sav_cell` accept the exact arg tuples above; recipe asserts
   will fire on any drift. 2. [verified] pool ≥ 64k post-dedup (99,833). 3. [noted]
SHARP-1 r64 lower edge stays DISCOVERY-grade — bracket grades are labeled per edge.
4. [noted] SHARP-2 TERMINAL branch is an accept-the-null read at stated power, not an
equivalence test — phrasing pre-committed above. 5. [folded] monotonicity HALT branch
added (was missing in draft). 6. [verified] items+seeds machinery: `_boot_draws` +
child-rng seed picks reproduce W18's banked values bit-identically on that data — the
same code path is reused unmodified.

---

## AMENDMENT 2026-06-13 (post-freeze, post-merge) — SHARP-1 α DEFECT, twice-corrected

> This section was itself revised once: a first draft mis-diagnosed the convention as
> "fixed α=512" and launched a re-run at that convention. An external review (relayed by
> the operator) caught the mis-diagnosis; re-verified from artifacts; the wrong-convention
> run was killed mid-flight with 0 science cells consumed. The corrected diagnosis +
> re-run below supersede it. Documented in full because the error is instructive.

**The defect (verified from artifacts).** Adapter scale is `α/r` (`relearn.py:121`
`self.scale = a_scale / r`). The frozen recipe — W17 result §"Recipe (ONE, all
arms/cells) … α=r" (line 82) and SHARP-1 prereg line 20 — is **α=r ⇒ scale 1 at every
rank** (a clean ladder where only dimension varies). SHARP-1's manifest omitted
`--alpha`, so `w17_cell`'s default `--alpha = 2·rank` (line 116; the recipe assert does
NOT check alpha) ran **both cells at scale 2**: r128→α256, r256→α512. **Neither SHARP-1
cell was at the recipe.** (My first amendment wrongly called r256@α512 "clean" — α512 at
r256 is scale 2, double the recipe.)

**Second finding (from the same audit).** W17's *own* rank-ladder discovery cells (r8,
r64) ran at **fixed α=512 ⇒ scale {64, 8}** (verified: `/tmp/w17_cells` r64→α512→scale8,
r8→α512→scale64), deviating from its α=r recipe. So W17's "no recovery below r512" was
**also scale-confounded** — r64 was dead at scale 8, not scale 1. The only clean
scale-1/α=r point W17 owns is r512 (S=0.6455). The sub-512 rank-gate question has
therefore **never** been answered at a single consistent scale.

**Blast radius (bounded).** Core program verdicts (W16/W17/W18/SAV-A/SAV-B) untouched —
SHARP-1 is a post-program refinement of one DISCOVERY-grade constant, never load-bearing.
W18's "deeper-than-engineered" rides the data axis (375 vs ~10⁴ examples), not the rank
gap. **SHARP-2 verified clean** (α=512=r ⇒ scale 1, matching SAV-A recipe E; paired items
identical; n=64000 exact) — π0 SLOWER-NOT-TERMINAL stands.

**Corrected plan (frozen here, pre-rerun).** Re-run the rank ladder at **α=r (scale 1)**
— the frozen recipe — on the **confirmation half**, 3 seeds, ranks {64, 128, 256} via
`w17_cell` with explicit per-rank `--alpha {64,128,256}`. Anchor: r512 conf S=0.6455
(W17 sealed, α=r/scale-1, the one clean point — pointer). This is the FIRST clean
constant-scale rank ladder for this question. Frozen rule: per-rank P(S≥0.5), items+seeds
bootstrap, m=3 BH q=0.05; bracket = (highest dead rank, lowest recovering rank]. The
`sharp1_refix` unblind asserts scale==1 (α==rank) per cell — a guard against repeating the
defect. Budget ≈ 4.5 GPU-h. Tag `sharpfix-prereg`.

**Why α=r, not fixed-α:** scale 1 at every rank is the only convention where the ladder
isolates rank from scaling. Fixed-α gives scale {8,4,2} across {r64,r128,r256} — a
monotonic confound in the worst direction (low rank gets MORE scaling, so a low-rank
"recovery" could be the scale). The earlier fixed-α=512 plan reproduced W17's confound
instead of removing it; α=r removes it and matches both frozen preregs.

**Honest status until this lands:** at one consistent scale we have only W17's clean
(64, 512] (r512 recovers, scale 1). "Gate ~128" exists only at scale 2 (the defective
SHARP-1 cells). The sub-512 tightening is **PENDING** this α=r ladder.
