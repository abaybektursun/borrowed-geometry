# SHARP — rank gate + π0 asymptote: result (single read, frozen rules)

> **Status: RESULT v2 — SHARP-1 CORRECTED after a self-audit + external review caught an
> α-convention defect (v1's SHARP-1 cells ran α=2r/scale-2, not the frozen α=r/scale-1
> recipe). SHARP-1 below is the clean α=r re-run (tag `sharpfix-prereg`@`98faf28`,
> S3 `sharp1fix2`, metrics `results/sharpfix/sharp1fix_metrics.json` sha 66a07079).
> SHARP-2 UNCHANGED from v1 (verified clean: α=r/scale-1).** Original prereg
> `2026-06-13_sharpen_prereg.md` + its AMENDMENT; `sharpen-prereg`@`4a56e28`. Both verdict
> paths reproduced bit-identically. **Both sharpeners corrected a prior claim — the point
> of running them — and SHARP-1's own first answer was itself corrected (twice).**

## SHARP-1 — the storage channel is rank ≤ 64, not ~512 (W17 DISCOVERY claim OVERTURNED + scale confound removed)

# **At the frozen recipe (α=r ⇒ scale α/r = 1), recovery is FLAT and BH-significant across the entire ladder r64→r512 (S ≈ 0.62–0.66).** The gate is **≤ 64** — recovery extends to the lowest rank tested. W17's "no recovery below r512" was a *scale confound*: its r64 ran at α=512 ⇒ scale 8 (over-scaled, destabilized), not scale 1.

| rank | α | scale α/r | S(16k, conf, 3 seeds) | CI95 | p | BH | CE |
|---|---|---|---|---|---|---|---|
| **64** | 64 | **1** | **0.623** | [0.575, 0.671] | 0.0005 | **sig** | 0.935 |
| **128** | 128 | **1** | **0.652** | [0.607, 0.701] | 0.0005 | **sig** | 0.909 |
| **256** | 256 | **1** | **0.660** | [0.609, 0.707] | 0.0005 | **sig** | 0.896 |
| 512 (W17 sealed anchor) | 512 | **1** | 0.6455 | (pointer) | (BH-sig) | sig | ≤0.8 |
| *W17 r64 (confounded)* | *512* | *8* | *dead* | — | — | — | (unstable) |

The clean scale-1 curve is **flat r64→r512** (0.623 / 0.652 / 0.660 / 0.646) — recovery is
**rank-insensitive down to r64**. **What this licenses:** capability reinstalls through a
channel of rank **≤ 64**, an 8× tightening of the storage-constant bound vs W17's r512 and
*lower* than v1's (confounded) "~128". **Honest open edge:** the actual floor is below 64
— pinning it needs sub-64 ranks (r32/r16/r8 at scale 1); the confirmation-grade claim here
is "flat and significant across r64–r512, gate ≤ 64."

**Why the inversion (W17 r64 dead, clean r64 recovers).** W17's rank sweep held α=512
fixed, so r64 ran at scale 8 — 8× the adapter-update scaling of the recipe. High α/r
destabilizes the update (clean-r64 per-seed CE ranges 0.34–1.05; the over-scaled cell did
not recover). At scale 1 the same rank recovers cleanly. So the binding variable W17
attributed to *rank* was partly *scale*; the clean ladder isolates rank and finds it is
not the constraint down to 64.

**Fit-qualifier (critic):** clean r64–r256 CE 0.90–0.94 — above the ≤0.8 fit line but far
below the no-prior floor (~1.38, random-decoder CE), so real recovery without complete
fit; the verdict test was S≥0.5 (BH-sig), CE reported not gating (prereg §SHARP-1).

## SHARP-2 — π0 is SLOWER-NOT-TERMINAL: the substrate is re-priced, not destroyed

# **SAV-A's "consumed-to-floor" was a 16k-radius artifact.** At n=64k, π0 recovers S=0.360 — **+0.238 above the random-decoder floor at the same budget** (paired, BH-sig) and **+0.211 above its own 16k value** (BH-sig). Both frozen tests fire ⇒ savings exist AND grow with radius. The robot-policy text substrate survives co-training; it is **re-priced by ~1–2 orders of magnitude, not erased.**

| test | Δ (S units) | CI95 | p | BH |
|---|---|---|---|---|
| T_sav64 = S_π0(64k) − S_random(64k) | **+0.238** | [+0.157, +0.319] | 0.0005 | **sig** |
| T_trend = S_π0(64k) − S_π0(16k) | **+0.211** | [+0.123, +0.299] | 0.0005 | **sig** |

| n | π0 S_recover | random S_recover | π0 train CE |
|---|---|---|---|
| 1k | 0.052 | 0.025 | — |
| 4k | 0.090 | 0.025 | — |
| 16k (SAV-A sealed) | 0.149 | 0.047 | 1.229 |
| **64k (this work)** | **0.360** | 0.122 | **0.913** |

**The decisive corroboration (independent of the eval):** π0's train CE crosses from
**1.229 at 16k** (within reach of the ~1.38 no-prior floor — the SAV-A "trains like
random / consumed" reading) to **0.913 at 64k** (a capability-present fit), while the
random decoder stays pinned at 1.38 at both radii. The latent capability was present all
along; it becomes *trainable* only past a data threshold between 16k and 64k. That is the
mechanism of re-pricing.

**Descriptive n_half (DISCOVERY, accelerating 3-point curve):** last-leg slope 0.106 / log₂
puts π0's S=0.5 crossing at **n ≈ 160k** — vs PG1's ~2,891 (SAV-A) — i.e. a **~55×** data
re-pricing across the robot-policy hop. The curve is accelerating, so this is an upper
bound on speed (lower bound on recoverability); the defensible claim is **n_half > 64k,
finite, ~1–2 orders above PG1.**

## What changes in the program's claims

- **SAV-A headline RE-SCOPED, not retracted.** "H_collapsed (consumed-to-floor)" stands
  *at the 16k radius as frozen*; the asymptote is **not floor** — the correct cross-radius
  statement is **"gradient-terminal within 16k, recoverable at ~1–2 orders more data"**.
  The deployment consequence flips from "robot co-training destroys the text substrate" to
  "**it re-prices recovery by ~55×**" — pipelines can recycle the substrate, just not
  cheaply. The SAV-A result explicitly scoped its claim to 16k and flagged the rising π0
  pulses; this is that pre-registered follow-up resolving in the re-priced direction.
- **W17 rank claim CORRECTED + de-confounded.** "Incidental recovery appeared at no rank
  below 512" (DISCOVERY-grade) is **falsified at scale 1**: r64/r128/r256 all recover. The
  storage-constant bound is **≤ 64**, and W17's apparent rank floor was a scale artifact
  (its r64 ran at scale 8). The clean ladder is the first to isolate rank from scale.
- **W18 ⇒ the rank-axis depth contrast COLLAPSES; verdict survives on the data axis only.**
  W18's incidental-side "no recovery below r512" was imported from the same W17 claim now
  falsified. At scale 1 the incidental side recovers at **r64** — the *same* rank the
  engineered (RMU) side recovers at — so the **rank-axis gap is ~1× (gone), not 8× or 2×.**
  H_deeper-than-engineered is **NOT** carried by rank; it stands **only on the data axis**
  (engineered restores at 375 examples; incidental needs >10³, confirmation-grade ≫). This
  is a real narrowing of W18's support surface and is flagged in the W18 README row. Two
  caveats keep it from being a full equivalence: (a) the engineered r64 was at RMU's own
  recipe, the incidental r64 at the W17 α=r recipe — not a matched-recipe rank comparison;
  (b) neither side's sub-64 floor is pinned. The honest statement: **on the gradient axis,
  depth differs by DATA budget, not by rank.**

## Critic fold (same-pass, pre-belief)

1. **[reproduced]** SHARP-1 (clean α=r) re-run from banked cells: r64 0.6227, r128 0.6518,
   r256 0.6597, all p=0.0005 — bit-identical to banked. SHARP-2 T_sav64 Δ=+0.2378 likewise.
2. **[α-defect, resolved]** v1's SHARP-1 ran α=2r (scale 2; w17_cell default, manifest
   omitted --alpha, recipe assert doesn't check alpha). A first "fix" mis-diagnosed the
   convention as fixed-α=512 (scale {8,4,2} — worse) and was killed mid-flight (0 science
   cells). The clean re-run is α=r (scale 1, the recipe), with an α==rank guard in the
   unblind. Caught by self-audit + external review; full story in the prereg AMENDMENT.
3. **[de-confounded]** All clean cells verified scale α/r = 1 (α==rank); the unblind HALTs
   otherwise (tested). The r64-dead→r64-recovers inversion is attributed to scale, not rank.
4. **[disclosed]** SHARP-1 floor is below 64 (untested); confirmation-grade claim is "flat
   + significant r64–r512, gate ≤ 64." Fit CE 0.90–0.94 (above 0.8, far below no-prior 1.38).
5. **[corroborated]** SHARP-2 paired-S verdict independently confirmed by the π0 train-CE
   crossover (1.229→0.913 vs random pinned 1.38) — two unlinked signals agree.
6. **[disclosed]** n_half ≈ 160k is a 3-point accelerating extrapolation, DISCOVERY; only
   "n_half > 64k, finite" is confirmation-grade. random@64k rose to 0.122 (Jensen) — the
   verdict is paired against it. π0 per-seed S(64k) 0.325–0.390; random 0.094–0.146.

## Compute

SHARP-1 v1: 6 rank cells (2.9h, α=2r defect — superseded). SHARP-1 v2 (clean α=r): 9 cells
{r64,r128,r256}×3 seeds (one g6e.2xlarge, ≈4.2h). SHARP-2: 6 × 64k recipe-E cells across
3 g6e.2xlarge (≈23 GPU-h). Wasted: the killed fixed-α=512 re-run (0 science cells) + the
zsh-array under-budget relaunch (~2 min). **SHARP total ≈ 33 GPU-h** (incl. the v1 defect +
clean re-run). Program cumulative ≈ **118 GPU-h** (75–110 envelope was the confirmatory
grid; these are operator-requested post-program sharpeners + one correction).
