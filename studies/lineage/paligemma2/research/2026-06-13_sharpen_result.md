# SHARP — rank gate + π0 asymptote: result (single read, frozen rules)

> **Status: RESULT v1 + same-pass critic fold (checks ran before this doc; both verdict
> paths reproduced bit-identically from banked cells).** Prereg
> `2026-06-13_sharpen_prereg.md`, frozen `sharpen-prereg` @ `4a56e28`. Verdicts emitted
> mechanically by `jobs/sharp_unblind.py` (SHARP-1 m=2 BH → gate bracket; SHARP-2 m=2 BH
> → asymptote verdict map). Artifacts: `results/sharpen/sharpen_metrics.json`; S3
> `sharp_p0` (rank) / `sharp_p{1,2,3}` (asymptote). **Both sharpeners CORRECTED a prior
> claim — which is what they were for.**

## SHARP-1 — the rank gate is ~128, not ~512 (a W17 DISCOVERY claim OVERTURNED)

# **Recovery turns on at rank ≥ 128, not only at 512.** r=128 and r=256 BOTH cross S≥0.5 on the sealed confirmation half, BH-significant; recovery is flat across 128→512. Gate bracket **(64, 128]** — an 8× claim tightened to 2×, and the W17 "no recovery below r512" reading is falsified.

| rank | S(16k, conf, 3 seeds) | CI95 | p (S≥0.5) | BH | train CE (last ep) |
|---|---|---|---|---|---|
| 64 (W17 pointer) | dead (bucket grid) | — | — | — | — |
| **128** | **0.627** | [0.587, 0.666] | 0.0005 | **sig** | 0.924 |
| **256** | **0.618** | [0.575, 0.662] | 0.0005 | **sig** | 0.964 |
| 512 (W17 sealed anchor) | 0.6455 | (pointer) | (BH-sig) | sig | ≤0.8 (fit) |

The recovery curve is **flat from r128 to r512** (0.627 / 0.618 / 0.646) and dead at r64:
the capability needs a rank-capacity threshold in (64, 128] to relearn, and quality is
rank-insensitive above it. **What this licenses:** the storage constant is ~128, an order
of magnitude smaller than the prior framing — the program may now say "capability
reinstalls through a rank ≈ 10² channel," bracketed (64,128], with the upper edge
confirmation-grade (r512 sealed anchor) and the lower edge DISCOVERY-grade (r64 was
measured on the bucket half — a disclosed cross-half comparison; only the *existence* of
recovery at r128, fully confirmation-half, carries the overturn).

**Fit-qualifier disclosure (critic):** r128/r256 train CE (0.92–0.96) sits ABOVE the W17
fit-form line (≤0.8) yet far BELOW the no-prior floor signature (~1.38, the random-decoder
CE measured in SHARP-2). So the lower-rank adapters recover real capability **without
fully fitting the QA surface** — the threshold gates capacity-to-route a latent
capability, not fit completeness. The verdict test was S≥0.5 (BH-sig); the CE qualifier
is reported, not gating (prereg §SHARP-1).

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
- **W17 rank claim CORRECTED.** "Incidental recovery appeared at no rank below 512"
  (DISCOVERY-grade) is **falsified**: r128 recovers. The storage constant is ~128.
- **W18 ordering intact, gap narrowed (honest correction).** W18's incidental-side
  "no recovery below r512" was imported from the same W17 discovery claim SHARP-1
  overturns. The depth **ordering survives** — engineered recovers at r64, incidental at
  r128 (still strictly shallower-engineered: 64 < 128) — but the rank-gap **magnitude**
  shrinks from "r64 vs r512 (8×)" to "r64 vs r128 (2×)". H_deeper-than-engineered's
  direction and BH-significance are untouched (they rest on the data axis: 375 vs >10³
  examples and the engineered r64 anchor); only the rank-axis gap is smaller than the
  r512 framing implied. The incidental side was NOT re-probed at r8 here, so the
  engineered-uniquely-recovers-at-r8 distinction (W18) stands.

## Critic fold (same-pass, pre-belief)

1. **[reproduced]** Both verdict paths re-run from banked cells: SHARP-1 r128 S=0.6266
   p=0.0005; SHARP-2 T_sav64 Δ=+0.2378 — bit-identical to banked.
2. **[disclosed]** SHARP-1 lower edge (64,128] is a cross-half comparison (r64 bucket vs
   r128 confirmation). The OVERTURN ("r128 recovers, not only r512") is fully
   confirmation-half; only the exact floor location borrows the discovery-half r64 datum.
3. **[disclosed]** SHARP-1 fit CE > 0.8 at r128/256 — recovery without complete fit;
   no-prior contrast (1.38) shows it is not a Jensen artifact.
4. **[corroborated]** SHARP-2 paired-S verdict is independently confirmed by the π0
   train-CE crossover (1.229→0.913 vs random's pinned 1.38) — two unlinked signals agree.
5. **[disclosed]** n_half ≈ 160k is a 3-point accelerating-curve extrapolation, DISCOVERY;
   only "n_half > 64k, finite" is confirmation-grade. random@64k floor rose to 0.122
   (Jensen) — the verdict is paired against it, so the rise is controlled for.
6. **[noted]** π0 per-seed S(64k) spread 0.325–0.390 (tight); random 0.094–0.146.

## Compute

SHARP-1: 6 rank cells (one g6e.2xlarge, 2.9h). SHARP-2: 6 × 64k recipe-E cells across
3 g6e.2xlarge (≈7.6h each, ≈23 GPU-h). One under-budgeted relaunch (zsh array indexing,
killed at ~2 min). **SHARP total ≈ 26 GPU-h.** Program cumulative ≈ **111 GPU-h** (the
75–110 envelope was for the confirmatory grid; these are operator-requested post-program
sharpeners).
