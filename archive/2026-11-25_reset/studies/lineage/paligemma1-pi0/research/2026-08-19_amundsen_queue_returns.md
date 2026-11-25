# AMUNDSEN — queue returns and new items (dated addendum, 2026-08-19)

Addressed to the director's `2026-08-18_high_leverage_queue.md`. It is **not edited here**: the
queue is the director's channel, and an executor's additions go to a dated addendum (the channel
rule that keeps a frozen register frozen). Merge these rows into the queue at the director's
discretion.

**Everything below is gated on the different-model critic pass, which is OPEN**
(`2026-08-19_amundsen_review.md` is a self-audit).

**Items 4, 5, 6, 7, 10, 11, 12 → DONE** (chartered into `2026-08-18_amundsen_program_spec.md`,
executed as AM-1..AM-7). Verdicts in `amundsen_arms.tsv`; the result is
`2026-08-19_amundsen_result.md`, reviewed in `2026-08-19_amundsen_review.md`.
**All of it is gated on a different-model critic pass, which is OPEN.**

- item 4 (AM-1) — the energy-matched arm does NOT reproduce core's cost: it costs 5× MORE at
  matched energy, and 5× more again at matched SPECTRAL placement (AM-1b). The kill condition as
  written ("the energy-matched arm reproduces core's +0.150") did not fire; the arm inverted the
  claim instead.
- item 5 (AM-2) — INTRINSIC-COST: retuning both sides over 33× of lr does not close the rotated
  arm's wikitext-ppl cost, and the rotated arm's training-task advantage also survives retuning.
- item 6 + 12 (AM-7) — TRANSIENT-ONLY: no benchmark advantage at matched steps or matched
  wall-clock, on the one benchmark with headroom. **The de-sinking product line is dead.**
- item 7 (AM-3) — the model READS the sink coordinates (monotone in dose magnitude, p = 0.005) and
  is LESS sensitive to them than to matched-motion twins at every rung.
- item 10 (AM-4) — replicates in kind on Llama-3.1-70B: one early first-token spike at
  `gate_proj_in`, one layer outside the frozen L ≤ 2 window.
- item 11 (AM-6) — REAL: the wrong-signed noise trend survives two fresh seeds; the SINKFORM
  forward model does not retrodict it.

**NEW 25 — install-and-look (the constructive test of the reader-gain mechanism).** Plant a
high-activation-energy, low-reader-gain direction in a small model that has none; train; measure
delivery into it. PREDICTS a sink forms (delivery < 0.5 by 1000 steps). KILL: no sink → reader gain
is a correlate, not a cause, and the mechanism claim is withdrawn. Cost: one small pretrain run.

**NEW 26 — the energy-matched re-audit (cheapest decisive check in the corpus).** Recompute every
banked "×-above-random" claim against an energy-matched null. PREDICTS ≥ half shrink by ≥2× or
invert. KILL: they survive → the Haar null was adequate and AM-1 is a special case. Cost: CPU on
banked artifacts, $0 GPU.

**NEW 27 — depth-fraction first-token window.** Re-run AM-4's statistic on ≥3 families with the
early window defined as the first 5% of depth and the threshold pre-registered from the pooled
dynamic range. PREDICTS 3/3 show a single early `gate_proj_in` spike above 20× uniform. KILL: a
family with no early spike at any window. Cost: ~$1.20 per family.

**NEW 28 — lr-invariance of the sink (born from mining AM-2's unopened atlas rows).** delivery
(core32) is flat within 0.15–0.19 across a 33× lr range in the unrotated arm and 2.2–2.8 in the
rotated one, at both horizons. PREDICTS it stays within ±25% over a further 10× lr extension.
KILL: monotone movement → suppression is partly an lr effect and AM-6 needs re-reading. Cost: two
cells on an existing manifest.
