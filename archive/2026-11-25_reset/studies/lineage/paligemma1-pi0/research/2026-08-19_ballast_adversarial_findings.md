# Ballast / High-Energy-Low-Gain — consolidated adversarial findings (2026-08-19)

Source: five parallel read-only investigations (taxonomy, multi-family scope, lineage evidence,
adversarial contradiction sweep, dagger triage). Every item below was verified at a
machine-readable artifact or a result-doc table by the investigator and spot-checked by the
director. Written to survive context loss and to be handed to the GUTENBERG executor.

**Live document warning.** `papers/highenergy-lowgain/DRAFT.md` on `science/latablate` (main
worktree) is SUPERSEDED. The live paper is in `../ntm-frozen-gemma-gutenberg/` on
`science/gutenberg`, which had uncommitted edits and a new job file at the time of writing —
an executor is active there. Do not edit that worktree without coordinating.

## VERDICT ON THE FOUR CLAIMS

| Claim | Survives? | Why |
|---|---|---|
| R1 conserved/avoided/inherited object | **NO, as written** | write-avoidance statistic is mathematically unfailable; independent hop negative; existence count includes a kernel where the gate cannot fail; robot conservation is a no-CI diagnostic whose behavioural companion failed |
| R2 the energy-matched inversion | **YES — and stronger** | replicated on the primary object, 98/98 windows, E/C 2.90 [2.74, 3.08], S/C 2.44 |
| R3 the band is read | **NO, as written** | the monotonicity statistic is passed by a Haar subspace (ρ 0.847, p 0.025); the surviving evidence is the *level*, which is mode-dependent |
| R4 low reader gain | **YES, halved and re-sited** | 0.13× is partly definitional and site-selected; honest non-definitional attenuation ≈2×; complement amplification replicates (2.55× vs 2.6×) |
| The protocol | **YES — the real asset** | it demolishes four of the program's own headline properties, against the authors' interest |

## KILLS (must change the paper)

1. **GB-A landed DISTINCT; the draft says "pending" three times.** median Jaccard 0.0586 vs
   rotation-null p95 0.0080, 18/18 layers above null, 1000 draws, frozen bar <0.3 = DISTINCT.
   The invariant core and the census band are distinct objects sharing structure ~7× beyond
   chance. Artifact: `gutenberg_gba_overlap.json`. Consequence: the four properties are
   measured on four substrates and the computation that would license treating them as one
   object says they are not one object.
2. **The write-avoidance statistic is unfailable.** A bottom-k eigenspace's energy share is
   ≤ k/m for ANY PSD matrix, and the consensus write space has effective rank 58–155 of
   2048–3072. So "band 0.041 vs matched 0.121 vs haar 0.125, 2592/2592 cells" is spectrum
   decay, not avoidance — and 0.125 = √(32/2048) exactly. The program caught this itself
   (queue item 75 CATCH 1), audited it 2026-08-16, and closed it with **"no avoidance-ratio
   row ships."** The paper shipped one as R1's centrepiece. Corroborated by CORE-PROVENANCE
   CP-2: PG1's own base matrices are 36/36 below the band — "the fifth unfailable null this
   lineage has caught."
3. **The only independent lineage hop is negative.** MN-1 `g2b→pg1@k32` delta −0.13509
   [−0.19703, −0.07651], clears_zero False (k=8: −0.15740). Inherited activation traffic
   predicts the child's band better than the parent's band does. The two clearing hops are the
   r=0.86 pair. The fourth frozen hop (`pg1→ft_i ×24`), designed to break the circularity of
   scoring the 24 fine-tunes against a band defined from them, **never ran** (`n_hops: 3`).
   Artifact: `mendel/mn1_metrics.json`.
4. **R3's monotonicity does not discriminate.** Per-arm ρ on |log dose|: core32 0.937
   (p 0.0048), **haar32 0.847 (p 0.0246)**, energymatched32 0.847, topenergy32 0.955. Artifact:
   `mendel/g1_metrics.json` `targets.AM-3.per_arm`. Also: the response is U-shaped and a
   monotone rank statistic cannot see a U; tie-breaking changes ρ to 0.964.
5. **Both spike/sink exclusions are contradicted.** core32 vs top-32 activation-energy
   coordinates: median overlap 0.30031, max 0.4626, chance 0.00625 → **48× chance**, and the
   argmax IS the #1 energy coordinate at L24/L47 (`amundsen_core_topenergy_overlap.json`).
   BOS: 15/32 of the band's top coordinates are in the top-32 position-0 energy coordinates,
   ~30× chance (`gutenberg_gb5_rmsnorm.json`). The draft's A14 reports overlap with top
   *singular* directions (0.00023) and lets it stand for both exclusions.

## SCOPES (must qualify)

6. **R2 is object-specific.** S1: E/C 2.902 [2.738, 3.084], S/C 2.436, 98/98 windows, base ppl
   22.03. S3: 4.96×/5.03×. Quote per-object ratios; never a flat "5×".
7. **Unit collision.** S3's 0.152 is Δ**ppl** (true ΔNLL ≈0.024); S1's 0.15221 is Δ**NLL**.
   Identical digits, different quantities. The draft labels the S3 number "ΔNLL 0.152".
8. **Instrument-identity confound.** §3's +49 ppl is a **q+k** ablation; the inversion is
   **q-only**. On one substrate, adding the k site multiplies cost ~8× (ΔNLL 1.2275 vs 0.15221
   at the same k on the same model). Never compare them as a factor.
9. **The gradient property inverts against a structured control.** Core captures 0.263/0.268 of
   adapter-B gradient share; the **leverage-matched control captures 0.401/0.406**. The 16.25×
   is q_proj-only (k_proj 0.906 ≈ random, on a gate that cannot fail), p5–p95 [0.001, 25.56],
   and the displacement leg is near-circular by construction.
10. **The addressing dissociation is reproduced with the band intact.** Inducing an attention
    sink with U_unt in place reproduces 94% of the position crater (D_sink/D_abl 0.944
    [0.909, 0.978]); a non-BOS matched-mass concentration reproduces ≥100% (1.073). Frozen
    verdict of the source program: **H_generic**.
11. **Energy share is per-substrate.** "~9%" is S3's median. On S1: median 0.2197, mean 0.2490,
    range 4.47e-05 – 0.5954 over 4,320 cells (`mendel/mn6_metrics.json`).
12. **Reader gain is site-selected and partly definitional.** q_proj 0.1305 (the site the bank is
    defined at), k 0.5038, v 0.5122, **gate_proj 0.8698** (dropped from the draft); at 14B
    q_proj 0.2551. Non-definitional attenuation ≈2×.
13. **Inheritance 52× is Haar-nulled** — unpriced by the paper's own protocol; and the
    install-write half of the conjunction was vetoed CENSUS-ONLY by its base-matrix control.
14. **k is not a neutral knob.** MN-13 sign flip (+0.0094 at k=8 → −0.0180 at k=128); CO-A1
    residual above random at k=8, below at k=128; FUNC Δppl non-monotone (41.9 / 51.1 / 49.1);
    band redraw stability median Jaccard 0.4545 vs a 0.5 bar. λ32/λ31 ≈1.00 has **no
    column-side artifact**.
15. **A1 corrected**: 79/79 matrices, mean z −385.6 / −535.1 / −758.9, Stouffer −3428, over 79 of
    126 planned matrices (no up_proj, no down_proj); 18 k_proj matrices are the unfailable
    kernel. "75/75, z ≈ −412" was an intermediate snapshot; −412 is one matrix's z.
16. **A2 corrected**: 114.3× is q-band vs k-band overlap within a layer at k=8, not a mid-σ
    statistic; the file's own verdict is "NEITHER pure-trivial NOR striking", and cross-layer
    overlap 0.0007 vs random 0.0039 says the band is **layer-local**.
17. **A3**: the k=32 row exists locally and is stronger — Δppl 51.120 vs 0.30267 = **168.9×**.
18. **The RMSNorm account failed when tested**: median ρ(gain, effective LN gain²) = −0.459,
    sign-unstable; ρ(core leverage, gain) = −0.046. Tag not-supported, not consistent-with.
19. **A19 (model-specificity) is refuted twice over** — no artifact, and affirmative design
    evidence it was ruled out as meaningless (cross-base band projection is a shape error and
    encodes a different model's consensus). Already removed from the draft.
20. **The energy-matching helper missed target on ~36–40% of cells**, returning its closest
    attempt regardless of tolerance, with the bias running toward the conclusion. Exposed:
    MN-2, MN-6, MN-13. Clean (realized energy asserted): AM-1, AM-1b, GB-1.
21. **Forced motion**: exponent 1.4175 is the worst-fitting of three scales (1.992, R² 0.934 on
    the other two); matched leverage cells bracket the core curve 0.50–2.50× with no consistent
    sign; M-A2 found the law overpredicts 10–750× at matched motion.
22. **"No benchmark capability" is contradicted on S1**: low-dose forcing gives mean Δ +0.023
    (λ=1) with 3/6 seed-cells' CIs excluding zero (best +0.048 [+0.022, +0.075]).
23. **Registry gap**: AMUNDSEN, MENDEL, MERCATOR, SHACKLETON, COPERNICUS all have **0 hits** in
    `RESEARCH_INDEX.md`. Every number in R2/R3/R4 comes from programs absent from the
    program's own single source of truth.

## THE RECOMMENDED REFRAME

Do not write "here is a conserved object and here is a null correction." Write **the protocol
paper**: a two-step matched-null discipline, demonstrated by turning it on the program's own
flagship object and reporting what it destroys.

- Four of the object's five headline properties fall to it: write-avoidance (unfailable bound),
  gradient capture (inverts against leverage matching), the spike/sink exclusions (48× and 30×
  chance overlap), the monotonicity read (Haar passes it).
- One survives at full strength: the energy-matched inversion, now two-substrate, 98/98 windows.
- Reader gain survives halved and re-sited as a weights-only predictor whose held-out test is
  registered and pending.
- The taxonomy (24 landed instances, 13 activation-side) shows the failure mode is not a
  one-off, and the six with both sides in machine-readable files are publishable as a table.

A methods paper whose protocol demolishes four of its own headline claims and leaves one
inversion standing at 98/98 is more credible than one that reprices a single number.

## WHAT MY (SUPERSEDED) DRAFT HAS THAT THE LIVE ONE LACKS — the port packet

Verified absent from the gutenberg draft by grep: SGD/mechanism (0 hits), TESSERA (0), robot /
lineage / pi0 (0), taxonomy (0), position decodability (0), Vemula (0), ballast framing (0).

1. **The mechanism section** (optimizer swap: AdamW 16.13–16.50× in / 0.191–0.201× out vs
   convergence-gated SGD rising to 16.28/22.32) — port WITH item 9's scope caveats attached.
2. **The lineage evidence**: TESSERA Arm S (26-unit band beyond null 36/36 at k=8/32/128,
   median z −269/−365/−580) and TESSERA C3 (VLA writes at 0.3883× matched-random, 36/36) —
   these are structured-control far-hop numbers that replace the Haar-priced 0.206-vs-0.250.
   Plus COMWRITE R7 / ENDOW J3 (writes above chance into the consensus-write subspace, below
   chance into every core, 6/6 sites) and VLAT (rel-Frob 0.94, eff-rank 1181).
3. **The taxonomy table** (Appendix E, six artifact-backed rows).
4. **Reviewer integrations**: carry-vs-use discipline on the addressing claim, the RoPE flank,
   the readout-dissociation genre positioning (arXiv:2606.03002, 2605.08137), and the
   functional-side cluster engagement (arXiv:2603.05498, 2606.20743).

## IMMEDIATE ACTIONS

1. Coordinate with the GUTENBERG executor before any edit to `../ntm-frozen-gemma-gutenberg/`.
2. Apply the KILLS list to the live draft; restate R1 on properly-nulled evidence (coordinate
   pinning, redraw stability, cross-hop address overlap) or drop it.
3. Run the missing fourth MN-1 hop (`pg1→ft_i ×24`) — it is the de-circularizing hop and it
   never ran.
4. Propagate the five missing programs into `RESEARCH_INDEX.md`.
5. Re-check MN-2/MN-6/MN-13 against realized energy before any of their numbers ship.
