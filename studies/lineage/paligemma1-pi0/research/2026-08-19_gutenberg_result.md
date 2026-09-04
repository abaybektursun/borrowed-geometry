# GUTENBERG — result (the paper-completion program for Paper 1)

**Roster: 17 arms — 15 run (12 BANKED + 3 editorial DONE) · 0 unrun · 1 BLOCKED-WITH-UNLOCK ·
1 PARKED by charter.** Counts are over the full roster in `gutenberg_arms.tsv`.

**Exit criterion MET:** `make arxiv` builds green — 0 overfull boxes, 0 missing glyphs, 0 hard
layout flags, provenance lint clean, 19/19 cited artifacts resolve, all three venue targets build.

Prereg: `2026-08-19_gutenberg_program_spec.md`, freeze tag `gutenberg-freeze-v1.0` (§0.5 holds the
twelve pre-freeze amendments, §0.6 the one post-freeze amendment, §7 the prediction grid filled at
unblinding). Journal: `2026-08-19_gutenberg_journal.md`. Every number below was recomputed from
the machine-readable artifact named beside it; no number is carried from prose, this document
included.

Realized spend: **$0.19 on vast.ai** (GB-3, the only rental) against a $3.00 program ceiling, plus
nine ephemeral pg CPU/GPU jobs and one local banked-JSON analysis (GB-4). Zero idle spend;
every instance self-terminated.

---

## The decision the program was chartered to make

*What may Paper 1 truthfully claim, on which object, and does the claim chain hold on ONE object?*

**Answer: it does now, and it did not before.** The draft's chain — exists → Haar-load-bearing →
inversion → read → low gain — was assembled across three different objects. GB-A measured whether
two of them were the same thing and returned DISTINCT. GB-1 then re-ran the decisive contrast on
the paper's own object and it held. The paper is now "one primary object, a second-family
replication, and an explicitly substrate-tagged mechanism section", which is a different and more
defensible paper than the one that walked in.

## Result 1. The two cores the draft conflated are distinct objects. (GB-A, the MDE)

Median subspace Jaccard between the 24-fine-tune invariant core and the gemma-2b census core is
**0.0586** (per layer 0.029–0.145) against a matched-rotation floor whose 95th percentile is
**0.0080**; all 18 layers clear the floor. Frozen rule: SAME-OBJECT iff ≥ 0.5 and above the null
p95, DISTINCT iff < 0.3. Verdict **DISTINCT** — the two cores share roughly 7× chance structure
while being far from identical.
Artifact: `gutenberg_gba_overlap.json` (`results/gutenberg_gba_v2`), a1 bank hashes asserted
in-job against manifest `ca2aa04b…`.

Stated limitation, and the reason GB-A2 exists: this is a claim against a *floor*, not against a
*ceiling*. Nothing in GB-A says what two independent estimates of the *same* object would score.

## Result 2. The inversion holds on the paper's own object, and the old reading holds in the same run. (GB-1)

On the banked 24-fine-tune invariant core, PaliGemma-1 blank-image eager forward, 98 × 512-token
wikitext-103 windows paired by window id:

| arm | ΔNLL per token [95% CI] |
|---|---|
| the band (core32) | **0.15221** [0.14550, 0.15942] |
| energy-matched twin (3 draws pooled) | **0.44175** [0.42851, 0.45641] |
| spectrum-matched control (3 draws) | 0.37080 [0.35720, 0.38485] |
| Haar (3 draws) | 0.00658 [0.00571, 0.00746] |
| lowest-σ directions | −0.00037 [−0.00078, +0.00002] |
| highest-σ directions | 4.09743 |
| top-energy coordinates | 6.20043 (Δppl +10837.7) |

**E/C = 2.902 [2.738, 3.084]**, CIs disjoint ⇒ frozen verdict **INVERSION-HOLDS**; the band is
cheaper in **98 of 98** paired windows. Spectrum-matched **S/C = 2.436 [2.307, 2.589]** while
removing ~15% *less* energy. In the same run, against the unmatched Haar null the band looks
**23.1×** more load-bearing — so both readings of the field's question come from one object, one
instrument, one corpus.

Gates all passed before any contrast was read: eager asserted; ppl(none) 22.0297 inside the frozen
[18, 28] band (the sdpa mis-masking failure mode reads ≈36.8); ACT gate with the band holding
**16.0×** the Haar energy share (0.2414 vs 0.01506); positive control 52694× the max Haar draw
against a ≥10× bar; energy match verified two-directionally with worst per-layer error **1.84%**
against a 10% bar and 1 of 18 layers below the k/d floor (layer 0, disclosed).

**H_14B-only is killed** — its pre-named killer was exactly this. The 14B cell is thereby promoted
from "the substrate the finding lives on" to "the second-family replication the draft admitted it
lacked". Instrument-independence: at the q+k site (FUNC's instrument) E/C = **2.025** [1.962,
2.095], again 98/98.
Artifacts: `gutenberg_gb1_verdict.json`, `gutenberg_gb1_arm_shares.json`,
`gutenberg_gb1_act_gate.json` (`results/gutenberg_gb1_v2`).

## Result 3. The mechanism, measured on the object that carries the phenomenon, is directional and incomplete. (GB-2b, GB-2c)

This is the result the blind reviewer forced, and it corrected a claim the program had been making
for weeks.

**The famous 0.13× reader gain is not the primary object's.** On O1 the band reads at **0.716×** a
Haar subspace at q_proj (k 0.712, v 0.443, off-path gate_proj 0.800; complement amplified 2.77×).
The 0.13× belongs to the gemma-2b census core. The paper had been quoting the neighbour's number,
and its singular-subspace overlaps too: O1's own are bottom-32 median 0.0436 (2.79× chance),
bottom-256 median 0.2747 (2.20×), and top-32 median 0.0146 — which is **at** chance (0.93×), not
"≪ chance" as the draft said. Artifact: `gutenberg_gb2b_o1gain.json`.

**Haar was the wrong comparison for the mechanism question, so GB-2c asked the right one.** The
inversion is the band against its *energy-matched twin*; if gain is the mechanism, the twin must
read more than the band by roughly the cost ratio. Rule registered with three branches before the
run. The twin reads **2.232×** the band at q_proj (band 0.897, twin 2.003, Haar 1.253) against a
cost ratio of **2.902 [2.738, 3.084]**.

Verdict **MECHANISM-DIRECTIONAL**: right sign, outside the interval. In log terms the gain gap
covers **75.3%** of the cost gap; the spectrum-matched twin behaves the same way (gain 1.571× vs
cost 2.436×). Reader gain is a large, real part of why this subspace is cheap on its own object,
and roughly a quarter of the effect in logs is unaccounted for by any quantity we measure. A
reproduction gate ties the two arms together: 16 medians identical to GB-2b at 1e-9.
Artifact: `gutenberg_gb2c_o1twin.json`.

## Result 4. The reader-gain mechanism replicates on a second family. (GB-2)

The instrument had to be rebuilt — the generator behind `amundsen_reader_gain.json` was never
committed (only its output was), so GB-2 is new code behind a **153-check reproduction gate**
against every deterministic banked g2b row at rel ≤ 1e-3, with fresh Haar draws inside ±10%.

Ratios to a Haar draw at the same site (ratios only across the generation firewall; values never):

| site | O1 (24-FT core) | O2 (g2b census) | O3 (Qwen2.5-14B census) |
|---|---|---|---|
| q_proj (defines the band) | 0.716 | 0.131 | 0.255 |
| k_proj | 0.712 | 0.504 | 0.421 |
| v_proj | 0.443 | 0.512 | 0.247 |
| gate_proj (off the read path) | 0.800 | 0.870 | 0.741 |

The ordering replicates on all three: attenuated wherever the tensor is read, closest to parity
off-path, complement amplified everywhere (1.5–3.8×). Anchors behave — the weight null space reads
2e-05, the top-σ subspace 27.05 — and those two are the Ky Fan floor and ceiling of ‖WU‖²_F over
32-dim subspaces, so they fix the scale and cannot fail; they are anchors, not evidence.
The three `haar_ablation_s{0,1,2}` draws (the banks the ablation actually ablated, reproduced from
v1_ablation's rng(1337) sequence) read 2.154/2.154/2.177 against the fresh-draw median 2.161,
confirming the gains describe the arms that were costed.
Artifact: `gutenberg_gb2_reader_gain.json` (`results/gutenberg_gb2_v2`; v3 adds GB-3's twin banks).

## Result 5. Our own proposed architectural mechanism is refuted, and two free findings survive. (GB-5)

Register: exploratory rider, no frozen claim, gemma-2b, per-coordinate rank statistics.

1. **The RMSNorm account does not extend per coordinate.** Median Spearman ρ(reader gain,
   effective LN gain²) = **−0.459**, sign unstable across layers (+0.78 to −0.85). This was *our*
   proposed mechanism. Chen et al.'s Thm 2 is an operator-norm bound and is untouched by this; the
   per-coordinate extension of it was ours, and it fails.
2. **"High energy, low gain" holds with no subspace at all.** Median ρ(reader gain, carried
   energy) = **−0.396**, and −0.294 after partialling out the LN gain. Coordinates that carry more
   energy are read less. This corroborates the central mechanism by a statistic involving no bank,
   no null and no ablation — and it is only meaningful *because* reader gain is per-dimension
   rather than per-energy, which the critic pass forced us to state correctly.
3. **The BOS question gets a number instead of a denial.** The band's top-32 leverage coordinates
   share a median **15 of 32** with the top-32 position-0 energy coordinates against a chance
   level of 0.5/32 (~30× chance, rising with depth), while position 0 carries only **0.13%** of
   total activation energy. Shared coordinates, not shared position-energy. The draft's flat "not
   the BOS/attention sink" was too strong; the paper now states the overlap.
Artifact: `gutenberg_gb5_rmsnorm.json`.

## Result 6. The second-family replication ran on its own environment, and the gate passed. (GB-3)

The arm the spec refused to move to pg, for a reason the run then demonstrated. Same
`shackleton:v1-14b` image, same cell family, fresh host: the **reproduction gate passed on 10
banked arms** at rel ≤ 1e-3 (`none`, core32, anti32, haar×3, bottomσ, topσ, topenergy32/128),
with base ppl **6.1854** here against **6.18695** banked — rel 2.5e-4, i.e. bf16 container
nondeterminism inside tolerance. A re-port to pg would have confounded environment with draw at
exactly that magnitude.

Fresh independent draws at seed slots s3/s4/s5 (corpus Δppl): core32 0.1511; energy-matched
0.829/0.860/0.953; spectrum-matched 0.874/0.755/0.838; magnitude-matched (the planted control)
1.654–2.498. The qk rider gives core32 0.3132 against energy-matched ~2.81, i.e. E/C ≈ 9 at the
q+k site on this substrate. The frozen AM1B-CONFIRMED token is computed by GB-4 on the paired
statistic, not from these aggregates.

The run also produced what made GB-4 possible at all: realized energy shares for **all 18** costed
arms (before it, only ~7 had them) and the constructed twin bases as a banked npz.
Artifacts: `results/gutenberg_gb3_am1b_harden/cells/gb3_full/*`; rental closed itself in 1445 s.

## Result 7. What the audits found in our own work

Both gauntlet passes are part of the result, not a formality.

**Blind different-model tier score: SOLID, 19/24** — "one pre-registered test away from ENDURING,
one undisclosed construction detail away from MEDIOCRE". The pre-freeze prediction was SOLID at
p = 0.7: **landed**. The named swing observation is GB-4.

**Adversarial critic: ~140 numeric claims re-derived, 16 wrong; 25 citations checked at claim
level, 5 mis-attached.** The six blocking ones, each real:

1. **A unit conflation, inside the appendix that exists to prevent unit conflations.** O3's cost is
   per-window Δppl; O1's is per-token ΔNLL (O3 in nats is 0.024, not 0.152). The paragraph
   reassuring readers that "0.15221 vs 0.15247" was a harmless coincidence *was* the error.
2. **The width trend was stated backwards.** The effect is strongest at the narrowest width
   (real/null 0.19 → 0.33 → 0.45); only the z grows, because the null's spread shrinks 2.6×. The
   per-matrix p values are pinned at the 1/21 resolution floor and cannot rank widths.
3. **§2 still quoted the neighbouring object's overlaps as the primary object's** (fixed by
   measurement — GB-2b — not by re-wording).
4. **Reader gain was defined as per-unit-energy and computed as per-dimension.** Fixing the
   definition strengthens the gain-vs-energy correlation, which would otherwise have been partly
   definitional.
5. **"94 of 98 windows" is the spectrum-matched count**; the energy-matched one is 91.
6. **§6 claimed to re-price a literature our own positive control reproduces**, and which uses no
   random-subspace null to re-price.

Also fixed: the dose band is spanned by *two* controls (Haar and energy-matched), not one —
mislabelled in both the text and the figure script; the probe bullet hid a stratum where the band
*beats* Haar (+0.047 [+0.034, +0.059] on six same-family units); a fourth model roster was
undeclared; and the Ky Fan anchors were being offered as evidence.
Artifact: `2026-08-19_gutenberg_gb7_critic.md`.

## Result 8. The novelty claim survives only in narrowed form — and the nearest threat became support

Four prior works named by the blind reviewer were **all verified to exist at their arXiv sources**
before anything was cited (`2026-08-19_gutenberg_gb7_priorart_verify.md`).

- The **variance-is-not-importance thesis is established** (Mu, Bhat & Viswanath 2018; Timkey &
  van Schijndel 2021; Salfati 2026) and is no longer claimed as ours. The paper's premise sentence
  was a strawman against an eight-year-old literature and has been rewritten.
- The apparent **opposite-sign** result — Ruscio et al. 2026, alignment deltas "concentrating along
  principal directions" of q/k inputs — **dissolves under its own energy-normalized statistic**:
  their per-direction update-mass-per-unit-energy runs 0.053–0.156, well below parity, which they
  describe as anti-aligned relative to eigenvalue mass. Their headline is measured against an
  isotropic dimension-count null; normalized by energy it points the same way as ours. This is now
  the strongest external evidence for the paper's §6, and it is the paper's methodological thesis
  demonstrated on someone else's data.
- **What survives as new**: comparing a deleted subspace against a random subspace matched on
  removed activation *energy* (rather than dimension count or steering-vector norm), and the
  read-side per-carried-energy statistic. Ruscio et al. have the write-side analogue; we did not
  find the read-side one.

## Result 9. Distinctness is an object difference, not estimator noise — and the width is a knob. (GB-A2)

Rule frozen before the datum existed (spec §0.6). The fail-fast preflight came first and is worth
its own line: the full-24 bottom-32 eigenspace rebuilt in this job reproduces the banked a1 core
at **J = 1.00000 on all 18 layers**, at **0 of 18 byte-hash matches** — which is precisely why the
gate was written on the subspace invariant rather than the hash, since sign and ordering
conventions differ across BLAS builds while the object does not.

| comparison | median J |
|---|---|
| same object, half sample (12 vs 12 fine-tunes) | **0.3070** (per layer 0.182–0.447) |
| each half vs the full 24-core | 0.532 / 0.570 |
| the two different cores (Result 1) | **0.0586** |
| matched-rotation chance floor (p95) | 0.0080 |

Verdict **CEILING-CLEAR**: GB-A's value sits 7× above chance and 5× *below* the same-object
ceiling, so DISTINCT is an object difference. The ceiling is also a standalone finding and a
caution for the genre — the same family at n = 12 reproduces itself only at J ≈ 0.31, the concrete
form of the non-identifiability argued generally by Thomas (2026) — and it prices the ERLANGEN
scoping: a 5-fine-tune core is measurably not this core.

λ-knob rider, which had no column-side artifact anywhere in the corpus before this run:
λ32/λ31 median **1.0071** (1.0021–1.0173), λ33/λ32 median **1.0072** (1.0016–1.0178). No eigengap
at k = 32; the width really is a resolution knob.
Artifact: `gutenberg_gba2_ceiling.json`.

## Result 10. The second-family replication is confirmed; the two-factor law is not. (GB-4)

**AM1B-CONFIRMED.** Fresh independent draws, per-token ΔNLL paired over 98 windows:
**S/C = 5.172 [4.382, 6.068]**, CI excludes 1, upgrading the spectrum-matched control from
exploratory-single-run to confirmed. E/C = 5.516 [4.678, 6.428]; core cheaper 96/98 against
spectrum-matched and 91/98 against energy-matched. The q+k bridge gives 7.617 [6.861, 8.509].

A side benefit worth recording: this verdict is computed on the **same readout as Result 2**
(per-token ΔNLL), so for the first time the two substrates' inversions are expressible in one
unit — **2.90 on O1 against 5.52 on O3** — instead of the nats-versus-perplexity mismatch the
critic pass caught.

**The two-factor surface returns CURVE, and the reason matters more than the token.** The frozen
rule fired through its **auto-CURVE branch**: 33.5% of window-bootstrap replicates were discarded,
above the 20% guard. The cause is a single arm — the weight null space, deletion cost 1.0e-04 nats
and reader gain 2e-05 — which crosses zero under resampling and sits orders of magnitude below
every other point in log(E × G). The point estimate also favours the energy-alone baseline
(Δ = −0.180 in log space), but it is fitted through the same degenerate arm and so is **not**
independent corroboration.

The honest summary is stronger than "the law failed" and weaker than "the law was tested":
**this run does not establish the two-factor law and does not cleanly test it either.** That is a
pre-registration defect of ours — the guard was written to catch "too few usable banks" and caught
one degenerate bank instead. Per house rule it is recorded, not repaired after unblinding; the
repaired rule (pre-exclude any arm whose deletion-cost interval includes zero, before fitting) is
registered as a **forward** pre-registration and deliberately not applied to this data.

Consequence: **reader gain stays descriptive.** The blind reviewer's named path to ENDURING hung
on exactly this arm, and it does not open.
Artifacts: `gutenberg_gb3_verdict.json`, `gutenberg_gb4_surface.json`.

## Blocked, with the unlock named

**GB-9** (the k=8 co-location confirmation, MN-13's registered ladder flip) is
**BLOCKED-WITH-UNLOCK**. The banked MN-13 artifacts carry per-cell rows at k=32 only; the k=8 rung
exists solely as a pooled aggregate, so a held-out split is inexpressible. Established from
container structure alone — no k=8 outcome was read — so the frozen split (hold out the `ocr→vqa`
hop) remains a genuine pre-registration. Unlock: re-run MN-13's k=8 rung with per-cell atlas rows.

Transferable lesson: **banking a pooled contrast for a secondary rung forecloses every later
held-out test of it.** The one thing needed to confirm the program's sharpest forward observation
is the thing that run did not write.

## Against the mission bar

The bar is predictive ∧ novel ∧ practical, all three. **This program does not clear it, and does
not claim to.**

- *Novel*: yes, narrowly — the energy-matched deletion control and the read-side per-energy
  statistic, after the prior-art narrowing above.
- *Predictive*: **no.** GB-2c returned MECHANISM-DIRECTIONAL, not EXPLAINS, and the held-out
  two-factor test returned CURVE — through a guard rather than a clean miss, which means the law
  is neither established nor cleanly refuted. Reader gain remains descriptive.
- *Practical*: **no.** No protection or removal handle is claimed, MN-3 says the band carries no
  transferable probe content, and the one benchmark available has no headroom to detect a
  capability effect either way.

What the program did deliver is a paper that says only what its artifacts support, on named
objects, with its own errors on the record — and a control other people can apply for the cost of
one extra forward pass per arm.
