# BISPEC — execution journal

Live from first freeze (dispositional-journals-always-on). Spec: `2026-07-09_bispec_spec.md`
(+ `§0.5` pre-freeze amendments A1–A6). Branch `science/bispec`, worktree
`../ntm-frozen-gemma-bispec`, based on the `science/regrain` tip (`1c96bd3`).

Every number below resolves to an artifact. Nothing is quoted from prose, including from this
journal's own earlier entries.

---

## E0 — the artifact audit (pre-freeze)

The draft spec was audited against banked artifacts rather than against its parents' prose. Six
defects, folded into `§0.5` as amendments A1–A6. Two of them (A1, A2) would have silently
corrupted the program's central claims.

**What the audit verified and kept.** REGRAIN R1b (B\* is rank 25, removes 25.0 % of the residual
trace; union-energy-matched controls reproduce its damage at B\*/control = 0.91), R9 (consensus
write 2.54× Haar but 22.6× *less* concentrated than the task footprint, top-8 disjoint), R10 (at
matched R² ≈ 0.94, isotropic Gaussian costs +0.45 ppl while a rank-128 removal costs +26.8), R18
(PC1 at +3σ costs −0.5733 VQA vs −0.0317 at −3σ; matched-norm controls 7–25× weaker). BISPEC's
framing — that B_r is not a function of ‖δ‖ and that the live candidates are a feature coordinate
and a sequence coordinate — rests on these and they hold.

**A1 (the serious one).** §8's V1 gate, which licenses every other panel, asked the instrument to
re-detect `U_unt`'s beyond-energy criticality **on ppl**. The `conserved_core` artifact establishes
that criticality on **position-decodability** (0.933 → 0.096 vs the energy-matched null's 0.804 at
matched removed energy 0.464/0.459). On ppl the same artifact records the *opposite* ordering:
`U_unt` +49.14, energy-twin +260. The gate as written fires backwards, and §3's instrument identity
contains no position probe at all. Split into V1a (position, primary) + V1b (ppl, direction
recomputed). This is `reference_fperp_two_objects` re-committed, one program later.

**A2.** Σ is never defined in the spec, yet its eigenbasis is the y-axis of F-S1, F-S2, F-S3,
F-W1 and the Arm W profile. Frozen: centered, BOS-excluded. Under an uncentered second moment the
top eigendirection ≈ the mean direction, so (top band × DC) — exactly where B5 predicts the ppl
dark cells — would be Arm A's mean-shift mechanism in disguise; and REGRAIN R16 puts BOS at 10× the
content-token norm, enough to define the top band by itself. The uncentered convention is retained
as a frozen sensitivity row with two falsifying diagnostics.

**A3.** The cited "Mathematical synthesis — journal-recorded 2026-07-09" parent exists in no branch
and no worktree. The cancellation law it was supposed to supply is stated twice in the spec, in
mutually inconsistent form (§1.1's `1/n_eff` vs B2/F-K2's slope of −½ — the variance and amplitude
scales of the same law). Derived from scratch in `bispec_core`'s module docstring; the phantom
parent is cited nowhere.

**A4.** `damage(g)` has a `g`-independent direct-path term, because the pre-hook site puts δ_t on
the skip connection into the readout at its own position. A bare power law is misspecified.

**A5.** ω means the noise envelope on the add side and the per-position removal fraction on the
delete side; P3's decoherence is a third object. No cross-sign overlap coefficient is defined.

**A6.** REGRAIN already touched its sealed half (R1: 400 items, once). Its own spec §(iv) freezes
"any exposure → re-salt." The audit is executed but its outcome is predetermined: re-salt `bispec|`.

---

## E1 — instrument bug caught before it could run (level-set sampler)

The first form of the level-set tilt, `Q(t) = orth((I + tΣ)Q₀)`, was written on the intuition that
`t > 0` pulls toward high-energy eigendirections and `t < 0` toward low. It does not:
`span((I + tΣ)Q₀) → span(ΣQ₀)` as `|t| → ∞` for **either** sign, because the span is invariant to
the sign of a scalar multiple. `E(t)` is therefore non-monotone and the bisection would have
returned off-constraint subspaces **while reporting success** — a sampler whose failure mode is
silent.

Replaced with the matrix-power tilt `Q(t) = orth(Σ^t Q₀)`, monotone by construction because `Σ^t`
inverts the spectrum for `t < 0` rather than merely rescaling it. Implemented in log-space with a
max-subtraction, since `λ^t` under/overflows at the tail for the tilts this program needs.

Recorded because the class of error matters more than the instance: this is the fourth
"statistic/instrument that could not fail" in this lineage, and the first caught **before** it
produced a number.

---

## E2 — weight-free dry-run: 40/40 green

`results/bispec_dryrun/out/dryrun.json`, r7i.2xlarge, CPU, no weights. One real bug surfaced and
was fixed: `removed_energy_fraction` had transposed einsum subscripts
(`tr(QᵀΣQ)` is `einsum("ai,ab,bi->")`), which raised rather than silently mis-measuring — the
level-set frontier would otherwise have been computed against a broadcast error.

Load-bearing results from the suite:

| check | result | why it matters |
|---|---|---|
| `fit_recovers_planted` | `a = 0.2020` (true 0.20), `p = 0.5045 [0.500, 0.509]` (true 0.5) | the A4 two-term fit is identified |
| `bare_powerlaw_is_biased` | `p_bare = 0.218` | the spec's own fit would have missed B2's predicted band `[0.4, 0.6]` with the truth at its exact centre, and reported "flatter than −½ ⇒ structured routing" |
| `guard_would_have_caught_regrain_R1` | VOID | replaying R1's `em_reproduces` event, the saturation guard fires |
| `level_set_dispersion_nondegenerate` | constrained 2.674 vs unconstrained 2.695 | **the sampler does not collapse dispersion by construction**, so `H_thin-ball` is a reachable observation and not an artifact — the thing most worth checking about my own instrument |
| `coherence_across_decode` | δ identical at prefill pos 0 and decode pos 4 | coherence survives the KV-cache boundary; without the position tracker a "coherent" cell would silently decohere at the first generated token |
| `armK/armA/armW/armV branches_reachable` | every §1.2 branch reachable, mutually exclusive | §12.1's adjudicator-reachability requirement |
| `band_purity_b0..b4` | 0.99999999999 … | pre-mortem (iii), on planted spectra; re-asserted on **real** activations in `bispec_sigma` |
| `matched_per_token_energy` | spread 1.040 across g ∈ {all, 4, 1} | the matched-fidelity premise of the entire coherence contrast |

The `bare_powerlaw_is_biased` row is worth restating plainly: had A4 not been made, Arm K's
headline sweep would have produced a wrong exponent from correct data, and the wrongness would have
been invisible — the curve fits fine, it just answers a different question.

---

## E3 — Gate-0a: Σ, the frozen bands, and the level-set frontier at the real spectrum

`bispec_sigma` on r7i.4xlarge, weight-free, streaming the 20 banked REGRAIN harvest shards
(1 M rows × 2048 dims per site, L0 + L14). Computes both Σ conventions in one pass, freezes the
band edges at cumulative-energy quantiles {50, 80, 95, 99, 100} %, re-asserts injector band purity
on **real** activations, and measures the level-set dispersion frontier at rank 25 across
E ∈ {3, 5, 10, 25} % — V2/V3's calibration, banked before any behavioural cell is read.

It took three runs. Both failures were the instrument refusing to lie, and both produced amendments.

**Failure 1 → A8.** `sample_level_set` asserted at L14: `target_E = 0.25` is outside the reachable
range at rank 25, because **E_max(25) = 0.3072** there — the maximum energy *any* 25 directions can
remove. §8's regime ("rank 25, E = 25 %") is inherited from R1b, whose B\* lives at L0. It is an
L0 statement and does not exist at L14. Ladders are now built per site from that site's own
`reachable_energy_range`.

**Failure 2 → the conditioning fix.** The top rung then asserted at L0: the matrix-power tilt
`Q(t) = orth(Σ^t Q₀)` collapses numerically on a steep spectrum. With `λ₂/λ₁ = 0.055`, at `t = 30`
every subdominant weight is ~1e-38, the QR of a numerically rank-1 matrix returns `e₁` plus 24
columns of round-off, and `E(30)` reports **0.7099** — precisely λ₁'s 0.7022 share of the trace —
instead of approaching `E_max(25) = 0.836`. Replaced by **orthogonal (subspace) iteration**: the
same total tilt in `n_steps` small steps with a QR between each. Dry-run invariant added; it now
reaches 0.97838 against an analytic 0.97838.

### E3.1 — the spectra (banked, 1M rows/site)

| site | λ₁ share of trace | band ranks {50,80,95,99,100}% | E_max(25) | uncentered top₁ vs mean-dir |
|---|---|---|---|---|
| **L0** | **0.7022** | [1, 10, 575, 880, 582] | 0.8362 | 0.9293 |
| **L14** | 0.1031 | [145, 602, 761, 385, 155] | 0.3072 | 0.9463 |

Two things follow immediately. **A2 was necessary**: at both sites the uncentered top eigendirection
aligns ≈0.93–0.95 with the mean direction, so an uncentered Σ would have made the (top band × DC)
cell — the cell B5 predicts is darkest for ppl — a restatement of Arm A's mean-shift mechanism.
And **L0's feature axis is nearly degenerate**: a *single* direction carries 70 % of the centered
residual variance, so its "top band" has rank 1.

### E3.2 — V2/V3: the level set at R1b's operating point is FAT, and B9 misses

Rank 25, 8 draws per rung, dispersion measured two ways.

| site | E | E/E_max | chordal ratio | mean min angle | **energy ratio** |
|---|---|---|---|---|---|
| L0 | 0.03 | 0.036 | 0.9998 | 77.9° | 0.9989 |
| L0 | 0.10 | 0.120 | 0.9993 | 76.7° | 0.9828 |
| **L0** | **0.25** | **0.299** | 0.9962 | 68.2° | **0.8864** |
| L0 | 0.794 | 0.950 | 0.8519 | 2.5° | **0.0031** |
| L14 | 0.05 | 0.163 | 0.9977 | 74.0° | 0.9690 |
| L14 | 0.10 | 0.326 | 0.9894 | 59.2° | 0.8002 |
| **L14** | **0.25** | **0.814** | 0.8728 | 5.8° | **0.0350** |
| L14 | 0.292 | 0.950 | 0.6710 | 0.1° | 0.0089 |

**The frozen rule (`thin_fraction = 0.30`) returns `H_isotropy` at L0's R1b operating point**
(energy ratio 0.8864). §14's **B9 predicted `H_thin-ball` (< 0.3) and MISSES.** R1b's
"direction-free at matched energy" was *not* measured inside a keyhole; the constrained ensemble has
genuine room to differ and did not. The energy law is **strengthened**, not explained away. The ball
does close, but only at E/E_max = 0.95 (alignment 0.9969, min angle 2.5°) — that is V3's domain of
validity, measured rather than argued.

**A7, and why the spec's statistic could not have found this.** The chordal Grassmann diameter reads
0.9962 at L0's E=0.25 and 0.8728 at L14's E=0.25 — an order of magnitude less separation than the
energy metric's 0.8864 vs 0.0350, in exactly the regime that matters. `‖sinΘ‖_F` over 25 angles in
d = 2048 saturates at √25 no matter how hard the constraint binds, because it counts the directions
the draws are *free* in and never asks whether the data lives there. The adjudicating object is the
alignment of the **removed-energy operators** `R_Q = P_Q Σ P_Q`. Fifth "statistic that cannot fail"
in this lineage; the first that was mine, and it was caught by a calibration run before any
behavioural cell existed — which is precisely what §8 was for.

### E3.3 — the observation Arm V did not go looking for

The *same nominal regime* — rank 25, E = 25 % — is fat at L0 and thin at L14. What differs is not
the energy fraction but its position relative to the site's ceiling: E/E_max = 0.299 at L0 against
0.814 at L14. Rescaled by E/E_max the two frontiers nearly coincide (0.886 at 0.299 vs 0.800 at
0.326; 0.0031 at 0.950 vs 0.0089 at 0.950).

That suggests a law with no name yet: **the dispersion of a rank-k, energy-E subspace ensemble
depends to leading order only on E/E_max(k)** — not separately on E, on k, or on the site. It is
computable from the covariance spectrum alone, with **zero forwards**. If true it tells any study,
before it spends a GPU-hour, whether its energy-matched subspace null has room to falsify anything,
and it bounds every em-null this program has issued (CTRLIFACE, ENDOW, GRAIN, REGRAIN).

It is a **hypothesis-to-kill**, not a finding. `bispec_levelset_law` tests it where it can fail:
5 ranks × 7 E/E_max rungs × 2 sites, with a pre-declared collapse statistic (worst within-rung
spread ÷ range the curve traverses) and a named kill — *curves separate by rank or site at matched
E/E_max ⇒ the rank-25 coincidence*. Unreachable rungs are recorded `UNREACHABLE`, never imputed.
Spent from the §15 protected curiosity slice, which is what that slice is for.

---

## E4 — Gate-0b (GPU): green, and its smoke broke a hypothesis and a name

`results/bispec_gate0/out/gate0.json`, g6e.xlarge, L0, 64 discovery items, n_seq=24 smoke ppl.

**Instrument gates, all green.** The ppl instrument reproduces the invcore-FUNC artifact to
**2.9e-5** (22.4258286 vs 22.4258). The band edges reproduce from the banked Σ. The **identity hook
is an exact no-op** — realized R² = 1.0, ΔVQA = 0.0000 — so no later "damage" number contains the
hook's own footprint. `gauss_iid` lands at realized R² = **0.9439**, reproducing REGRAIN R10's
gauss σ=0.2 point exactly. The `bispec|` re-salt (A6) moved 1200 items across the halves.

| cell | realized R² | ΔVQA | ppl(n_seq=24) |
|---|---|---|---|
| identity | 1.0000 | +0.0000 | 20.987 |
| gauss_iid (g=1) | 0.9439 | +0.0104 | 21.933 |
| gauss_g16 | — | +0.0417 | 22.248 |
| gauss_shared (g=all) | — | +0.0521 | **23.215** |
| quant_true | 0.9546 | −0.0990 | 21.711 |
| **quant_permuted** | — | **−0.4583** | **72.949** |
| band0_noise_dc | — | +0.0000 | 20.970 |
| **band0_delete_dc** | — | −0.1198 | **550.576** |

*(Smoke: n=64 items, n_seq=24. Not a cell, not adjudicated. Directions only.)*

### E4.1 — the cancellation law is already visible, and B2's n_eff misses

ppl rises monotonically with the coherence group size: **21.933 (g=1) → 22.248 (g=16) → 23.215
(g=all)**. The sequence axis is alive on the ppl readout.

But the measured attention pool is tiny. **n_eff (inverse participation ratio of the attention rows,
layers ≥ L, seq_len 271): pooled median 3.93, mean 8.0.** §14's **B2 predicted "measured n_eff
10²-ish" and MISSES by a factor of ~25.** PG1's attention is dominated by the BOS sink (REGRAIN R16:
BOS carries ~10× the activation norm), so the routed path can attenuate iid noise by only ≈1/√4.
This bounds the whole coherence effect *in advance*: the shared-vs-iid ppl gap cannot be large,
because there is very little pooling for decoherence to exploit. The measured law will be fit
against 3.93, not against an assumed 10² — which is exactly what pre-mortem (ii) demanded and why
`n_eff` is measured rather than assumed.

### E4.2 — add/delete asymmetry, on the first cell that touched it

Adding noise inside band 0 (the single top eigendirection, 70.22 % of the trace) does essentially
nothing: ΔVQA +0.0000, ppl 20.970 vs the identity's 20.987. **Deleting** the same rank-1 band costs
ppl **550.576** — a 26× blow-up — while moving VQA only −0.1198.

Two readouts, one cell, opposite magnitudes: the ppl surface and the VQA surface are already not the
same object. And the add/delete asymmetry on an identical band is the concrete reason A5 refused to
put ω_add and ω_del on one axis.

### E4.3 — **A9: P2 was never a coherence cell.** The spec named a coordinate it did not vary.

`quant_permuted` is **4.6× MORE** VQA-damaging than `quant_true` (−0.4583 vs −0.0990) and ~50×
worse on ppl (72.949 vs 21.711) — **at identical error marginals** (the dry-run asserts the sorted
error values are bit-identical) and therefore at identical R².

§14's **B3 predicted "permuted quant loses ≥ half its VQA damage (coherence carries it)". It gains
4.6×.** More importantly, §1.2's P2 row named only two branches — *permuted loses damage* and
*permuted ≈ original*. The observed branch was not among them, and scored on the frozen one-sided
coherence rule this large, real, sign-reversed effect would have been recorded as **"no coherence
effect."** That is the same failure family as REGRAIN R1/R12/R18: a rule that cannot express what
happened.

The diagnosis is that P2 does not vary sequence coherence at all:

* **P1 and P3** vary the correlation of the perturbation **across token positions**, at a fixed
  relationship to each token (a Gaussian draw is not a function of the token it lands on).
* **P2** varies the correlation of the perturbation **with the token it lands on**, holding the
  across-position arrangement fixed — every token still receives exactly one error row.

Those are different coordinates. The mechanism is plain once stated: the true quantization error is
the token's own rounding residual, so `x + e(x)` lands exactly on the quantization lattice — a
structured, benign point. The same error bytes dealt to the wrong tokens are generic bounded noise.

**A9 (frozen):** `SEQUENCE_AXIS_CELLS = (P1, P3)` adjudicate the sequence axis. P2 is adjudicated by
`adjudicate_alignment`, **two-sided**, on its own axis — perturbation–token alignment. Arm S carries
the disclosure that its ω coordinate does not span this axis. The program's "bi-spectral" framing is
therefore **incomplete: there are at least three coordinates**, and the third was found by a smoke
cell, not by the theory.

This is the program's own charter working: the framework's kill-tests led, and one of them fired.

---

## E5 — the level-set law: the rank leg holds, the site leg dies

`results/bispec_levelset_law/out/levelset_law.json`, r7i.4xlarge, green. 5 ranks × 7 E/E_max rungs
× 2 sites, 6 draws each. The hypothesis and its kill were declared in the job's own docstring before
it ran: *dispersion depends only on E/E_max(k), not separately on E, on k, or on the site*; kill =
*curves separate by rank or site at matched E/E_max*.

Energy-ratio (constrained mean distance ÷ Haar mean distance), by E/E_max:

| site | k | 0.05 | 0.15 | 0.30 | 0.50 | 0.70 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| L0 | 8 | 0.998 | 0.974 | 0.894 | 0.704 | 0.424 | 0.167 | 0.015 |
| L0 | 25 | 0.997 | 0.973 | 0.887 | 0.681 | 0.379 | 0.115 | 0.003 |
| L0 | 64 | 0.999 | 0.974 | 0.886 | 0.674 | 0.366 | 0.104 | 0.002 |
| L0 | 128 | 1.003 | 0.982 | 0.898 | 0.687 | 0.374 | 0.107 | 0.002 |
| L0 | 256 | 1.013 | 0.995 | 0.912 | 0.703 | 0.389 | 0.117 | 0.002 |
| L14 | 8 | 1.000 | 0.974 | 0.870 | 0.624 | 0.315 | 0.079 | 0.013 |
| L14 | 25 | 1.002 | 0.976 | 0.832 | 0.504 | 0.144 | 0.022 | 0.009 |
| L14 | 64 | 0.985 | 0.995 | 0.863 | 0.485 | 0.099 | 0.017 | 0.006 |
| L14 | 128 | 0.940 | 1.001 | 0.885 | 0.475 | 0.082 | 0.014 | 0.005 |
| L14 | 256 | 0.781 | 0.965 | 0.938 | 0.526 | 0.088 | 0.012 | 0.004 |

**The rank leg holds.** Within L0, the worst spread across k (a 32× span, 8 → 256) is **0.0629**
against a curve range of 0.9963 — a ratio of **0.063**, and **0.029** once the smallest rank (k=8)
is dropped. Within L14 the ratio is 0.237.

**The site leg dies.** At matched E/E_max the two sites' rank-median curves agree at both ends
(0.999 vs 0.985 at 0.05; 0.002 vs 0.006 at 0.95) and diverge in the middle: **|Δ| = 0.280 at
E/E_max = 0.70**, 0.183 at 0.50. The pre-declared kill fires on the site axis.

**What lands.** The strong, elegant form — *a universal function of E/E_max* — is **refuted**. The
surviving statement is narrower and still useful: *within a site*, the dispersion of an
energy-matched rank-k subspace null is a function of `E/E_max(k)` alone, essentially independent of
rank across a 32× span. So one cheap CPU calibration curve per site tells you, at any rank, whether
a planned em-null has room to falsify anything — **with zero forwards** — but the curve must be
measured per site, not assumed universal.

Recorded as-is. Premature unification is this program's named house failure mode (the rank-≈10²
"storage constant"; the "point of no return"), and the elegance of the universal form is precisely
why it was given a kill condition in advance. It hit it.

`E_max(k)` (reachable), banked: L0 {8: 0.790, 25: 0.836, 64: 0.869, 128: 0.891, 256: 0.916};
L14 {8: 0.233, 25: 0.307, 64: 0.396, 128: 0.483, 256: 0.591}.

---

## E6 — Arm V1 (the program gate), in flight

`bispec_v1` on g6e.xlarge, rebuilding `U_unt` from the 24-fine-tune consensus q_proj Gram. Its
transport leg carries a checkable prediction (§ the A1 identity): after residual deletion of
`span(D_γ U_unt)` the q_proj input is orthogonal to `span(U_unt)`, so the position probe read at
that same site must reproduce the native ablation's position-corr. If the two legs disagree, the
identity is wrong and `transport_identity_check` says so.

**Ops.** Three self-inflicted errors, all named in the `aws-pg` skill, all corrected: piping
`pg run` through `tail` swallowed its exit code (gotcha 17), so one stale log was read as a fresh
result; relaunching `g6e.8xlarge` back-to-back hit the 3–7 min G-quota drain window (gotcha 13); and
a CPU relaunch collided with the Standard-quota vCPU held by the law job. 3B jobs now launch on
`g6e.xlarge` (4 vCPU) per the skill's own guidance, and every launch preserves its exit code.

*(status: in flight — results appended on landing)*

---

## E7 — Arm K, and the pattern I did not want to find

Arm K landed green with a 174× ppl gap and printed **`H_spectrum-suffices`, cleared = []**.

The verdict was mine, not the model's. `bispec_k` filed the benign level under family `P1` and the
mid level under `P1g`, so §4.2's *"at both frozen levels"* clause could never be satisfied for P1:
`levels_cleared` maxed at 1 against a threshold of 2. And §4.2 says *"δ_K **per readout**"* — the job
scored only the VQA-effect scale. Both are implementation defects against a rule that never changed;
both were re-run offline against the banked cells with the original adjudication preserved for audit.

Re-adjudicated correctly, the verdict of record is still **`H_spectrum-suffices` on VQA** and
**`H_conditional` on ppl (cleared = [P3])**. P1@mid does not clear on ppl *despite* its 174× mean gap,
because the coherent arm's three draws are **2624.17 / 23.82 / 52.42** — a 110× spread at identical
per-token energy. The mean was never the statistic. The spread is the finding.

### E7.1 — the mechanism the spec assigned is refuted by its own prediction

Attention pooling with the **measured** n_eff = 3.93 must saturate once g ≳ 4: past that point every
position an attention row reads already shares a draw. Measured Δppl:

| g | 1 | 4 | 16 | 64 | 256 | all |
|---|---|---|---|---|---|---|
| Δppl | +5.16 | +6.54 | +10.96 | +19.86 | +99.60 | +900.1 |

It climbs a further **137.7×** past g = 4. And pooling is **direction-blind**: at fixed per-token
energy it predicts every coherent draw to do the same damage. The coherent arm's draw-to-draw spread
is **110.1×**; the independent arm's is **1.23×**, and the coherent spread grows monotonically with g
(1.36 → 2.45 → 4.47 → 16 → 110), exactly as a stream mean-shift norm grows like √g.

### E7.2 — Arm K contained its own mean-shift-free control, and nobody had looked

`P1`-shared **adds** the same vector at every position — a mean shift of the residual stream.
`P3`-shared **removes** the same subspace at every position — equally coherent along the sequence,
but a projection toward `h̄` shifts no mean.

| coherent arm | Δppl ratio vs its matched independent twin |
|---|---|
| P3-shared, rank 64 (no mean shift) | **1.6×** |
| P3-shared, rank 128 (no mean shift) | **2.0×** |
| P1-shared, mid (mean shift) | **174×** (mean); ≥ **4.2×** even weakest-coherent vs strongest-iid |

Every coherent draw beats every independent draw (exact one-sided p = 1/20), so the separation does
not rest on the catastrophic draw. Conservatively — weakest coherent draw against the mean-shift-free
P3 ratio — the mean-shift excess is **2.36×**; on the means it is 97×.

**Mechanism verdict `H_coherence-is-meanshift`.** So: *sequence coherence per se is worth about a
factor of two on ppl and nothing detectable on VQA. The rest of the "coherence axis" is the mean
shift, which is Arm A's mechanism.* Arm K and Arm A are **not independent evidence**, and the
surface's ω = DC column is partly a restatement of its feature axis. The premise is directly measured:
at L0, `frac_positive(⟨x_t, e₁⟩) = 1.000` — every token projects positively on the top
eigendirection, cross-term mean 59.82, alignment 0.8204 with the mean direction.

### E7.3 — three rules of mine that could not fail

This is the entry that matters most.

| rule | how it could not fail | caught by |
|---|---|---|
| A7 · chordal Grassmann diameter | saturates at √k in d = 2048 regardless of the constraint | Gate-0a calibration |
| Arm K · §4.2 "both frozen levels" | benign and mid filed under different families ⇒ `levels_cleared` ≤ 1 vs threshold 2 | a 174× gap labelled `H_spectrum-suffices` |
| Arm A · gain-match `≥ 0.8` | one-sided, unbounded above: a null that **annihilates** the model "reproduces the collapse" | `gain_frac = 3.26`, Δppl = 1e120, all three random controls at VQA = 0 |

All three are **one-sided thresholds with no over-shoot guard**. REGRAIN diagnosed this family three
times in its own instruments (`em_reproduces`, the em-ppl band, the monotone rule) and wrote the
lesson into this program's charter; I then reproduced it three more times while building the program
meant to be careful about it. Every adjudicator now VOIDs on saturation, over-shoot, and dead
controls, and the dry-run replays each event.

The corollary is uncomfortable and worth stating plainly: **the failure mode is not carelessness, it
is the shape of the rule.** A threshold with a floor and no ceiling will eventually be satisfied by
an instrument that has stopped measuring.

### E7.4 — Arm A: two wrong vectors, and the guard that caught the second

Run 1 scaled α by `√λ₁ = 88.8`, making `3σ₁` a vector of norm 266 against a mean residual norm of
~135. Every cell — including all three matched-norm random controls — drove VQA to exactly 0.0000.
`H_mean-shift` fired on a dead grid.

Run 2 rescaled α to fractions of the residual norm (top rung 21%, matching R18's 28.3/135). Verdict
**VOID** on the new over-shoot guard (`gain_frac = 2.14 > 1.25`). Correct refusal — and the
magnitudes explain it: at 21% of norm, `e₁` moves VQA by ≈ 0.02. Nothing collapses.

The error was the **direction**, not only the scale. R18 traverses **PC1 of the B\*-union's
contribution cloud** (σ₁ = 9.4337, banked in `regrain_pipeB/out/f_steer/metrics.json::pca.sigma[0]`),
not `e₁` of the residual covariance (√λ₁ = 88.8). Different vector, different basis, scales 9.4×
apart. Arm A now rebuilds R18's `v₁` exactly as `regrain_f_steer` did — B\* atom list from
`regrain_c_disc`, m=1 dictionary at the median gate-passing seed, contribution cloud over 40k L0 rows,
SVD — with an assert that refuses to run unless σ₁ reproduces 9.4337, and `cos(v₁, e₁)` banked so the
relationship between R18's direction and the site's dominant eigendirection is *measured*. Arm K's
mean-shift result makes that number the interesting one.

### E7.5 — Arm S: the delete-side ω was unsatisfiable as specified

`deletion_envelope("white")` raised by construction. Underneath the typo was a design defect: A5 asked
the modulated delete modes to be mean-square-matched to `dc`, but a removal fraction lives in [0,1],
so nothing modulated can reach the mean-square of `c ≡ 1`. Frozen: `full` (c = 1) is the canonical
band deletion and stands outside the ω contrast; `dc`/`sin`/`white` share `DEL_MS_TARGET = 0.25` and
differ only in how the removal is distributed across positions. White's realized mean-square is
**0.2342**, not 0.25, because clamping shaves its tail — measured and reported, as A5 promised.

Dry-run now **52/52**.

### E7.6 — Arm S: the bands were not energy-matched either

A live Arm S cell reported realized **R² = 0.9999** for `add band0 white a=0.4`, an amplitude that
should have been substantial. `make_hook_band_noise` drew `G ~ N(0, I_k)` and scaled by σ, so per-token
injected energy was **σ²·k** — and at L0 the band ranks are [1, 10, 575, 880, 582]. The bands differed
in injected energy by **582×**, and the surface's feature axis would have been a proxy for band *rank*.
Fixed by normalizing the coefficient vector to the unit sphere. Dry-run 53/53: per-token energy is
64.0 in every band across ranks 1…33.

That is the **second** time a "matched" null was not matched (after Arm A's α scale), and both were
caught by a **realized coordinate** — R² here, ΔVQA there — not by inspection. Reporting realized
coordinates per cell is not bookkeeping.

---

## E8 — the sealed pass, and what it confirmed

`results/bispec_k_sealed/out/metrics.json`. The `bispec|` sealed half, 200 items, **touched once**.
Promoted per §4.2: P1@mid, P3@rank128, P2@Δ0.8 — six cell-types, three draws, per readout.

**Exactly one cell clears, and it is `P3` on ppl**: gap **+7.596**, CI-lo **+5.282**, δ_K 0.2533,
BH p = 1.2e−10 against a threshold of 0.0333. A ratio of ~2×.

Two VQA legs came back **VOID**, and the guard was right to void them: on the effect scale 1.0 *is*
the patch-scrambled dead floor, and the treated arms sat at **4.65** (P1@mid coherent) and **6.22**
(P2@0.8 permuted). Comparing two arms below the floor is the exact event that broke REGRAIN R1's
`em_reproduces`. Written into the guard months later by that lesson, it fired.

And P1@mid — the 174× effect — **fails its own sealed CI** (CI-lo −484.6), for the same reason it
failed on discovery: its coherent draws span 110×. The confirmatory half says what the mechanism tests
said: strip the mean shift and the sequence axis is worth a factor of two, robustly. Leave it in and
you get a large unstable number that no frozen rule will confirm.

**BH disclosure.** The job emits CIs, not p-values; the BH pass over the 6-member family was computed
offline from the artifact's gap/SE by a two-sided normal approximation. That is a gap between the
spec's §9 ("BH q=0.10 within Arm K's promoted sealed family") and the implementation, and it is
recorded rather than papered over. The clearing cell's p is 1.2e−10, so no reasonable multiplicity
correction changes it; the two failing ppl legs (p = 0.170, 0.204) fail before and after correction.

---

## E9 — the gate: `V1_PORT_MISS`, then `V1_GREEN`, and two bugs of mine

V1 landed **`V1_PORT_MISS`** with `transport_identity_holds = False`, against a native leg that
reproduced `conserved_core` on every position anchor (0.9329 / 0.1173 / 0.7649; beyond-energy excess
**+0.6476** vs the parent's +0.708). The control re-detected. The **gate** failed.

**Bug 1 — the ppl clause was cross-object, and I wrote it.** `conserved_core`'s `_InputProject`
registers on `q_proj` **and** `k_proj` of **every layer in `Q_by_layer`**, and
`FUNC_UNT_DPPL_K128 = 49.14` is FUNC's **all-layer** number. V1 ablated **L9 alone** (+7.465). I gated
a one-layer ablation against a multi-layer anchor — *the exact cross-object comparison amendment A1
was written to remove from §8*, reintroduced one amendment later, by the amendment that named it.
A second slip compounded it: the em null was built on the **text-block probe features** where the
parent uses the **all-position** `q_proj`-input Gram, making mine ~200× gentler (+1.2 ppl vs +260).

**V1r settles it to three decimals.** All-18-layer `U_unt` ablation: **Δppl = 49.138** against
**49.14**. `E(U_unt)` on the parent's Gram: **0.4636** against **0.464**. `port_certified = True`,
`transport_certified = True`, **`V1_GREEN`**.

**Bug 2 — the transport identity is refuted, by the check written to catch it.**
`make_hook_band_deletion` removes `UUᵀ(x − h̄)`, so `x′ − h̄ ⊥ span(U)` but **`x′ ⊥̸ span(U)`** — it
leaves `P·h̄` behind. `_InputProject` performs a *pure* projection. Repairing the operator moved the
transported position-corr from 0.8641 to **0.4723**, but `holds` is **still False** (native 0.1173).

The prediction was too strong, and its failure is the finding:

> **Orthogonality transports exactly; the ablation does not.** `x′ ⊥ span(D_γU) ⟹ z′ ⊥ span(U)`, with
> the per-token rms dropping out. But the native cell computes `z − UUᵀz` (rest of `z` untouched),
> while the transported cell computes `γ ⊙ (x − P_{D_γU}x)/rms(x′)` — the same complement, a
> *different point*, and a different removed energy in its own metric (**0.1035** on the residual vs
> **0.4636** on the q/k-input Gram).
>
> **An exact subspace transport does not transport the intervention.**

This bounds every "carry a named subspace to another site and ablate it there" move this program
makes, including Arm S's named rows and §5.1's `U_unt` row. It is a *result* only because the
identity was written as a **checkable prediction**. Asserted, it would have contaminated every
named-row claim silently.

The residual-site instrument nonetheless does its job: `U_res` deletion drives pos-corr
0.9329 → 0.4723 while three level-set twins at the **same measured removed energy** sit at
0.894 / 0.906 / 0.900 (excess **+0.4278**), with twin energy-alignment to `U_res` of **0.008** — ample
room to differ, and they did not.

**V1b is not adjudicated.** `conserved_core`'s "+49.14 vs +260" is an all-layer pair; at matched
L9-only scope the ordering inverts (`U_unt` +7.465 vs em +1.147). Same class of error as bug 1, named
rather than scored.

---

## E10 — Arm W had no matched null, and its headline evaporates without one

W computed all 25 profiles and then died in `json.dump` (tuple keys echoed into the verdict). The
science was intact in the log:

| L9 | band0 | band1 | band2 | band3 | band4 |
|---|---|---|---|---|---|
| `q_proj` write profile | **0.0027** | 0.0031 | 0.2097 | 0.3937 | 0.3908 |
| NTK reference (band energy) | **0.6284** | 0.1719 | 0.1498 | 0.0400 | 0.0100 |

The consensus write puts essentially **nothing** on the direction carrying 63 % of the input variance.
A spectacular `H_offset` — the lazy-training prediction destroyed.

Then: bands 2–4 hold **2037 of 2048 dimensions**. A Haar-random ΔW places ≈99.5 % of its Frobenius
energy there *by construction*. L0 `gate_proj` measures `[0.0033, 0.0478, 0.2792, 0.3476, 0.3220]`
against `rank/d = [0.0005, 0.0049, 0.2810, 0.4300, 0.2840]`. Nearly the same curve.

**Two questions need two references**, and Arm W shipped with one:

* vs **band energy** (`lazy_training_reference`) → *is the write DATA-ALIGNED?* (NTK / lazy)
* vs **band dimension** (`random_write_reference`) → *is the write STRUCTURED AT ALL?*

"The write avoids the data's top eigendirection" is a finding only if a **random** write does not
avoid it by the same margin. `adjudicate_write_structure` now carries `H_write-isotropic` as a
**reachable branch that voids the `H_offset` reading outright**, and the dry-run (57/57) pins that a
Haar-random ΔW lands on the dimension fractions `[0.0148, 0.035, 0.107, 0.335, 0.508]` and that the
two references are separable.

Eighth rule in this program that could not mean what it said; **fifth that was mine**. Caught by
reading a profile against a *rank column* rather than against its intended reference — the same move
that caught A7 (reading a diameter against an ambient dimension) and A9 (reading a permutation
against its own marginals).

---

## E11 — ops: the HF Xet wedge

Two jobs (`bispec_v1` run 1, `bispec_w` run 2) stalled indefinitely inside
`huggingface_hub.file_download.xet_get`, printing `Fetching 3 files: 33%` and never advancing. The
wedge presents as a **healthy** job: instance `running`, 30 s log streamer keeps `job.log` seconds
fresh, `STATUS` never appears, instance never dies. `pg watchdog` cannot see it — it is neither
COMPLETE, FAILED, nor STALLED. It burns the full `--budget-min`.

Detected by comparing *log-content progress* against wall clock: W sat at 21/24 for ~50 min while a
sibling job raced 0 → 20. `HF_HUB_DISABLE_XET=1` forces the plain HTTP path; both jobs then ran
normally. Recorded in `memory/reference_hf_xet_wedge.md`.

---

---

## E12 — closing: what the program actually is, in one paragraph

The spec proposed a two-axis surface and two leads, and expected the axes to be independent and the
leads to be different. It got: a **third** axis nobody named (perturbation–token alignment); the loud
part of the second axis turning out to be a restatement of the first (mean shift); the small, quiet
part of the second axis being the only thing that survives a sealed confidence interval; and the two
leads turning out to be genuinely different objects, with the author's favoured explanation for lead 1
refuted by the control built to give it the first chance to win. Six of nine resolved predictions are
misses. That is the grid earning its keep.

And the finding with the longest half-life is about the instruments, not the model. **Eight rules in
this program could not fail or could not mean what they said, and five were the author's own**: a
diameter that saturates at √k; a "both frozen levels" clause whose levels lived under different family
keys; a matched-null threshold that was one-sided and unbounded above, so a null that annihilated the
model "reproduced the collapse"; a routing branch whose enabling measurement was never taken; a ppl
anchor that compared a one-layer ablation to an all-layer constant; and a write profile with no
random-ΔW reference, so "the write avoids the data's top eigendirection" could not be distinguished
from "2037 of 2048 dimensions are not the top one."

Four of those share one shape — **a floor with no ceiling**. Two share another — **a comparison across
objects**. Both shapes were named in this program's own charter, by REGRAIN, three studies earlier.
The lesson is not that one must be more careful. It is that *the rule's shape decides whether care is
possible*: a threshold with no ceiling will eventually be satisfied by an instrument that has stopped
measuring, and a constant lifted from another study's table will eventually be compared to something
it never described. Every adjudicator here now VOIDs on saturation, over-shoot, and dead controls; the
weight-free dry-run replays each event; and every "matched" null now ships beside the realized
coordinate that proves it matched.

---

## E13 — post-closeout audit note (2026-07-10, reviewing session; disclosed, nothing backdated)

An independent audit of the closed workstream against the tree found three items:

1. **Freeze tags were never created.** Spec §0 requires per-arm `bispec-<arm>-freeze-<date>`
   tags + SHA + UTC; no such tag exists and no freeze SHA was journaled. What DID hold: the
   §0.5 amendments and every adjudication rule were committed in code before their runs, the
   sealed half was touched once, and the journal is contemporaneous — so the blind is
   reconstructible from the commit history, but through archaeology rather than through the
   anchor the spec promised. **No retroactive tags are created** (that would fabricate freeze
   provenance); this note is the record. Successor rule: the driver refuses to launch an arm
   whose freeze tag does not exist — the same could-not-fail repair this program applied to
   its adjudicators, applied to its own process.
2. **Index/result tally desync, fixed in this commit.** The RESEARCH_INDEX entry said "Six
   rules … THREE the author's own" while the result doc + journal closeout say eight/five.
   The index now mirrors the authority doc (the enumerated six are the sharpest instances).
   Same defect class as the COMWRITE registry desync and REGRAIN E17.
3. **Stale B8 grid row, fixed in this commit.** The §14 grid still read "in execution" for B8
   after R14 landed and the miss-tally already counted it.

Verified before edit: sealed table values (P3 gap +7.596, CI-lo +5.282, BH p 1.2e-10), the P1
draw triplet, n_eff = 3.93, Arm A's gain_frac = 0.0042 and |cos(v1,e1)| = 0.1273, V1r's wiring
anchor 49.138, and Arm W's dual-reference numbers — all reproduce from the result doc's cited
artifacts. No verdict changes.
