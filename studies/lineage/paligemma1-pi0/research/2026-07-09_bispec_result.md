# BISPEC — results: the susceptibility surface has three axes, not two, and the energy law survives its own kill-test

**Status:** IN EXECUTION. Written as arms land; every number is recomputed from its `metrics.json`
and cited inline. Spec `2026-07-09_bispec_spec.md` (+ `§0.5` pre-freeze amendments A1–A9); journal
`2026-07-09_bispec_journal.md` (E0–…); branch `science/bispec`, based on the `science/regrain` tip
`1c96bd3`.

Model: PaliGemma-1 (`google/paligemma-3b-pt-224`, 18L, d=2048), **eager**. All numbers PG1. No
Gemma-2 contrast. Items re-salted `bispec|` (A6).

---

## Summary

BISPEC set out to measure a two-coordinate surface — *where in feature space* × *where along the
sequence* — and to adjudicate two leads inside it. Before any surface cell ran, the program's own
integrity arm and Gate-0 returned four results that reshape the question.

1. **The spec's V2 statistic could not report the thing it was for.** The chordal Grassmann diameter
   of an energy-constrained rank-25 ensemble reads **0.9962×** the unconstrained one at L0's
   E = 25 %. That is not a fat level set; it is `‖sinΘ‖_F` over 25 angles in d = 2048 saturating at
   √k regardless of the constraint. Re-weighted by the energy it removes (`R_Q = P_Q Σ P_Q`), the
   same ensemble reads **0.8864** — and at L14 the two metrics read 0.8728 vs **0.0350**. Fifth
   "statistic that cannot fail" in this lineage, and the first that was the author's own (A7).
2. **Measured properly, R1b's energy law survives its kill-test and is strengthened.** At REGRAIN
   R1b's operating point the level set is **fat** (energy ratio 0.8864 ≫ the frozen 0.30). §14's
   **B9 predicted `H_thin-ball` and MISSES.** "Direction-free at matched energy" was *not* an
   artifact of a keyhole: the constrained draws had room to differ and did not. The ball closes only
   at E/E_max ≈ 0.95, which is the law's measured domain of validity (V3).
3. **The surface has at least three axes.** Gate-0b measured token-permuted quantization error to be
   **4.6× MORE** VQA-damaging than the true error (−0.4583 vs −0.0990) and ~50× worse on ppl, at
   **identical error marginals** and identical R². §14's **B3 predicted the opposite** and §1.2's
   branch table contained neither outcome. P2 never varied sequence coherence: it varied whether the
   perturbation is a **function of the token it lands on**. That is a third coordinate, orthogonal to
   both the feature band and the sequence mode (A9).
4. **The curiosity slice returned a partial kill.** The dispersion of an energy-matched rank-k
   subspace null is a function of `E/E_max(k)` alone **across a 32× rank span** (spread ÷ range =
   **0.063** at L0) — but **not across sites** (|Δ| = **0.280** at E/E_max = 0.70). The elegant
   universal form is refuted; the per-site form survives and costs zero forwards.

Two structural facts underwrite all of it. At **L0 a single eigendirection carries 70.22 % of the
centered residual trace**, so the surface's feature axis is one direction, then nine, then hundreds.
And at both sites the **uncentered** top eigendirection aligns 0.93–0.95 with the mean direction —
which is why Σ had to be centered (A2), or the (top band × DC) cell would have been Arm A's
mean-shift mechanism in disguise.

---

## Setup

Sites L0 (primary) and L14 (secondary), hook = residual entering `layers[L]`, all positions, eager.
Readouts: VQA soft-acc (per-item bootstrap CIs, dead-model floor from patch-scrambled images) and
blank-image wikitext ppl at **n_seq = 120**, program-frozen. Σ = **centered covariance, BOS excluded**
from the estimate, perturbations applied at every position (A2); the uncentered second moment is
banked as a frozen sensitivity row.

**Nine pre-freeze amendments (§0.5)** were forced by auditing the draft against banked *artifacts*
rather than its prose. Two (A1, A2) would have silently corrupted the program's central claims; two
(A7, A9) were forced by the program's own calibration and smoke cells after the audit. Each is
reported below as a result in its own right where it changed a meaning.

---

## Results

### R1 — Gate-0: the instrument reproduces its anchors, and the identity hook is a bit-level no-op

`results/bispec_gate0/out/gate0.json` (g6e.xlarge, L0).

| gate | measured | anchor |
|---|---|---|
| blank-image ppl (n_seq=120) | **22.4258286** | invcore-FUNC 22.4258 (Δ = 2.9e-5) |
| identity hook | realized R² **1.0000**, ΔVQA **+0.0000** | must be an exact no-op |
| `gauss_iid` (σ = 0.2·rms) | realized R² **0.9439** | REGRAIN R10's gauss row, 0.9439 |
| band edges | reproduce from the banked Σ | — |
| `bispec\|` re-salt (A6) | 1200 items reassigned | REGRAIN's sealed half was touched (R1, 400 items) |

The identity row is not a formality: had the hook perturbed the forward at σ = 0, every later
"damage" number would have contained the hook's own footprint.

### R2 — **The feature axis at L0 is one direction.** A2 was necessary, and it is falsifiable

`results/bispec_sigma/out/sigma.json`, 1 M rows/site, fp64, streamed.

| site | λ₁ / trace | band ranks {50,80,95,99,100}% | E_max(25) | uncentered top-1 vs mean direction |
|---|---|---|---|---|
| **L0** | **0.7022** | [1, 10, 575, 880, 582] | 0.8362 | **0.9293** |
| L14 | 0.1031 | [145, 602, 761, 385, 155] | 0.3072 | **0.9463** |

The right-hand column is the falsifiable half of A2. Under an **uncentered** second moment the top
eigendirection is very nearly the mean direction (0.93 / 0.95), so the (top band × DC) cell — exactly
where §14's B5 predicts the ppl surface is darkest — would have been a restatement of Arm A's
mean-shift mechanism rather than an independent measurement. Under the frozen **centered**
convention it is not. The two bases differ by 13.2° at top-band rank at L0.

### R3 — **A7: the chordal Grassmann diameter cannot report thinness**, and the metric that can

Same artifact, rank 25, 8 draws/rung, both metrics reported.

| site | E | E/E_max | chordal ratio | mean min angle | **energy ratio** |
|---|---|---|---|---|---|
| L0 | 0.03 | 0.036 | 0.9998 | 77.9° | 0.9989 |
| L0 | 0.10 | 0.120 | 0.9993 | 76.7° | 0.9828 |
| **L0** | **0.25** | **0.299** | 0.9962 | 68.2° | **0.8864** |
| L0 | 0.794 | 0.950 | 0.8519 | 2.5° | **0.0031** |
| L14 | 0.10 | 0.326 | 0.9894 | 59.2° | 0.8002 |
| **L14** | **0.25** | **0.814** | 0.8728 | 5.8° | **0.0350** |
| L14 | 0.292 | 0.950 | 0.6710 | 0.1° | 0.0089 |

> **Instrument result (novel, transferable).** *The chordal Grassmann metric saturates in high ambient
> dimension and cannot adjudicate energy-matched subspace nulls.* `‖sinΘ‖_F` over k principal angles
> is bounded by √k, and reaching a target energy only requires tilting a small component of each
> frame onto the top eigendirections; the remaining ≈ k−1 directions stay near-orthogonal between
> draws. It counts the directions the draws are *free* in, and never asks whether the data lives
> there. R1b's question — *at matched removed energy, does WHICH directions are removed matter?* — is
> adjudicated by the alignment of the **removed-energy operators** `R_Q = P_Q Σ P_Q`, a true cosine by
> Cauchy–Schwarz, computable in k×k. At L14's E = 25 % the two metrics disagree by a factor of 25.

### R4 — **V2/V3: `H_isotropy` at R1b's operating point. B9 MISSES, and the energy law strengthens**

The frozen rule (`thin_fraction = 0.30`) applied to the energy metric returns **`H_isotropy`** at
L0's rank-25, E = 25 % cell (0.8864). §14's **B9 predicted `H_thin-ball` (< 0.3)**.

R1b's "direction-free at matched energy" was therefore **not** a geometric artifact: the
energy-constrained ensemble had genuine room to differ — draws share only ~11 % of their
removed-energy operator — and the behaviour did not distinguish them. The energy law is
**strengthened**, not explained away.

**V3, the domain of validity, measured rather than argued.** The ball does close: at
E/E_max = 0.95 the energy ratio falls to 0.0031 (L0) / 0.0089 (L14) and the mean smallest principal
angle to 2.5° / 0.1°. So *"at matched energy, direction does not matter"* is a **high-E/E_max
statement**, and near the ceiling the level set degenerates to a point (the exact top-k eigenbasis),
where the claim is vacuous rather than false.

### R5 — the curiosity slice: the rank leg of the level-set law holds; the site leg dies

`results/bispec_levelset_law/out/levelset_law.json`. Hypothesis and kill declared before the run.

**Rank collapse (within site).** Worst spread across k ∈ {8,…,256} at matched E/E_max, ÷ the range
the curve traverses: **0.063 at L0** (0.029 excluding k=8), 0.237 at L14.

**Site collapse.** Rank-median curves agree at both ends (0.999 vs 0.985 at E/E_max = 0.05; 0.002 vs
0.006 at 0.95) and diverge in the middle: **|Δ| = 0.280 at E/E_max = 0.70**, 0.183 at 0.50.

**Verdict: the strong form is refuted on its site leg.** What survives: *within a site*, the
dispersion of an energy-matched rank-k subspace null is a function of `E/E_max(k)` alone,
essentially rank-free across a 32× span. One cheap CPU calibration curve per site then tells any
study, at any rank, whether its em-null has room to falsify anything — **with zero forwards**. The
curve must be measured per site, not assumed universal.

Recorded as-is. Premature unification is this program's named house failure mode, and the elegance of
the universal form is exactly why it was given a kill condition in advance. It hit it.

### R6 — **A9: the perturbation–token alignment axis.** The surface has three coordinates, not two

Gate-0b, L0, 64 discovery items, n_seq=24 smoke ppl (directions only; the adjudicated cells are Arm K's).

| cell | ΔVQA | ppl(24) |
|---|---|---|
| quant_true (Δ = 0.8·rms) | −0.0990 | 21.711 |
| **quant_permuted** (identical marginals) | **−0.4583** | **72.949** |

The dry-run asserts the two arms' error values are bit-identical as multisets, so R² is matched. §14's
**B3 predicted permuted quantization would lose ≥ half its VQA damage.** It gains **4.6×**.

§1.2's P2 row named exactly two branches — *permuted loses damage* (⇒ coherence carries quant's bite)
and *permuted ≈ original* (⇒ marginal structure is the object). The observed branch was in neither.
Scored on the frozen one-sided coherence rule, this large real effect would have been recorded as
**"no coherence effect."** Same failure family as REGRAIN R1's `em_reproduces`, R12's band, R18's
monotone rule — a rule that cannot express what happened.

**The diagnosis.** P1 and P3 vary the perturbation's correlation *across* token positions at a fixed
relationship to each token. P2 varies its correlation *with the token it lands on*, holding the
across-position arrangement fixed — every token still receives exactly one error row. The mechanism
is plain once stated: the true quantization error is the token's own rounding residual, so `x + e(x)`
lands **on the quantization lattice**, a structured point; the same bytes dealt to other tokens are
generic bounded noise.

> **Result.** *Whether a perturbation is a function of the token it is applied to is a coordinate of
> behavioural susceptibility, distinct from where its power sits in feature space and from how it is
> arranged across the sequence.* The program's "bi-spectral" framing is incomplete. The third axis was
> found by a Gate-0 smoke cell, not by the theory.

A9 (frozen): `SEQUENCE_AXIS_CELLS = (P1, P3)` adjudicate the sequence axis; P2 is adjudicated
two-sided on its own axis; Arm S discloses that ω does not span it.

### R7 — n_eff is 3.93, not 10²: the coherence effect is bounded in advance

Gate-0b, attention rows of every layer ≥ L, seq_len 271: **pooled median n_eff = 3.93** (mean 8.0),
where `n_eff(q) = 1/Σ_t w_qt²`. §14's **B2 predicted "measured n_eff 10²-ish" and MISSES by ~25×.**

PG1's attention is dominated by the BOS sink (REGRAIN R16 measures BOS at ~10× content-token
activation norm). Attention pools over ≈4 effective positions, so the routed path can attenuate iid
noise by at most ≈1/√4. **This bounds the entire shared-vs-iid effect before Arm K runs**, and it is
precisely why pre-mortem (ii) required n_eff to be measured rather than assumed. The cancellation law
is fit against 3.93.

The first cells agree with that bound: at matched benign fidelity (realized R² = 0.944) the iid arm
costs Δppl +0.803/+0.818 while the shared arm costs +4.777/+1.536 — a real gap, with a wide coherent
band because a fully coherent cell is a single direction per draw.

### R8 — instrument bugs caught before they produced a number

Four, all in code written for this program, all caught by a gate rather than by a reviewer:

1. `removed_energy_fraction` had transposed einsum subscripts (`tr(QᵀΣQ)` is `einsum("ai,ab,bi->")`).
   It raised rather than mis-measured.
2. `principal_angles` returned angles **descending**, so `grassmann_diameter`'s documented "max angle"
   was the minimum. Caught because Gate-0a reported a 77.9° *largest* principal angle between Haar
   draws, where the largest must sit at ≈90°.
3. The level-set tilt `Q(t) = orth((I + tΣ)Q₀)` is **not monotone in t** — `span((I + tΣ)Q₀) → span(ΣQ₀)`
   as `|t| → ∞` for *either* sign — so the bisection would have returned off-constraint subspaces
   **while reporting success**. Replaced by a matrix power; that in turn **collapses to rank 1** on
   L0's steep spectrum (`λ₂/λ₁ = 0.055` ⇒ `λ₂^30 ≈ 1e-38`), reporting `E(30) = 0.7099` = exactly λ₁'s
   share of the trace. Replaced by **orthogonal (subspace) iteration**, which reaches 0.97838 against
   an analytic 0.97838.
4. `make_hook_subspace_removal(per_token=True)` did a CPU fp64 QR of (2048×k) **per token per
   forward** — ~60 000 QRs on a single ppl cell. Replaced by a precomputed device-side pool, with the
   period disclosed and pinned by an invariant.

The weight-free dry-run is **49/49 green** and now pins each of these, plus the claim that the
chordal metric saturates where the energy metric does not, plus the reachability and mutual
exclusivity of every §1.2 branch — including the A9 branch the spec never wrote.

### R9 — Arm V1 (the program gate) — *in execution*; the probe port is certified

A first V1 run crashed on a bf16/float32 dtype mismatch inside `_InputProject` **after** rebuilding
the 24-fine-tune consensus Gram. Before it died it certified the probe port:
baseline **pos_corr = 0.9329** against `conserved_core`'s **0.933**, shuffled-label control 0.0148,
and ppl 22.4258. `U_unt` is now banked immediately after the Gram build so a later crash cannot
discard the expensive half of the job. Re-running.

### R10 — **Arm K: the sequence axis is real and small. The large "coherence" effect is a mean shift**

`results/bispec_k/out/metrics.json` (200 discovery items, `bispec|` half, n_seq=120) and
`results/bispec_cohalign/out/cohalign.json` (re-adjudication + mechanism, zero new forwards).

**Verdicts of record.** VQA readout: **`H_spectrum-suffices`**. ppl readout: **`H_conditional`**,
cleared = [P3].

**Two implementation defects in the frozen rule, both disclosed, neither a rule swap.**
(i) `bispec_k` filed the benign level under family `P1` and the mid level under `P1g`, so §4.2's
*"at both frozen levels"* clause could never be satisfied for P1 — `levels_cleared` maxed at 1
against a threshold of 2. (ii) §4.2 says *"δ_K **per readout**"*; the job scored only the VQA-effect
scale. Both are re-run offline against the banked cells, with the original adjudication block
preserved for audit. **The rule is unchanged.** It is the fourth "statistic that could not fire" in
this lineage and the second authored by this program.

**The data** (L0, matched per-token energy ⇒ matched realized R²):

| pair | coherent | independent | Δppl ratio | clears (ppl) |
|---|---|---|---|---|
| P1 @ benign (R²=0.944) | +2.72 | +0.74 | 3.7× | **yes** |
| P1 @ mid (R²=0.776) | +900.1 | +5.16 | 174× | **no** (CI-lo −484.6) |
| P3 @ rank 64 | +4.50 | +2.89 | 1.6× | **yes** |
| P3 @ rank 128 | +14.98 | +7.39 | 2.0× | **yes** |

P1@mid fails its own rule despite a 174× mean gap, because the coherent arm's three draws are
**2624.17 / 23.82 / 52.42** — a 110× spread at identical per-token energy. The mean is not the
statistic; the spread is the finding.

> **R10a — the spec's mechanism for the sequence axis is refuted by its own prediction.**
> Attention pooling with the **measured** `n_eff = 3.93` must SATURATE once `g ≳ 4`: past that point
> every position an attention row reads already shares a draw. Measured Δppl:
> `+5.16 (g=1) · +6.54 (g=4) · +10.96 (g=16) · +19.86 (g=64) · +99.60 (g=256) · +900.1 (g=all)`.
> It climbs a further **137.7×** past `g = 4`. Pooling cannot do that.

> **R10b — pooling is direction-blind; the effect is not.** At fixed per-token energy, pooling
> predicts every coherent draw to do the same damage. The coherent arm's draw-to-draw spread is
> **110.1×**; the independent arm's is **1.23×**. The spread grows monotonically with g
> (1.36× → 2.45× → 4.47× → 16× → 110× at g = 4, 16, 64, 256, all), exactly as the stream mean-shift
> norm grows like √g. (This is the test that carries the claim; the rank correlation with
> `|cos(δ̄, e₁)|` is underpowered at n = 9: ρ = 0.33, CI [−0.40, 0.87].)

> **R10c — Arm K contains its own mean-shift-free coherence control, and it is small.**
> `P1`-shared **adds** the same vector at every position — a stream mean shift. `P3`-shared
> **removes** the same subspace at every position — equally coherent along the sequence, but a
> projection toward `h̄` induces **no mean shift**. Sequence coherence per se buys **1.6–2.0×** on
> ppl (both ranks clear their frozen rule). Adding a coherent *constant* buys 174× on the mean, and
> ≥ 4.2× even comparing the **weakest** coherent draw to the **strongest** iid draw (exact one-sided
> p = 1/20; every coherent draw beats every independent draw).

**Mechanism verdict: `H_coherence-is-meanshift`.** Conservatively — using the weakest coherent draw
rather than the unstable mean — the mean-shift excess over mean-shift-free coherence is **2.36×**;
on the means it is 97×. Either way:

> **Arm K's "sequence axis" and Arm A's mean-shift mechanism are not independent evidence.** A shared
> additive draw is a mean shift. The surface's `ω = DC` column is therefore partly a restatement of
> its feature axis, `P1`'s shared arm requires a norm-coherence control, and the honest statement of
> the second axis is **P3's**: coherence along the sequence, *holding the mean fixed*, is worth about
> a factor of two on ppl and nothing detectable on VQA.

The premise is directly measured at L0 (Arm A telemetry): `frac_positive(⟨x_t, e₁⟩) = 1.000` — every
token has a strictly positive projection on the top eigendirection — with cross-term mean 59.82 and
alignment 0.8204 with the mean direction. A coherent draw that lands near `e₁` is a mean shift along
a direction the data already fully occupies.

### R10d — A9 confirmed on the discovery set, and it is amplitude-gated

| Δ (× rms) | aligned ΔVQA | permuted ΔVQA | aligned Δppl | permuted Δppl | verdict |
|---|---|---|---|---|---|
| 0.4 | −0.013 | −0.014 | −0.00 | +0.23 | `H_alignment-inert` |
| 0.8 | −0.147 | **−0.450** | +0.68 | **+19.56** | `H_alignment-matters` (aligned **less** damaging) |

The alignment axis exists but only above a quantization step where the lattice structure matters.
At Δ = 0.4·rms the corruption's marginals are the whole story; at Δ = 0.8·rms they are not.

### R11 — Arm S (the surface) — *pending*

### R12 — Arm A (the asymmetric direction) — *pending*

### R13 — Arm W (the write–read–data triangle) — *in execution*

---

## §14 prediction grid — filled as results land

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| B1 | K/P1 | shared ≫ iid on ppl (≥10× at matched R²); VQA gap smaller | 174× on the mean, but CI-lo −484.6; the weakest coherent draw still beats the strongest iid by 4.2× | **HIT on magnitude, FAILS its own frozen rule** |
| B2 | K/P1g | fit exponent ∈ [−0.6,−0.4]; **measured n_eff 10²-ish** | n_eff pooled median **3.93**; the sweep does not saturate past g≈4, so the pooling law itself is refuted | **MISS** (both legs) |
| B3 | K/P2 | permuted quant loses ≥ half its VQA damage | permuted is **3.1× worse** at Δ=0.8; inert at Δ=0.4; the cell was mis-named (A9) | **MISS** |
| B4 | K/P3 | per-token subspaces ≪ shared at matched rank+energy | shared/per-token = **1.6×** (r64), **2.0×** (r128); both clear on ppl | **HIT, small** |
| B5 | S | disjoint support; overlap < 0.3 | pending | — |
| B6 | S named rows | U_unt row separates from its band twin | in execution (V1) | — |
| B7 | A | **H_mean-shift** — gain cell reproduces ≥0.8 of the collapse | first run VOID (grid saturated: α was 200% of the residual norm); re-running. Arm K's independent evidence already favours the mean shift | pending |
| B8 | W | **H_stratified** | in execution | — |
| B9 | V2 | **H_thin-ball** — 25%-energy diameter < 0.3× unconstrained | energy ratio **0.8864** ⇒ `H_isotropy` | **MISS** |
| B10 | V3 | direction-dependence reappears at E ≤ 5% | the ball closes at **high** E/E_max (0.95), not low E | **MISS (inverted)** |
| B11 | V1 | positive control re-detects, gate green first try | in execution | — |
| B12 | program | both axes live; lead 1 = mean-shift; lead 2 = stratified offset; headline = the surface | the surface has **three** axes; the third was unpredicted; and the DC column of the second is largely the mean shift, so the two "axes" are not independent | partially resolved |

Misses stay visible. Of the seven legs resolved so far, **four are misses** (B2, B3, B9, B10) and
B10 is inverted: direction-dependence returns at *high* E/E_max, where the level set degenerates —
not at low E, where it is fattest. B1 is the sharpest: its magnitude prediction lands and its own
frozen rule rejects it, because the effect it predicted is carried by draw-to-draw variance rather
than by a stable mean.

---

## What we do not know

* Whether the sequence axis survives its sealed pass (Arm K, `bispec|` sealed half, one exposure).
* Whether the residual-site instrument re-detects `U_unt`'s beyond-energy criticality, and whether the
  exact transport `orth(D_γ U)` reproduces the native ablation on the position probe. Until V1 lands,
  **no surface cell is interpreted**.
* Whether the alignment axis (A9) is quantization-specific or general. The obvious next probe —
  permuting *any* structured error against its own token — is named here and not run.
* Whether the per-site level-set curve is predictable from a single spectral summary (participation
  ratio, or `E_max(k)` itself). The site leg died; what replaces it is unmeasured.
