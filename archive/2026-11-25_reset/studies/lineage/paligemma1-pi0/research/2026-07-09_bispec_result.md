# BISPEC — results: three axes, not two; the big "coherence" effect is a mean shift; R18's direction is not

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Status:** COMPLETE. Every arm landed; every number is recomputed from its `metrics.json` and cited
inline. Spec `2026-07-09_bispec_spec.md` (+ `§0.5` pre-freeze amendments A1–A9); journal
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

5. **The write is data-aligned in direction and 200× short of the lazy-training prediction.** Against
   the NTK reference (band energy) the consensus write over 24 fine-tunes puts 0.0027 of its energy on
   the direction carrying 63 % of the input variance — `H_offset`, everywhere. Against a **Haar-random
   ΔW** (band dimension) the same write is **enriched 4.5–251×** on that band — `H_write-structured`,
   everywhere. Both are true, and the arm shipped with only the first reference.

6. **The two "axes" the spec named are not independent, and the two "leads" are not the same object.**
   Arm K's headline — coherent noise costs 174× the ppl of independent noise at matched fidelity — is
   **not attention pooling** (the measured `n_eff = 3.93` demands saturation past `g ≈ 4`; the sweep
   climbs a further 137.7×) and is **not direction-blind** (coherent draws of identical energy span
   110×, independent draws 1.23×). Arm K's own mean-shift-free coherent arm — `P3`-shared, which
   removes a fixed subspace rather than adding a fixed vector — buys only **1.6–2.0×**. So sequence
   coherence *per se* is worth about a factor of two, and the rest of the "sequence axis" is a
   **stream mean shift**, i.e. a statement about the feature axis.
   Yet **Arm A refutes the mean shift for its own object**: the gain-matched null reproduces 0.4 % of
   R18's collapse, and R18's direction is nearly **orthogonal** to Σ's top eigendirection
   (`|cos| = 0.1273`). Two mechanisms, two directions. The program was one measurement from unifying
   them wrongly.

Two structural facts underwrite all of it. At **L0 a single eigendirection carries 70.22 % of the
centered residual trace**, so the surface's feature axis is one direction, then nine, then hundreds.
And at both sites the **uncentered** top eigendirection aligns 0.93–0.95 with the mean direction —
which is why Σ had to be centered (A2), or the (top band × DC) cell would have been the mean-shift
mechanism in disguise.

**Eight rules in this program could not fail or could not mean what they said, and five were the
author's own.** A7's chordal diameter (saturates at √k regardless of the constraint); Arm K's "both
frozen levels" clause (the levels were filed under different family keys, so it maxed at 1 against a
threshold of 2 — returning `H_spectrum-suffices` against a 174× gap); Arm A's gain-match `≥ 0.8`
(one-sided and unbounded above, so a null that *annihilated* the model "reproduced the collapse");
Arm A's `H_boundary` (structurally unreachable — its enabling measurement was never taken); V1's ppl
clause (a one-layer ablation gated against FUNC's **all-layer** constant — the cross-object comparison
A1 was written to remove, reintroduced one amendment later, by the amendment that named it); and
Arm W's write profile, which shipped with **no random-ΔW reference**, so "the write avoids the data's
top eigendirection" could not be distinguished from "2037 of 2048 dimensions are not the top one."
Four share one shape — **a floor with no ceiling**. Two share another — **a comparison across
objects**. Both shapes were named in this program's own charter, by REGRAIN, three studies earlier.
Every adjudicator now VOIDs on saturation, over-shoot and dead controls; every matched null ships
beside the realized coordinate that proves it matched; and the weight-free dry-run (**57/57**) replays
each event.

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

### R9 — **Arm V1, the program gate: `V1_PORT_MISS`. Its own evidence contradicts the label, and the transport identity is refuted**

`results/bispec_v1/out/v1.json`. `U_unt(L9, k=128)` rebuilt from the 24-fine-tune consensus q_proj
Gram. The verdict of record is **`V1_PORT_MISS`** and is not swapped.

**The position leg — A1's actual object — reproduces `conserved_core` on every anchor.**

| | measured | `conserved_core` |
|---|---|---|
| baseline pos-corr (confirmation windows) | **0.9329** | 0.933 |
| shuffled-label control | 0.0148 | — |
| `U_unt` pos-corr | **0.1173** | 0.096 |
| energy-matched null pos-corr | **0.7649** | 0.804 |
| **beyond-energy excess** | **+0.6476** | +0.708 |

The beyond-energy double dissociation re-detects. The **only** clause that fails is the ppl anchor:
`U_unt` Δppl **+7.465** against the hard-coded **49.14**.

> **The ppl clause is cross-object, and the error is the author's.** `conserved_core`'s `_InputProject`
> registers on `q_proj` **and** `k_proj` of **every layer present in `Q_by_layer`** (default
> `[0, 9, 17]`), and `FUNC_UNT_DPPL_K128 = 49.14` is FUNC's **all-layer** number. V1 ablates **L9
> alone**. A one-layer ablation was gated against a multi-layer anchor — precisely the cross-object
> comparison amendment **A1 was written to remove from §8**, reintroduced one amendment later. A
> second slip compounds it: the em null was built on the **text-block probe features**, whereas the
> parent builds it on the **all-position** `q_proj`-input Gram (`_activation_grams`); mine came out
> ~200× gentler (+1.2 ppl vs the parent's +260).

**The transport identity is REFUTED — by the check written to catch it.**

`transport_identity_check`: native pos-corr **0.1173** vs transport pos-corr **0.8641**,
|Δ| = **0.747** ≫ tol 0.10, `holds = False`.

> The cause is an operator mismatch. `make_hook_band_deletion` removes `UUᵀ(x − h̄)`, so `x′ − h̄ ⊥
> span(U)` but **`x′ ⊥̸ span(U)`** — it leaves `P·h̄` behind. `_InputProject` performs a **pure**
> projection `x − QQᵀx`. The identity `z ⊥ span(U) ⟺ x ⊥ span(D_γ U)` presumes the pure projection,
> so it never held for the operator actually used. Making the identity a **checkable prediction**
> rather than an assumption is the only reason this was caught rather than silently believed.

**The transport leg's numbers stand on their own, and they are interesting.** The exact transport is
a real rotation: `γ ∈ [0.121, 6.812]`, principal angles between `U` and `orth(D_γU)` run
**5.56° / 24.89° / 41.05°** (min/median/max). At the residual site, deleting `span(D_γ U_unt)`
(E = 0.1035 of the trace, E/E_max = 0.119) costs **+120.8 ppl**, while three level-set twins at the
**same measured removed energy** cost **+2.30 / +3.21 / +2.22**. Their energy-alignment to `U_res` is
**0.008** — they had ample room to differ and did not. That is a **beyond-energy ppl effect at the
residual site**. Yet position-corr falls only 0.9329 → 0.8641 (excess +0.060, below the 0.10 band),
so the transported object is **ppl-critical and not position-critical** there.

**Routing.** Per §12's pivot table, a port miss routes to instrument repair before any surface cell is
interpreted. `bispec_v1r` is that repair, and it changes nothing about the decision rule: it builds
`U_unt` at **all 18 layers** in the same Gram pass so the ppl anchor is checked at the scope it was
measured at, uses the parent's `_activation_grams` Gram for the em null, and performs the residual
deletion as a **pure projection** (`h̄ = 0`). The original verdict and artifact are preserved.

### R9b — **V1r: the gate is GREEN.** The scope bug is proven, and an exact subspace transport does not transport the intervention

`results/bispec_v1r/out/v1.json`. `U_unt` rebuilt at **all 18 layers** in the same Gram pass; em null
built on the parent's all-position `_activation_grams` Gram; residual deletion performed as a **pure
projection** (`h̄ = 0`).

| repaired clause | measured | anchor |
|---|---|---|
| **all-18-layer wiring anchor** | Δppl **49.138** | FUNC **49.14** |
| `E(U_unt)` on the parent's Gram | **0.4636** | `conserved_core` 0.464 |
| baseline / `U_unt` / em pos-corr | 0.9329 / 0.1173 / **0.7300** | 0.933 / 0.096 / 0.804 |
| beyond-energy excess | **+0.6127** | +0.708 |

The wiring anchor lands at **49.138 against 49.14**. That settles the diagnosis beyond argument: the
constant is FUNC's all-layer number, and V1's single-layer +7.465 was never comparable to it. Fixing
the em Gram also moved `E(U_unt)` from 0.5175 to **0.4636**, matching the parent.

**`V1_GREEN`. `port_certified = True`, `transport_certified = True`. Surface cells may be interpreted.**

**The residual-site instrument re-detects beyond-energy position-criticality.** Deleting
`span(D_γ U_unt)` (E = 0.1035, E/E_max = 0.119) drives position-corr **0.9329 → 0.4723**, while three
level-set twins at the **same measured removed energy** land at **0.894 / 0.906 / 0.900**. Excess
**+0.4278**, far past the 0.10 band. The twins' energy-alignment to `U_res` is **0.008** — they had
ample room to differ and did not.

> **But `transport_identity_holds` is still FALSE** (native pos-corr 0.1173 vs transport 0.4723,
> |Δ| = 0.355 > 0.10), and the prediction was mine, and it was too strong.
>
> **Orthogonality transports exactly.** `x′ ⊥ span(D_γ U) ⟹ z′ ⊥ span(U)`, by the identity, and the
> per-token rms drops out. **The ablation does not transport.** The native cell computes
> `z − UUᵀz`, leaving the rest of `z` untouched. The transported cell computes
> `γ ⊙ (x − P_{D_γU} x)/rms(x′)`, which lands in the *same* complement at a *different point*, and
> removes a different amount of energy in its own metric (**0.1035** on the residual vs **0.4636** on
> the q/k-input Gram).
>
> ***An exact subspace transport does not transport the intervention.*** This bounds every
> "carry a named subspace to another site and ablate it there" move in this program — including
> Arm S's named rows (F-S3) and §5.1's `U_unt` row. The subspace maps exactly; the operator does not.

Making the identity a **checkable prediction** rather than an assumption is the only reason this is a
result instead of a silent contamination of every named-row claim.

**V1b, disclosed rather than claimed.** `conserved_core`'s "+49.14 vs +260" is an all-layer pair. At
matched (L9-only) scope the ordering is `U_unt` +7.465 vs em +1.147 — `U_unt` is the *more* damaging
arm. The direction clause therefore compares across scopes and **is not adjudicated**; it is reported
with its scope attached. That is the same class of error as bug 1, and it is named rather than scored.

**Consequence for this document.** With V1r green, Arm S and Arm A cells are interpretable as
measurements, subject to the transport bound above for any named row. Arm K's sealed result (R13)
never depended on V1: it is a within-instrument matched-pair contrast whose anchors (identity hook
exact, ppl 22.4258286, `gauss_iid` R² 0.9439) were certified at Gate-0.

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

### R11 — **Arm S: the surface. The sequence axis REVERSES SIGN by feature band, and energy does not order deletion damage**

`results/bispec_s/out/metrics.json`, L0, 140 cells, 160 discovery items, n_seq = 120. Bands are the
frozen Σ quantile bands, ranks **[1, 10, 575, 880, 582]**. Per-token injected energy is matched across
bands (the coefficient vector is normalized to the unit sphere; without that the injected energy would
have been σ²·k and the surface would have measured band *rank*).

**S1 — the finite-radius disclosure has teeth.** At the upper amplitude (‖δ_t‖ = 0.4·‖x_t‖) **48 of 60**
add-cells are dead or saturated (Δppl reaches **1.96e11** in band4 × dc). That is a floor, not a
surface, and no coefficient computed across it means anything. At the lower amplitude
(‖δ_t‖ = 0.2·‖x_t‖) only **3 of 60** are dead. **Everything below reads the 0.2 surface.**

**S2 — the readouts are substantially, but not disjointly, supported.** `support_overlap` (frozen
formula, within-sign, q = 0.75) at amp 0.2 = **0.40**. §14's **B5 predicted < 0.3 and MISSES** — the
VQA and ppl surfaces share 2 of their 5 darkest cells. (At amp 0.4 the coefficient reads 0.80, but it
is computed over dead cells and is not reported as a result.)

**S3 — the sequence coordinate reverses sign between the full space and a low-rank band.**

| add, amp 0.2 | dc (coherent) | sin1 | sin4 | white (incoherent) |
|---|---|---|---|---|
| band1 Δppl | 4.79 | 9.92 | 4.83 | **2236** |
| band1 ΔVQA | −0.060 | −0.144 | −0.021 | −0.040 |
| band4 Δppl | **67.5** | 13.0 | 7.19 | 1.31 |
| band4 ΔVQA | **−0.177** | −0.035 | −0.015 | +0.003 |

In the **full space** (Arm K's P1) coherent noise costs far more than incoherent noise. Inside
**band1** (rank 10, the 50–80 % energy shell) incoherent noise costs **467×** more on ppl than
coherent noise (2236 vs 4.79). In **band4** (the 99–100 % tail) the ordering flips back: coherent
costs 52× more than incoherent (67.5 vs 1.31).

> **The sequence axis is not a property of the perturbation. It is a property of the (band × sign)
> cell it sits in.** Which is exactly the conditionality Arm S was built to map, and exactly the
> `H_conditional` landing §4.3 named as "the most informative of all."

**S4 — a clean readout dissociation in one cell.** `band1 × white` at amp 0.2 raises blank-image ppl
from 22.43 to **2258** while moving VQA by only **−0.040**. A perturbation can destroy the language
model and leave the visual question-answering path essentially intact.

**S5 — the delete-side sequence coordinate is nearly inert where the energy lives.** At matched
mean-square (`DEL_MS_TARGET = 0.25`), the dc/sin/white spread on ppl is **1.22× / 1.36× / 1.40×** in
bands 0–2, rising to 5.6× and 9.3× only in bands 3–4 where the absolute damage is 0.1–4 ppl. Combined
with A5's structural separation of ω_add and ω_del, this says the two signs' sequence coordinates are
not merely different objects — one of them barely exists.

**S6 — energy does not order deletion damage at band grain.**

| band | rank | energy removed | Δppl (full deletion) | ΔVQA |
|---|---|---|---|---|
| band0 | 1 | **0.7022** | +517.9 | −0.192 |
| band1 | 10 | 0.0999 | +311.4 | −0.398 |
| **band2** | 575 | **0.1479** | **+3487.2** | **−0.577** (at the dead floor) |
| band3 | 880 | 0.0400 | +96.9 | −0.244 |
| band4 | 582 | 0.0100 | +28.4 | −0.158 |

Removing the single direction that carries **70.2 %** of the centered residual trace costs **7× less
ppl** than removing the 575 directions that carry **14.8 %**. Neither energy nor rank alone orders the
damage.

This does **not** contradict REGRAIN R1b. R1b is a *matched-energy, matched-rank* statement: among
rank-25 subspaces removing the same energy, direction does not matter (and R4 above shows that
ensemble genuinely had room to differ). S6 is an *unmatched* comparison across ranks and energies, and
it establishes the complementary fact: **across cells, energy is not a sufficient statistic for
deletion damage.** The two results together bound the energy law precisely — it holds *within* a
level set and fails *across* them.

### R12 — **Arm A: R18's direction survives the mean-shift null, and it is NOT Arm K's object**

`results/bispec_a/out/metrics.json` (160 discovery items) and `results/bispec_a3/out/a3.json`.

Two launches were void before this one. The first scaled α by `√λ₁ = 88.8`, making `3σ₁` a vector of
norm 266 against a mean residual norm of ~135; every cell, **including all three matched-norm random
controls**, drove VQA to exactly 0.0000 and `H_mean-shift` fired on a dead grid. The second corrected
the scale but still traversed `e₁`, where a 21%-of-norm perturbation moves VQA by ≈0.02 — VOID on the
new over-shoot guard (`gain_frac = 2.14 > 1.25`). The error was the **direction**: R18 traverses PC1
of the B\*-union's **contribution cloud** (σ₁ = 9.4337), not `e₁` of Σ (√λ₁ = 88.8). Rebuilt exactly
as `regrain_f_steer` built it, with an assert that σ₁ reproduces 9.4337.

**The replication.** σ₁ = 9.4337 (f_steer: 9.4337); the +3σ vector has norm **28.30** (R18: 28.3).

| direction | ΔVQA @ +3σ | ΔVQA @ −3σ | R18 |
|---|---|---|---|
| **pc1** | **−0.4958** | −0.0292 | −0.5733 / −0.0317 |
| pc1_rotated (same vector, Haar) | −0.0271 | −0.0042 | −0.0833 |
| random ×3 | −0.025 … −0.042 | −0.096 … +0.025 | −0.023 … −0.058 |
| **gain_matched (the mean-shift null)** | **+0.0021** | +0.0521 | — |

> **`H_mean-shift` is REFUTED.** The gain-matched rescale — a pure per-token norm change carrying no
> direction information — reproduces **0.4 %** of the collapse (`gain_frac = 0.0042` against a 0.8
> threshold). R18's "direction-specific, sign-asymmetric control surface" is not a normalization
> artifact. It is 18× stronger than the *same vector rotated* and 17× asymmetric in sign.

> **And it is not Arm K's object.** `|cos(v₁, e₁)| = 0.1273`: R18's direction is nearly orthogonal to
> Σ's top eigendirection. The mean-shift mechanism that explains Arm K's coherence effect (R10a–c)
> **does not** explain Arm A's asymmetric direction. Two mechanisms, two directions, one program that
> was one measurement away from unifying them wrongly.

**The mechanism is unresolved, and the routing rule could not have resolved it.** §6 sends a surviving
asymmetry to `H_boundary` iff the curve is kinked AND damage tracks a manifold proxy
(`proxy_rho_cilo > 0`). **A3 was never implemented**; the job passed `-1`, so `H_boundary` was
structurally unreachable and the rule routed to `H_cubic` by default on two crude shape scores
(`cubic 1.4253` vs `kink 0.8824`). Fourth unreachable branch in this program.

`H_cubic` is the **verdict of record** and is not swapped. `bispec_a3` supplies the missing
measurement, free, from banked rows — and it **fails its own specificity check**:

| | ⟨x,v₁⟩ mean | std | frac positive |
|---|---|---|---|
| L0, 40k rows | **−38.53** | 14.63 | **0.0028** |

The operating point sits ≈2.6 std on the negative side of the hyperplane ⟨x, v₁⟩ = 0. The traversal
walks toward it: the crossing fraction `f(α) = P[⟨x,v₁⟩ + α σ₁ > 0]` runs **0.000 (−3σ) → 0.011 (+1σ)
→ 0.045 (+2σ) → 0.226 (+3σ)** while damage runs −0.029 → −0.017 → −0.038 → −0.496. The shape is what a
one-sided boundary predicts, and it explains the sign asymmetry for free (−α never crosses).

But `f(α)` is **monotone in α**, so it correlates with any growing damage curve. Measured:

| direction | ρ(f, \|damage\|) | CI95 |
|---|---|---|
| pc1 | +0.514 | [−0.153, +0.924] |
| **pc1_rotated (a CONTROL)** | **+0.665** | **[+0.127, +0.959]** |
| rand0 / rand1 / rand2 | −0.343 / +0.119 / +0.056 | all contain 0 |

The proxy is significant for a **control** and not for `pc1`. It is tracking |α|, not the manifold.
Verdict `H_boundary_NOT_SUPPORTED`, and the honest statement is stronger: **this proxy adjudicates
nothing**, by exactly the failure mode it was written to check first.

**What Arm A establishes.** R18's direction is real, direction-specific, sign-asymmetric, and clean of
the mean-shift confound — the strongest form of lead 1 the program can currently assert. Its
mechanism (smooth odd-order vs one-sided boundary) is **open**, and the successor needs a proxy that
is not monotone in α (e.g. dictionary FVU of the perturbed point, or the crossing fraction restricted
to α > 0 with a matched-monotone null) plus sealed items.

### R13 — **The sealed pass: exactly one cell confirms, and it is the mean-shift-free one**

`results/bispec_k_sealed/out/metrics.json`. The `bispec|` sealed half (A6), 200 items, **touched
once**. §4.2's promoted trio at the level of larger discovery separation: P1@mid, P3@rank128, P2@Δ0.8
— six cell-types, three draws each, adjudicated **per readout** (§4.2's "δ_K per readout").

| sealed test | coherent | independent | gap | CI-lo | δ_K | BH p | verdict |
|---|---|---|---|---|---|---|---|
| **P3@r128 · ppl** | +14.98 | +7.39 | **+7.596** | **+5.282** | 0.2533 | **1.2e−10** | **CLEARS** (BH thr 0.0333) |
| P1@mid · ppl | +900.1 | +5.16 | +894.98 | −484.6 | 0.4426 | 0.204 | fails |
| P2@0.8 · ppl | +0.68 | +19.56 | −18.88 | −45.8 | 23.82 | 0.170 | fails |
| P1@mid · VQA | effect 4.652 | 1.455 | — | — | — | — | **VOID** |
| P2@0.8 · VQA | effect 2.386 | 6.220 | — | — | — | — | **VOID** |
| P3@r128 · VQA | 0.4318 | 0.3182 | +0.1136 | −0.5096 | 0.2497 | 0.721 | fails |

*(BH over the 6-member family computed offline from the artifact's gap/SE by a two-sided normal
approximation; the job emits CIs, not p-values, and that is disclosed rather than papered over.)*

The two VOIDs are the saturation guard doing its work: on the effect scale **1.0 is the
patch-scrambled dead floor**, and the treated arms sit at **4.65** and **6.22** — far past it. A
comparison between two arms below the floor carries no information, which is precisely the event that
broke REGRAIN R1's `em_reproduces`.

> **The confirmatory result of BISPEC is narrow and clean: the sequence axis is real, and it is
> small.** The only cell that survives a sealed CI is `P3` — one shared random subspace removed at
> every position versus an independent subspace per position, at matched rank and per-token removed
> energy. It costs **+7.60 ppl** more than its decohered twin (CI-lo +5.28, BH p = 1.2e−10), a ratio
> of about **2×**. `P3` is exactly the coherent arm that induces **no mean shift**.
>
> The 174× P1 effect — the one that looked like the headline — **does not survive its own sealed
> confidence interval** (CI-lo −484.6), because it is carried by draw-to-draw variance in *which*
> direction the coherent draw points. That variance is the mean-shift signature, not noise to be
> averaged away.

So the discovery half and the sealed half tell the same story from opposite ends: strip the mean
shift and the sequence axis is worth a factor of two, robustly and significantly. Leave it in and you
get a huge, unstable number that no frozen rule will confirm.

### R14 — **Arm W: fine-tuning writes where the data varies — just 200× less than lazy training says**

`results/bispec_w/out/metrics.json`. 24 PG1 fine-tunes, 5 layers × 5 matrix types, each ΔW profiled
in **its own input space** (`q/k/v_proj` against the post-`input_layernorm` Gram; `gate/up_proj`
against the post-`post_attention_layernorm` Gram), so the "post-norm vs pre-norm" threat is closed by
construction rather than by disclosure.

**Two references, because the arm shipped with one and one is not enough.**

| matrix | band0 profile | NTK ref (band **energy**) | random ref (band **dimension**) | enrichment vs random |
|---|---|---|---|---|
| L0 `q_proj` | 0.2450 | 0.5515 | 0.0010 | **250.9×** |
| L0 `gate_proj` | 0.0033 | 0.6119 | 0.0005 | 6.8× |
| L9 `q_proj` | **0.0027** | **0.6284** | 0.0005 | **5.5×** |
| L9 `gate_proj` | 0.0089 | 0.5102 | 0.0020 | 4.5× |
| L17 `q_proj` | 0.0050 | 0.6327 | 0.0005 | 10.2× |

Read against the **NTK / lazy-training** reference — write density ∝ data covariance, a parameter-free
curve — the consensus write puts essentially nothing on the direction carrying 63 % of the input
variance. Frozen verdict **`H_offset`** at every layer and every matrix type. **Lazy training is
refuted on real third-party fine-tunes.**

But bands 2–4 hold **2037 of 2048 dimensions**, so a **Haar-random ΔW** already places ≈99.5 % of its
Frobenius energy there. Without that second reference, `H_offset` is a restatement of
*"most dimensions are not the top one."*

Read against the random reference, the write is **enriched 4.5–251× on the top band**, at every layer
and matrix type: **`H_write-structured`** everywhere (worst deviation 0.244 at L0 `q_proj`, 0.0517 at
L9 `gate_proj`, all above the 0.05 tolerance).

> **Both statements are true and they are not in tension.** *Fine-tuning's consensus write is
> data-aligned in direction — it prefers the data's top eigendirections by one to two orders of
> magnitude over chance — while being one to two orders of magnitude LESS concentrated there than the
> lazy-training prediction demands.* This is REGRAIN R9's "2.54× Haar but 22.6× less concentrated than
> the task footprint," resolved in the eigenbasis and given numbers.

**Stratification is real but not what §14's B8 predicted.** The frozen `adjudicate_write` rule scores
the *sign* of the top-band departure from the NTK curve; every profile is below it, so the verdict is
`H_offset` for both spaces and **B8's `H_stratified` misses**. The stratification lives in the
*enrichment*: at L0, attention types are enriched **250×/202×/217×** (q/k/v) against MLP's **6.8×** —
a 30-fold difference in how sharply the write concentrates on the data's principal axes. At L9–L17
the two spaces converge (4.5–10×). The rule could not see it because it reads a sign, not a ratio.

**The triangle, stated with its caveat.** Σ's energy is in band0. Ω's *excess over chance* is in
band0. But Ω's *mass* is in bands 2–4, and Arm S's delete-side damage peaks in band2 (+3487 ppl at
rank 575) rather than band0 (+517.9 at rank 1). So Ω sits closer to H than to Σ in mass, and closer to
Σ than to chance in direction. Three forms, no clean alignment — reported as the measurement it is,
not as the unification it was hoped to be.

A first run died at fine-tune 6/24 with `No space left on device`: 24 × ~12 GB fp32 snapshots overflow
the root volume. `invariant_core` deletes each snapshot after use; this job did not. Fixed and
re-running.

---

## §14 prediction grid — filled as results land

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| B1 | K/P1 | shared ≫ iid on ppl (≥10× at matched R²); VQA gap smaller | 174× on the mean; CI-lo −484.6 on BOTH halves; VQA leg VOID (arm below the dead floor) | **HIT on magnitude, FAILS its own frozen rule, on the sealed half too** |
| B2 | K/P1g | fit exponent ∈ [−0.6,−0.4]; **measured n_eff 10²-ish** | n_eff pooled median **3.93**; the sweep does not saturate past g≈4, so the pooling law itself is refuted | **MISS** (both legs) |
| B3 | K/P2 | permuted quant loses ≥ half its VQA damage | permuted is **3.1× worse** at Δ=0.8; inert at Δ=0.4; the cell was mis-named (A9) | **MISS** |
| B4 | K/P3 | per-token subspaces ≪ shared at matched rank+energy | shared/per-token = **1.6×** (r64), **2.0×** (r128); the ONLY cell to clear the sealed CI (gap +7.60 ppl, CI-lo +5.28, BH p 1.2e−10) | **HIT — and the program's only sealed-confirmed result** |
| B5 | S | disjoint support; overlap < 0.3 | **0.40** at the interpretable amplitude (0.80 at the saturated one, not reported) | **MISS**, narrowly |
| B6 | S named rows | U_unt row separates from its band twin | with a PURE-projection transport it separates decisively on position (0.4723 vs twins 0.894/0.906/0.900, excess +0.4278; twin alignment 0.008) | **HIT** — but see the transport bound: the subspace transports, the ablation does not |
| B7 | A | **H_mean-shift** — gain cell reproduces ≥0.8 of the collapse | `gain_frac = 0.0042`. The gain cell reproduces **0.4 %** of the collapse | **MISS** (the author's own lead, refuted) |
| B8 | W | **H_stratified** | `H_offset` everywhere on the frozen sign rule (every profile below the NTK curve); the stratification is real but lives in the ENRICHMENT (L0 attention 250x/202x/217x vs MLP 6.8x), which a sign-reading rule cannot see | **MISS** |
| B9 | V2 | **H_thin-ball** — 25%-energy diameter < 0.3× unconstrained | energy ratio **0.8864** ⇒ `H_isotropy` | **MISS** |
| B10 | V3 | direction-dependence reappears at E ≤ 5% | the ball closes at **high** E/E_max (0.95), not low E | **MISS (inverted)** |
| B11 | V1 | positive control re-detects, gate green first try | the control re-detects on the first try (excess +0.6476); the GATE fails on a cross-object ppl clause of the author's own making, and passes only after repair (V1r wiring anchor 49.138 vs 49.14) | **MISS** — "green first try" fails; the positive control itself never did |
| B12 | program | both axes live; lead 1 = mean-shift; lead 2 = stratified offset; headline = the surface | three axes, not two; the sequence axis's DC column IS the mean shift (so the first two are not independent); lead 1 is **not** the mean shift and is nearly orthogonal to it; the headline is the mechanism separation, not the surface | **MISS**, and the most informative one |

Misses stay visible. Of the **twelve** legs resolved, **eight are misses** (B2, B3, B5, B7, B8, B9,
B10, B11) and B12 is a miss in the most informative way available. B10 is
inverted: direction-dependence returns at *high* E/E_max, where the level set degenerates — not at low
E, where it is fattest. B1 is the sharpest: its magnitude prediction lands and its own frozen rule
rejects it, because the effect is carried by draw-to-draw variance rather than by a stable mean. B7 is
the most valuable: the author's own favoured lead was refuted by the control built to give it the
first chance to win.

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
