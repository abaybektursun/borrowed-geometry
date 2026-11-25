# BISPEC — the bi-spectral susceptibility surface: where behavior lives in feature-space × sequence-space (pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

**Status:** PRE-FREEZE pre-registration. BISPEC is the program the last three studies were
unknowingly building toward. GAUGE, COMWRITE, GRAIN and REGRAIN each measured fragments of one
object — the **behavioral susceptibility functional** B_r(δ): how much readout r (VQA accuracy,
text perplexity) moves when the residual stream is perturbed by δ. REGRAIN's frontier established
that B is not a function of perturbation size (R² spans orders of magnitude of behavioral cost at
matched fidelity); the mathematical synthesis of 2026-07-09 identified the two coordinates that
plausibly *do* determine it: **where in feature space** (the activation covariance eigenbasis) and
**where along the sequence** (coherent vs independent across token positions) the perturbation's
power sits. BISPEC measures that surface, adjudicates the two live leads inside it, measures the
alignment of the three quadratic forms that summarize the program (data Σ · behavior H · write Ω),
and repairs two null-design gaps discovered in our own prior instruments.

**Every outcome is a lesson — by construction.** This program contains no branch whose landing is
a loss. Each adjudication table below names, for every branch, the thing the program *learns* when
that branch lands: a new axis established, a boundary measured, a mechanism named, an instrument
certified or repaired. The reporting rule in §2 makes this binding on the result doc, not just the
spec. (The rigor is unchanged: every claim still has its frozen rule, its matched null, and its
positive control — rules are how the lessons become trustworthy, and the discipline serves the
learning, never the other way around.)

**Arms** (freeze separately, `bispec-<arm>-freeze-<date>` + SHA + UTC):
**K** — the coherence trio + the cancellation law (the MDE);
**S** — the bi-spectral surface estimation;
**A** — the asymmetric-direction adjudication (lead 1, with its strongest competing mechanism);
**W** — the write–read–data triangle (lead 2, sharpened to the Ω-vs-Σ spectral offset);
**V** — instrument integrity: the level-set dispersion measurement, the low-energy
direction cell, and the positive-control re-detection gate.

**Lineage + firewall + retirement.** All NEW numbers Gemma-1 (PG1 `paligemma-3b-pt-224`, 18L,
d=2048, eager). Gemma-2 verdicts by-analogy labels only; no contrast on the retired Gemma-2
deletion object. No other program's sealed halves are touched.

**Parents (verified at their tags at freeze; no number quoted from prose):**
- **REGRAIN** `2026-07-09_regrain_result.md` @ `science/regrain` tip — the frontier instrument
  (corruption families: gauss / quant / em_abl / rot_err on the live forward), the energy-ladder
  machinery and its R1b reading, the asymmetric-direction observation (R18) and its traversal
  harness, the banked m=1 dictionaries + 1M-row harvest shards + √d normalization stats, the
  union-energy-matched null construction, the n_seq=120 ppl convention, the salted item halves.
- **GRAIN** — the banked activation shards and dictionary training/test surfaces.
- **invariant_core (+FUNC) / conserved-core** — `U_unt`, the blank-image ppl instrument and its
  gate value, the streamed-ΔW two-pass pattern, and the program's one **proven beyond-energy
  causal object** (the energy-controlled double dissociation) — BISPEC's positive control.
- **COMWRITE** — `U_wr` (the consensus write) and `comwrite_core`'s residual-side conventions
  (Arm W reads both named subspaces into the Σ eigenbasis).
- **ENDOW / CTRLIFACE / INHERIT** — read banks, dead-model-floor RF convention, eval harness.
- **GAUGE** — the invariance-coverage frame this program extends (the bi-spectral axes are two
  named coordinates GAUGE's battery did not cover).
- **Mathematical synthesis** — journal-recorded 2026-07-09 (the derivations behind the coherence
  axis, the level-set thinness argument, the mean-shift cross-term null, the three-form triangle);
  re-derived in this spec where load-bearing, never cited as authority.

**Provenance rule.** No baseline numbers in this document. Every dependent quantity (frontier
values, band edges, gate values, banked spectra) is recomputed from its artifact at freeze/run.

**Branch base.** Fresh worktree from the `science/regrain` tip (frontier + traversal + dictionary
code live there; verified at Gate-0). Never the shared main worktree.

---

## §0.5 Pre-freeze amendments (forced by auditing this draft against banked artifacts)

Every amendment below was forced by reading a parent's **artifact**, never its prose — the REGRAIN
`§0.5 A1–A7` pattern, where two of seven amendments changed a verdict's meaning. Each is frozen
before any GPU-hour is spent. Two of them (A1, A2) would otherwise have silently corrupted the
program's central claims; the remaining four repair statistics, semantics and item hygiene.

**A1 — V1's positive control gates on the wrong channel; it is re-scoped and split.**
§8 asks the instrument to "re-detect `U_unt`'s beyond-energy criticality" by separating
`span(U_unt)` deletion from its energy-band twin **on ppl**. The artifact
(`2026-06-19_conserved_core_result.md`, Tier 1) establishes the beyond-energy double dissociation
on **position-decodability**: `U_unt` drives position-corr 0.933 → 0.096 while the energy-matched
null, removing the same 0.464 activation energy, leaves it at 0.804. On the **ppl** channel the
same artifact records the *opposite* ordering — `U_unt` costs **+49.14**, its energy-matched twin
costs **+260**. A gate expecting "more critical ⇒ more ppl damage" therefore fires backwards, and
the object actually proven (a position/addressing primitive) has **no probe anywhere in §3**.
This is the `f_perp` object-conflation failure mode, re-committed.
*Frozen:* V1 has two legs. **V1a (primary)** ports `conserved_core_probes.position_corpus` /
`position_labels` to the residual site and re-detects on position-decodability. **V1b** keeps the
ppl cell with its expected direction **recomputed from the artifact** (`U_unt` < energy-twin).
Both legs are reported. A V1a miss with V1b green is diagnosed as *transport failure* (the
`U_unt` q/k → residual-site approximation), not instrument failure; only a both-legs miss routes
to instrument repair. §5.2 / F-S3's "U_unt row expected to separate" inherits the same correction.

**A2 — Σ was never defined, and its eigenbasis is the y-axis of every surface figure.**
§3 says "accumulate Σ per site … eigendecompose … band edges at cumulative-energy quantiles" and
never states centered-vs-uncentered. It matters twice over. Under an **uncentered** second moment
the top eigendirection is essentially the mean direction, so the (top band × DC) cell — precisely
where §14's B5 predicts the ppl dark cells live — is confounded with Arm A's mean-shift mechanism.
And REGRAIN R16 measures **BOS at mean activation norm 2615** against 228 (image) / 271 (text), so
the sink token dominates either estimate unless handled.
*Frozen:* Σ = **centered covariance, BOS excluded from the estimate**, perturbations still applied
at **all** positions. Centered because the house's own em-null (`apply_mean_ablation`) removes
`QQᵀ(x − h̄)`. The **uncentered / all-position second moment is computed as a frozen sensitivity
row** (`bispec_sigma`), together with two diagnostics that make A2 falsifiable rather than
asserted: the alignment of the uncentered top eigendirection with the mean direction, and the
principal angles between the two bases at top-band rank.

**A3 — the cited "mathematical synthesis" parent does not exist.**
§0 lists "Mathematical synthesis — journal-recorded 2026-07-09" as the source of the coherence
derivation, the level-set thinness argument, the mean-shift cross-term null and the three-form
triangle. It exists in no branch and no worktree. §0 claims it is "re-derived in this spec where
load-bearing"; it is not — the cancellation law appears only as a one-line assertion, and it is
asserted **inconsistently**: §1.1 says iid noise "attenuates like 1/n_eff" while F-K2 and B2 expect
a log–log slope of −½. Those are the same law on the variance and amplitude scales respectively.
*Frozen:* the law is **derived in `infra/pg/bispec_core.py`'s module docstring** (attention as a
convex combination; `n_eff = 1/Σ_t w_qt²` is the inverse participation ratio of the attention row),
the two scales are reconciled explicitly, and `fit_cancellation_law` reports the **amplitude**
exponent, whose ideal-pool value is `p = 1/2`. No claim in this program cites the phantom parent.

**A4 — the cancellation-law fit is misspecified; a bare power law cannot measure it.**
The injection is a `forward_pre_hook` on `layers[L]`, so the residual stream carries `δ_t` forward
on the **skip connection** directly into the readout at position *t*. That direct path is
`g`-independent (per-token energy is matched across every mode by construction). Fitting
`damage(g) ∝ g^(−p)` to a curve with a floor biases the slope toward 0.
*Frozen:* fit `damage(g) = a + b·g^(−p)`; report the direct-path floor `a`, the exponent `p` with
CI, **and** the bare slope, so the misspecification stays legible. *Verified numerically in the
dry-run:* on a planted curve with `a=0.20, p=0.5`, the two-term fit returns `a=0.2020`,
`p=0.5045 [0.500, 0.509]`; the bare power law returns **`p=0.218`** — outside B2's own predicted
band `[0.4, 0.6]` even though the truth sits exactly at its centre.
*Corollary (kept):* **P1 needs none of this.** The direct term is identical in distribution for
shared and iid draws at matched per-token energy, so the entire shared-vs-iid gap is routed and P1
is identified without knowing `a`.

**A5 — the ω axis means three different things across the doc.**
For additions ω is the sequence envelope of injected noise. For deletions (§5.1: "band-projections
out") a projection is a per-token linear map and has **no sequence mode**; giving it one requires
modulating the removal *amount* per position — a different object. Neither is Arm K's P3
decoherence (an independent *subspace* per token). §5.2 nonetheless computes a support-overlap
coefficient across signs.
*Frozen:* `ω_add` (noise envelope, unit mean-square) and `ω_del` (per-position removal fraction,
matched mean-square, realized removed energy measured never assumed) are **separate coordinates**.
`support_overlap` is computed **within a sign only**; no cross-sign overlap coefficient is reported
anywhere, and F-S1's two sign panels carry the disclosure.

**A6 — the sealed halves are already exposed; the inherited rule forces a re-salt.**
§2 proposes reusing REGRAIN's `grain|`-salted halves "after a sealed-exposure audit." REGRAIN's R1
touched them: `regrain_c_sealed/out/metrics.json`, **400 sealed items, once**. REGRAIN's own spec
§(iv) froze the disposition for exactly this case — *"sealed halves already exposed → … any
exposure → re-salt for the affected task (frozen rule)."* The audit's outcome is therefore
predetermined.
*Frozen:* re-salt `bispec|` for every task. Arm K's sealed pass runs on the fresh `bispec|` sealed
half. The exposure audit is still executed and its finding recorded, but it is a **confirmation of
a known fact**, not a decision point.

**A7 — the V2 statistic cannot report thinness; the metric is re-weighted by energy.**
Gate-0a measured, at the real L0 Σ: the energy-constrained rank-25 ensemble's **chordal Grassmann
diameter is 0.9962×** the unconstrained one at E = 25 % (B9 predicted < 0.3). That is not a fat
level set — it is `‖sinΘ‖_F` over 25 angles in d = 2048 saturating at √25 no matter how hard the
constraint binds, because it counts the directions the draws are *free* in and never asks whether
the data lives there. R1b's claim was never about dimensions: it was that *at matched removed
energy, which directions are removed does not matter*.
*Frozen:* V2/V3 adjudicate on the alignment of the **removed-energy operators** `R_Q = P_Q Σ P_Q`
(a true cosine by Cauchy–Schwarz, computed in k×k). The chordal diameter is still reported; where
the two disagree, the disagreement is the finding. At L0's E=25 % they read 0.9962 vs **0.8864**;
at L14's E=25 %, 0.8728 vs **0.0350**. Fifth "statistic that cannot fail" in this lineage, and the
first that was the author's own.

**A8 — V2's regime is L0-specific; ladders are built per site from the reachable range.**
`E_max(25)`, the maximum energy *any* 25 directions can remove, is **0.8362 at L0** but **0.3072 at
L14**. The spec's "rank 25, E = 25 %" is inherited from R1b, whose B\* lives at the embedding site;
at L14 it does not exist and the sampler correctly refuses it (fail-loud, no green artifact).
*Frozen:* every site's ladder is built from `reachable_energy_range(Σ, k)`. The analytic ceiling is
attained only by the exact top-k eigenbasis — a single point with zero dispersion — so the top rung
sits at 0.95 × the numerically reachable max, and both numbers are banked rather than one being
silently clamped to the other.

**A9 — P2 is not a coherence cell; it measures a third coordinate.**
Gate-0b measured `quant_permuted` to be **4.6× MORE** VQA-damaging than `quant_true` (−0.4583 vs
−0.0990) and ~50× worse on ppl (72.949 vs 21.711), at **identical error marginals** and identical
R². §14's B3 predicted permuted quantization would *lose* ≥ half its damage. §1.2's P2 row named
only "permuted loses damage" and "permuted ≈ original"; the observed branch was in neither, and the
frozen one-sided coherence rule would have recorded this large real effect as *"no coherence
effect."*
The diagnosis: **P1 and P3** vary the perturbation's correlation *across* token positions at a
fixed relationship to each token; **P2** varies its correlation *with the token it lands on*,
holding the across-position arrangement fixed. Different coordinates. The true quantization error is
the token's own rounding residual, so `x + e(x)` lands on the quantization lattice — a structured,
benign point; the same bytes dealt to other tokens are generic bounded noise.
*Frozen:* `SEQUENCE_AXIS_CELLS = (P1, P3)` adjudicate the sequence axis. P2 is adjudicated
**two-sided** by `adjudicate_alignment` on its own axis. Arm S discloses that ω does not span it.
**The program's "bi-spectral" framing is incomplete: there are at least three coordinates**, and the
third was found by a Gate-0 smoke cell rather than by the theory.

**Two instrument bugs caught pre-run (recorded, not amendments).**
(i) The level-set sampler's first form, `Q(t) = orth((I + tΣ)Q₀)`, is **not monotone in `t`**:
`span((I + tΣ)Q₀) → span(ΣQ₀)` as `|t| → ∞` for *either* sign, so the bisection would have returned
off-constraint subspaces while reporting success. Replaced by the matrix-power tilt.
(ii) The matrix power itself then collapses numerically on a steep spectrum: with `λ₂/λ₁ = 0.055`,
at `t = 30` the QR of a numerically rank-1 matrix returns `e₁` plus 24 columns of round-off and
`E(30)` reports **0.7099** — exactly λ₁'s share of the trace. Replaced by **orthogonal (subspace)
iteration**, which now reaches 0.97838 against an analytic 0.97838 on the dry-run's planted
spectrum. Also fixed: `principal_angles` returned angles **descending**, so `grassmann_diameter`'s
"max angle" was the minimum (caught because Gate-0a reported a 77.9° "largest principal angle"
between Haar draws, where the largest must sit at ≈90°), and `removed_energy_fraction` had
transposed einsum subscripts. All three are now pinned by dry-run invariants.

**Predictions already resolved at Gate-0** (filled in §14, not hidden here): **B9 misses** —
`H_isotropy` at R1b's operating point, so the energy law is *strengthened*, not explained away.
**B2's n_eff sub-prediction misses** — measured pooled median **3.93**, not "10²-ish". **B3 misses**
in the opposite direction, and its cell was mis-named.

**Signals that can fail (§9 discipline, made binding).** Every adjudicator in
`bispec_core.py` carries an explicit `saturation_guard` that returns **VOID** when both arms are
pinned at the dead-model floor or both are indistinguishable from intact. This program has now
watched three of its own frozen statistics prove incapable of firing — REGRAIN R1's
`em_reproduces` (a dead model and a faithful control scored as the same event), R12's em-calibrated
ppl band (grew with the featurizer's own error), R18's monotone rule (satisfied by every control up
to ρ = 1.000). The dry-run **replays the R1 event** and asserts the guard voids it.

---

## §1 Question, hypotheses, adjudication, MDE

### §1.1 The question

For a perturbation δ of the residual stream at site L, what determines its behavioral cost?
REGRAIN proved the answer is not ‖δ‖ or R². The candidate answer, assembled from every banked
anomaly: **the joint placement of δ's power in (feature-mode i) × (sequence-mode ω)** — which
Σ-eigendirections it touches, and whether it is coherent or independent across token positions —
plus, at finite radius, its **sign** along data-correlated directions. BISPEC estimates this
surface S_r(i, ω) per readout, and in doing so adjudicates:

- **H_coherence** — sequence-coherence is a live axis: at matched per-token fidelity and matched
  feature-spectrum, coherent perturbations cost orders of magnitude more than independent ones
  (the attention-pooling cancellation law: iid noise attenuates like 1/n_eff through weighted
  averaging; coherent noise does not).
- **H_spectrum-suffices** — the feature-space profile alone explains the frontier's spread once
  measured carefully; coherence adds nothing beyond it.
- **H_disjoint-support** — different readouts read disjoint regions of the (i, ω) plane (the
  precise, pictorial form of the program's oldest observation: representational measures and
  behavioral capabilities respond to different structure).
- **H_mean-shift** (Arm A's favored competing mechanism, promoted to co-equal standing) — the
  asymmetric direction of REGRAIN R18 is the cross-term 2α⟨x,v⟩ acting through RMSNorm: a
  data-correlated direction coherently inflates token norms for one sign only, and normalization
  converts that into uniform content attenuation. Its co-hypotheses: **H_boundary** (one-sided
  manifold departure / gate crossing — a kinked dose curve), **H_cubic** (smooth third-order
  term), **H_direction-primitive** (the effect survives all three controls: a genuinely new
  object).
- **H_ntk-aligned vs H_offset** (Arm W) — fine-tuning's write density Ω sits in the top of the
  activation spectrum (the lazy-training prediction, fired at last) vs displaced toward
  mid-spectrum (adaptation writes where the data varies less — the reading suggested by REGRAIN
  R9 and the conserved-core anatomy).
- **H_thin-ball vs H_isotropy** (Arm V) — REGRAIN R1b's "direction-free at matched energy" is
  either a statement about a geometrically thin level set (high-energy rank-k subspaces have
  nowhere to differ) or a genuine isotropy of the behavioral form on the explored cone. Measured,
  not argued.

### §1.2 The adjudication tables (every branch a lesson)

**Arm K (MDE):**

| observation | branch | what the program learns |
|---|---|---|
| shared-draw Gaussian ≫ iid Gaussian at matched per-token R² (rule §4.3) | H_coherence | a second axis of the susceptibility surface exists; every energy-matched band in program history gets a principled re-reading; the cancellation law becomes quantitative (F-K2) |
| shared ≈ iid | H_spectrum-suffices | the frontier's spread is fully spectral; the surface collapses to one axis — a major simplification that makes Arm S cheaper and sharper |
| token-permuted quantization error loses most VQA damage | coherence carries quant's bite | the discrete-vs-continuous stream geometry story gains its causal leg |
| permuted ≈ original | quant's bite is marginal-distribution structure | the sawtooth's per-coordinate geometry is the object; a different, equally specific lesson about what VQA reads |
| per-token random subspaces ≪ shared subspace at matched rank+energy | coherence inflates every em-null | the em-band family is re-scoped program-wide with a measured correction factor |
| per-token ≈ shared | em-null verdicts stand as issued | the strongest possible certificate for the program's historical null design |

**Arm A:**

| observation | branch | what the program learns |
|---|---|---|
| gain-matched rescale reproduces the collapse | H_mean-shift | steering experiments have a mandatory new control (norm-coherence), publishable as an instrument result; R18's direction is explained and the explanation generalizes |
| kinked two-sign dose curve + damage tracks perturbed-point dictionary FVU | H_boundary | the model's operating point sits near a one-sided boundary; the dictionary-FVU manifold proxy is certified as a cheap boundary detector |
| smooth α³ asymmetry, controls quiet | H_cubic | the local behavioral geometry has measurable third-order structure — the first curvature-beyond-quadratic number in the program |
| survives all three controls | H_direction-primitive | a genuinely direction-specific, sign-asymmetric control surface exists and is now clean — the strongest possible version of lead 1 |

**Arm W:**

| observation | branch | what the program learns |
|---|---|---|
| Ω concentrated in top Σ-band | H_ntk-aligned | the lazy-training prediction lands on real fine-tunes; the write channel is data-geometry-determined — theory finally earns a predictive win |
| Ω displaced to mid/low bands | H_offset | adaptation writes off the data's principal axes — U_unt (avoided, bottom-ish) and U_wr (written) get spectral addresses, and the "writes where features aren't" lead becomes a measured law |
| profile differs by matrix type/depth | H_stratified | the write–read offset is a map, not a constant — the richest outcome for the atlas |

**Arm V:** every branch is a calibration the program keeps: either R1b's isotropy is certified on
a *fat* level set (low energy), or direction-dependence reappears there and the energy law gets
its precise domain of validity. The positive-control row (§8) is a gate, not a hypothesis: the
instrument must re-detect `U_unt`'s beyond-energy criticality before any surface cell is
interpreted; a miss routes to instrument repair (a lesson about the instrument, by construction).

### §1.3 MDE

**Arm K's three cells + the group-size sweep**: shared-vs-iid Gaussian (P1), token-permuted
quantization error (P2), per-token-vs-shared subspace removal (P3), plus damage vs
coherence-group-size g (the cancellation-law curve). Eval-only, existing harness + three small
injector variants, a few GPU-hours, and every outcome pattern forces a different continuation
(§1.2). Everything else is surface, mechanism, and synthesis.

### §1.4 Pre-mortem (responses frozen in §12)

(i) No linear-response regime exists at our perturbation scales → the surface is reported as
finite-radius kernels at frozen radii (two amplitudes per cell), never as a Hessian; the framework
survives as measured curves. (ii) n_eff heterogeneity (attention mass concentrates on the BOS
sink) → n_eff is *measured* from attention maps, not assumed; the cancellation law is fit against
measured n_eff. (iii) Band injectors leak across bands (projection error) → band purity asserted
numerically per injector at Gate-0 (leak < 1%, weight-free testable). (iv) Level-set draws
infeasible at target dispersion → V reports the achievable dispersion–energy frontier itself
(that curve is the lesson). (v) Traversal item sets too small for the fine dose grid → amplitudes
prioritized over grid density by frozen order. (vi) Σ eigenbasis estimation error at the tail →
bands defined by cumulative-energy quantiles (robust to tail noise), not by index.

---

## §2 Shared discipline

- **Sites.** L0 (primary; every banked anchor lives there) and L14 (secondary; the stream-anatomy
  site). Exploratory third site L8 only if budget remains (frozen order). House hook site
  (residual entering `layers[L]`), all positions, eager.
- **Items.** REGRAIN's salted halves REUSED after a sealed-exposure audit; all Arm K/S/A/V cells
  run on discovery items; Arm K's promoted cells take one sealed pass (BH q=0.10) because K is
  the confirmatory MDE. S/A/W are measurement/mechanism arms: DISCOVERY-labeled, CIs everywhere,
  no sealed exposure (their confirmatory successors are named at closeout if their lessons
  warrant promotion).
- **Readouts.** VQA soft-acc (per-item bootstrap CIs); blank-image wikitext ppl (n_seq=120; gate
  vs the invcore artifact before any perturbed cell); the dead-model floor recomputed.
- **Null discipline.** Per cell, the matched comparison is *within the instrument*: iid-vs-shared
  at matched per-token R² and matched feature profile; permuted-vs-original error at identical
  marginals; per-token-vs-shared at matched rank and per-token energy. Global anchors: identity
  (no-op), rotated-error, and the em-family cells reproduced from the REGRAIN artifact for
  continuity. ≥3 draws per stochastic cell; bands, never best draws. Thresholds calibrated on
  discovery controls and journaled pre-adjudication.
- **The no-pessimism reporting rule (binding on the result doc).** Every Result is stated as what
  was learned — an axis established, a boundary measured, a mechanism named, an instrument
  certified or repaired. Nulls are boundary measurements and are reported in the same register as
  positives, with the same figure quality. The result doc's §-language uses *settles /
  establishes / bounds / names / teaches*; verdict mechanics (gates, routes, frozen rules) keep
  their technical names. Nothing in this rule weakens a rule, a null, or a disclosure — it
  governs framing, not evidence.
- **Compute.** `pg` launcher; GPU p5.4xlarge first, g6e fallback; offline gates before GPU;
  nothing local; jobs sized ≪ budget; artifacts synced incrementally.
- **Journal.** `2026-07-09_bispec_journal.md` from first freeze; §14 predictions re-affirmed per
  arm pre-adjudication; critic-before-belief; post-critic regeneration including registry ledgers
  and figure thumbnails; no post-unblind rule swap; RESEARCH_INDEX + README in the closeout
  commit.

---

## §3 Estimand + instrument identity

- **Population.** PG1 forwards on the salted VQA halves + the wikitext blank-image stream; unit =
  item for behavioral cells; unit = (band, mode, sign, site) cell for the surface.
- **Contrast (program-level).** B_r(δ-ensemble) against its within-instrument matched twin
  (§2 null discipline), per cell.
- **Variables.** ΔVQA, Δppl (capped-log for figure scales, raw in artifacts); per-cell realized
  R², realized band-purity, realized coherence statistics (all *measured*, never assumed).
- **Intercurrent events.** Injector purity assert trips → cell VOID + halt-and-document; eval
  failure → fail-loud, one resume, FAILED cell; never imputed.
- **Summary.** Per-item bootstrap CIs; ≥3 draws per stochastic ensemble with bands; BH q=0.10
  within Arm K's promoted sealed family only; everything else CI-reported measurement.

**Instrument identity (re-grepped at freeze).**
- Corruption/injection: the REGRAIN frontier job's family injectors (gauss/quant/em/rot_err) —
  REUSED; **NEW** `bispec_inject.py` pure core: shared-draw Gaussian (one draw broadcast across
  positions), block-shared Gaussian (group size g), token-permuted quantization error (compute
  e(x) = Δ·round(x/Δ) − x, permute e across positions, re-inject), per-token random subspace
  removal, Σ-band-pass noise (project a draw onto a cumulative-energy band of the site
  eigenbasis), sequence-mode envelopes (DC / sinusoidal-in-position / white), gain-matched
  rescale, orthogonalized traversal. Each with a tiny-tensor invariant suite (band leak < 1%;
  permutation preserves marginals exactly; shared-draw reproduces iid marginals; envelope
  orthogonality).
- Hooks/eval/floors/ppl: `inherit_pg1.py` + `inherit_core.py` (REUSED verbatim).
- Site eigenbasis: **NEW** covariance job — accumulate Σ per site from the banked REGRAIN shards
  (CPU/GPU-light), eigendecompose fp64, bank (basis, spectrum, cumulative-energy quantiles);
  band edges at frozen quantiles {50%, 80%, 95%, 99%, 100%} of cumulative energy.
- Traversal + dose: REGRAIN `f_steer` machinery (REUSED) + **NEW** two-sign fine grid, gain-match
  cell, ⟨x,v⟩ cross-term telemetry, dictionary-FVU manifold proxy (banked m=1 dictionary,
  REUSED).
- Arm W: invariant_core streaming pattern + `comwrite_core.u_wr` + banked U_unt bases (REUSED);
  **NEW** pure profile math: energy of ΔW columns/rows in Σ-band coordinates; alignment summaries.
- Arm V: **NEW** level-set sampler (energy-constrained rank-k draws with dispersion telemetry:
  pairwise principal-angle records for every null ensemble — henceforth mandatory program-wide);
  Grassmannian distance math from `gauge`/`reuse_estimators` surfaces (REUSED).
- Attention n_eff: **NEW** small capture — per-item attention-mass participation ratio at the
  site's downstream layers (one forward with attention outputs kept; used to *fit*, not assume,
  the cancellation law).
- Stats: house bootstrap/BH surfaces (REUSED).

---

## §4 Arm K — the coherence trio + the cancellation law (the MDE)

### §4.1 Cells (discovery; promoted subset sealed once)

1. **P1 — shared vs iid Gaussian.** At matched per-token R² (two frozen levels, read from the
   REGRAIN frontier artifact at Gate-0: one benign, one mid): iid draws (REGRAIN cell reproduced)
   vs one draw broadcast to all positions. Both readouts.
2. **P1g — the cancellation-law sweep.** Coherence group size g ∈ {1, 4, 16, 64, 256, all}:
   positions partitioned into blocks of g sharing a draw. Fits damage(g) against the measured
   n_eff; the 1/√g reference drawn on the figure, the fit exponent reported with CI.
3. **P2 — quantization, decohered.** Original quant error vs token-permuted error at identical
   marginals (two Δ levels). VQA is the primary readout (the banked anomaly lives there).
4. **P3 — subspace removal, decohered.** Shared rank-k random subspace (the classical em-null)
   vs an independent random subspace per token, matched rank and per-token removed energy
   (k from the REGRAIN artifact's frontier rows).
5. **Anchors:** identity; rotated-error; the REGRAIN frontier rows re-run for continuity.

### §4.2 Frozen rules

δ_K per readout = the half-width of the iid-ensemble band at the matched level (discovery,
journaled pre-adjudication). **H_coherence(cell)** iff the coherent cell's damage exceeds its
matched independent twin's band by CI-lo > δ_K, at both frozen levels, BH over the promoted
family on the sealed pass. **H_spectrum-suffices** iff no trio cell clears. The g-sweep is
measurement (CI-reported), not gated. Sealed promotion: the trio at the level where discovery
shows the larger separation (≤6 cells).

### §4.3 Why every landing teaches (already tabled in §1.2)

The trio is three independent instances of one question — *does the sequence-axis carry
susceptibility?* — asked through three different corruption geometries. Concordance in either
direction is the finding; discordance (e.g., P1 coherent-heavy but P3 flat) is the most
informative landing of all: the coherence axis would then be readout- or geometry-conditional,
and the surface (Arm S) is exactly the instrument that maps such conditionality.

---

## §5 Arm S — the bi-spectral surface

### §5.1 Design

For each site (L0, L14), readout r, and sign s ∈ {add, delete}: inject perturbations with power
confined to (feature-band b × sequence-mode ω), at two frozen amplitudes, ≥3 draws:

- **Feature bands b:** the five cumulative-energy quantile bands of the site's Σ (§3), plus the
  named-object rows: span(U_unt) (q/k input convention, transported to the residual site as
  disclosed approximation), span(U_wr-activation-footprint), and the REGRAIN B* span — the
  program's named subspaces become *rows of the surface*, directly comparable to their bands.
- **Sequence modes ω:** DC (one draw, all positions), low-frequency (sinusoidal envelope, 2
  frozen frequencies), white (iid). Image-token-only and text-token-only masks as a stratifier
  (the stream axis, frozen as a covariate, not a third dimension).
- **Deletions** are band-projections out (at matched removed energy per band); **additions** are
  band-noise in (at matched injected energy).

Output: the estimated surface Ŝ_r(b, ω, s) with CIs — one heatmap per (readout × site × sign),
eight small matrices that summarize everything this program has ever asked about "what matters
where."

### §5.2 What the surface settles (all measurement, no gates)

Disjoint support between the VQA and ppl surfaces = H_disjoint-support made pictorial and
quantitative (an overlap coefficient with CI, frozen formula). The U_unt row vs its energy-band
neighbors = the positive control embedded in the surface itself. The B* row vs the top band =
R1b's energy law re-expressed as two adjacent rows. Amplitude pairs = the finite-radius
disclosure made visible (cells that scale quadratically vs not).

---

## §6 Arm A — the asymmetric direction, adjudicated

1. **A1 fine two-sign dose curve.** α ∈ ±{0.25, 0.5, 1, 2, 3}σ₁ on PC1, both readouts, 3 seeds:
   the curve *shape* separates H_cubic (smooth, odd-term growth) from H_boundary (kink at α*).
2. **A2 the mean-shift null (the favored competitor).** (i) Gain-matched cell: pure rescale
   x → c(α)·x with c matched per item to PC1's realized rms change; (ii) orthogonalized
   traversal: v ⊥ h̄ and mean-centered, re-run; (iii) ⟨x,v⟩ cross-term telemetry logged per token.
   **H_mean-shift** iff the gain cell reproduces ≥ the frozen fraction (0.8) of the +3σ collapse
   AND the orthogonalized traversal's asymmetry shrinks below the random-direction band.
3. **A3 the manifold proxy.** Dictionary FVU of x+αv vs α, correlated with damage across the
   grid; certifies (or bounds) the proxy either way.
4. Controls: matched-norm random directions, rotated-PC1 (both REUSED from f_steer), and the
   REGRAIN cells reproduced for continuity.

Adjudication precedence frozen: H_mean-shift tested first (it is the cheapest and the strongest
competitor); surviving asymmetry then routed by curve shape (A1) and proxy correlation (A3);
survival of all three = **H_direction-primitive**, the clean version of lead 1, flagged for a
confirmatory successor with sealed items.

---

## §7 Arm W — the write–read–data triangle

CPU-dominant. For each (L, matrix-type): stream the 24-FT ΔW family (invariant_core pattern),
compute the **write-energy profile across the Σ-bands of the corresponding input activations**
(covariance from the banked/extended harvest at the matching site convention; post-norm
approximation disclosed); place U_unt and U_wr on the same axis; overlay the lazy-training
prediction (write density ∝ data covariance — the parameter-free null curve). The behavioral
form H enters from Arm S at the measured sites: the (Σ, H, Ω) pairwise alignment summaries per
site close the triangle. **H_ntk-aligned / H_offset / H_stratified** per §1.2; the deliverable
is the profile map regardless (F-W1) — the first figure in the program where *what fine-tuning
writes*, *what the data varies*, and *what behavior reads* share one coordinate system.

## §8 Arm V — instrument integrity (runs first among GPU arms)

1. **V1 positive-control gate (program-gating).** The instrument must re-detect `U_unt`'s
   beyond-energy criticality: band-matched deletion of span(U_unt) vs its energy-band twin must
   separate on ppl (rule recomputed from the invcore artifact's effect direction; threshold
   calibrated on discovery). A miss routes the program to instrument repair before any surface
   cell is interpreted — by construction a lesson about the instrument, never about the model.
2. **V2 level-set dispersion.** For the REGRAIN energy ladder's regime (rank 25, E = 25%):
   sample the constrained ensemble, record pairwise principal angles → the measured Grassmannian
   diameter of the null that R1b actually explored. **H_thin-ball** iff the diameter is below
   the frozen fraction of the unconstrained rank-25 diameter.
3. **V3 the fat-level-set cell.** Rank 25 at E ∈ {3%, 5%}: direction-dependence probed where
   admissible subspaces genuinely differ (dispersion telemetry proves it), against matched-energy
   twins. Reappearance of direction-dependence = the energy law receives its domain of validity;
   continued isotropy = the law strengthens and simplifies Arm S's interpretation. Both are
   calibrations the program keeps forever.

## §9 Statistical analysis plan

Per-item bootstrap CIs everywhere; ≥3 draws per stochastic ensemble, bands reported; BH q=0.10
confined to Arm K's promoted sealed family; S/A/W/V are CI-reported measurements with frozen
summary formulas (overlap coefficient, fit exponents, profile distances) and no sealed exposure.
Dispersion telemetry (pairwise principal angles) is mandatory for every subspace-null ensemble in
every arm — the V2 lesson applied program-wide from day one. "Robust" only where two readouts or
two sites agree in sign.

## §10 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| the surface framework is elegant (the author built it) | confirmation pull | the framework's own kill-tests lead the program (K can collapse the second axis; V can certify the thin ball); §14's blind grid; the critic briefs against the synthesis first |
| no quadratic regime | "surface" over-interpreted | two amplitudes per cell; finite-radius language frozen in the result-doc template |
| band/mode injectors imperfect | smeared cells | purity asserted numerically per injector; realized (not nominal) coordinates reported per cell |
| n_eff assumed | cancellation law mis-fit | n_eff measured from attention maps; the fit uses measured values |
| post-norm vs pre-norm site conventions (Arm W) | profile mis-registration | approximation disclosed; both conventions computed for one layer as a sensitivity row |
| arm sprawl | shallow execution | V gates first, K is the only sealed arm, S/A/W are droppable-by-pivot without orphaning a verdict |

## §11 Novelty + citation gate (claim-level at freeze)

Nearest literatures, each to be claim-verified: perturbation/robustness studies of activation
noise (iid injections are common; *coherence-controlled* injections at matched per-token fidelity
are not, to our knowledge — verify), activation-patching methodology (patches are coherent
edits; the iid/coherent contrast is not isolated — verify), quantization-robustness (weight/act
quantization studied for efficiency, not as a probe of readout geometry — verify), NTK/lazy
training (the Ω ∝ Σ prediction — the program's first direct test on third-party fine-tunes),
attention-as-averaging noise robustness (theory exists for attention denoising — verify and cite
as consistent-with). Claimable novel legs, pending the gate: (a) the coherence axis of behavioral
susceptibility, isolated at matched fidelity; (b) the bi-spectral surface as an instrument;
(c) the level-set dispersion critique of energy-matched subspace nulls; (d) the norm-coherence
(mean-shift) control for steering claims. Published overlaps → mechanical relabel; every leg
re-checked before freeze.

## §12 Blind protocol + runbook (strict order; autonomous)

Per arm: Gate-0 → weight-free dry-runs → offline gate → FREEZE → calibration (journaled) →
discovery → (K only: promote → sealed once) → result sections + figures.

0. **Gate-0:** ledger re-grep; REGRAIN/GRAIN banks + shards + frontier artifact located and
   sha-verified; sealed-exposure audit of the reused halves; Σ eigenbasis job run + band edges
   frozen from quantiles; injector purity suite green on real activations; ppl gate green;
   attention-capture smoke; U_unt/U_wr bases loaded + validated.
1. **Weight-free dry-runs:** every §3 NEW injector invariant; level-set sampler telemetry;
   profile math on planted spectra; adjudicator label reachability (every §1.2 branch reachable,
   mutually exclusive per arm).
2. **Order:** V first (integrity before interpretation) → K (MDE) → S ∥ A → W (CPU throughout) →
   synthesis. §14 re-affirmed per arm pre-adjudication.
3. **Pivot table:** V1 positive control misses → instrument-repair branch (band definitions and
   site conventions audited, one repair iteration, re-gate; still missing → program reports the
   instrument boundary + S/A run DESCRIPTIVE-only); K discordant across cells → S runs with the
   coherence axis marked conditional; injector purity trips → cell VOID, family continues;
   L14/L8 budget pressure → frozen drop order (L8, then A3, then S's low-frequency modes);
   any arm hard-blocked → journal + continue others; UNRUN never imputed.
4. **Closeout:** numbered lessons (§2 reporting rule); §14 grid 1:1; the full §13 suite + atlas
   rendered; critic with artifact recomputation (briefed to attack the synthesis first);
   post-critic regeneration including ledgers + thumbnails; RESEARCH_INDEX + README same commit;
   the synthesis reads K×S×A×W×V against §1.2 — with the three-form triangle stated as the
   hypothesis-to-kill it is.

## §13 The figure suite (first-class instrument; every figure carries its own reading guide)

**Discipline (binding).** Every quantitative figure: number + CI + matched-null overlay;
provenance footer (run id · SHA · input hash · tag); colorblind-safe; PNG + PDF; full-sweep rule
(all swept points, all component curves — raw, difference, floor, intact, CI bands, null bands).
**Every figure additionally carries, on the figure itself:** (i) a plain-language finding title
(a sentence, not a label); (ii) a "how to read this" caption block; (iii) an **outcome-pattern
legend** — small schematic insets showing what each adjudication branch would look like on these
axes, so a reader can see which lesson landed without the text. Galleries and schematics are
labeled DESCRIPTIVE/SCHEMATIC. Post-critic regeneration covers every panel + the atlas. Closeout
assembles `results/bispec_figs/atlas.html` — the browsable, self-contained gallery with
per-figure provenance and the reading guides inline.

- **F-0 (SCHEMATIC, built pre-freeze, data-free).** *The map of the program on one page.* The
  (feature-band × sequence-mode) plane drawn as a grid; every historical instrument and REGRAIN
  frontier family placed as a labeled region (iid Gaussian = white×white; em-null = top×DC;
  quantization = white×correlated; the m=1 splice; the named subspaces as rows). How to read:
  each BISPEC cell fills one square of this map; the program is "measure the empty squares."
  Outcome legend: the two candidate end-states (surface varies along both axes vs collapses to
  one axis) drawn as toy heatmaps.
- **F-K1 (headline).** *Does coherence carry cost?* Triptych of paired bars (P1, P2, P3):
  coherent vs independent twin, both readouts, CI whiskers, matched-twin band shaded, δ_K line.
  Reading guide: "each pair is the same corruption twice — only its arrangement across tokens
  differs; the gap between paired bars is the entire result." Outcome insets: equal bars →
  spectrum-suffices lesson; separated bars → coherence-axis lesson; mixed → conditionality
  lesson (with which follow-up each triggers).
- **F-K2.** *The cancellation law.* Damage vs coherence-group-size g, log–log, both readouts;
  measured-n_eff vertical band; 1/√g reference line; fit exponent ± CI annotated on the curve.
  Reading: slope ≈ −½ means attention averages noise like an ideal pool; flatter means
  structured routing; the intercept at g=all is P1's coherent cell.
- **F-K3.** *Continuity with the past.* The REGRAIN frontier rows reproduced beside their BISPEC
  re-runs — same axes, both provenances — certifying the harness before anything new is read.
- **F-S1 (the program's central figure).** *The susceptibility surface.* Heatmap grid Ŝ_r(b, ω)
  per (readout × site × sign): feature bands on the y-axis (with the U_unt / U_wr / B\* named
  rows highlighted), sequence modes on x, cell color = damage, cell annotation = CI half-width,
  hatching = amplitude-nonlinearity flag. Side-by-side VQA and ppl panels with a computed
  support-overlap coefficient between them printed on the divider. Reading guide: "a capability
  is a region of this plane; two capabilities that share no dark cells are read from different
  structure — this is the program's oldest claim, now as a picture with error bars." Outcome
  insets: disjoint-support pattern vs shared-support pattern vs single-axis collapse.
- **F-S2.** *Full-sweep dose panels.* Per band: damage vs amplitude, all modes overlaid, quadratic
  reference dashed — the finite-radius disclosure made visible per cell.
- **F-S3.** *The named-subspace rows.* U_unt, U_wr-footprint, and B\* rows extracted and plotted
  against their same-energy band twins with CIs — three one-row stories: the conserved core
  (expected to separate: the embedded positive control), the write channel, and the energy-core
  handle, each with its outcome legend.
- **F-A1.** *The shape of the asymmetry.* Two-sign fine dose curves, PC1 vs all controls, with
  the three mechanism templates (smooth-cubic / kinked / gain-matched-overlay) drawn as labeled
  reference shapes behind the data. Reading: "whichever template the solid curve hugs is the
  mechanism; the gain-matched overlay sitting on top of the PC1 curve is the mean-shift lesson."
- **F-A2.** *The cross-term made visible.* Per-token ⟨x,v⟩ distribution; realized norm-change
  trajectories under ±α; the gain-matched cell beside the true traversal, both readouts.
- **F-A3.** *The manifold proxy.* Damage vs perturbed-point dictionary-FVU scatter across the
  grid, per direction class, with rank correlation ± CI — certifying (or bounding) a reusable
  boundary detector either way.
- **F-W1.** *Where fine-tuning writes, on the data's own axes.* Depth × Σ-band heatmap of
  consensus-write energy, per matrix type; U_unt and U_wr positions marked; the lazy-training
  prediction drawn as the parameter-free reference profile. Reading: "cells above the reference
  = writing hotter than the data varies; below = colder; the vertical stripe pattern vs diagonal
  pattern distinguishes H_ntk-aligned from H_offset at a glance" (both drawn as insets).
- **F-W2.** *The triangle.* Per measured site: the three pairwise alignments (Σ·H, Σ·Ω, H·Ω) as
  a single annotated triangle glyph per site, sized by confidence — the synthesis object drawn
  honestly small, as the hypothesis-to-kill it is.
- **F-V1.** *How big was the ball?* Pairwise principal-angle distributions of energy-constrained
  ensembles vs energy fraction; the unconstrained reference distribution; the R1b operating
  point marked. Reading: "if the 25%-energy distribution hugs zero, R1b's 'direction-free' was
  measured inside a keyhole — the lesson is the keyhole's measured size."
- **F-V2.** *The positive control.* U_unt deletion vs its energy-twin band, ppl readout, the
  gate threshold drawn — the figure that licenses every other panel.
- **F-V3.** *Direction returns (or doesn't) at low energy.* Direction-dependence vs energy
  fraction with dispersion telemetry inset — the energy law receiving its domain of validity.
- **F-SYN (dashboard).** The §1.2 tables rendered as a lesson-board: every branch shown, landed
  branches lit, each with its one-sentence lesson and figure pointer — the one-glance record
  that *every* outcome taught, per the program's charter.
- **Gallery (DESCRIPTIVE).** For the most susceptible and least susceptible cells of F-S1:
  side-by-side model outputs (answers/captions) under matched perturbations — the qualitative
  face of the surface, null-paired, never evidence alone.

**Budget note:** figure forwards (gallery + F-K3 continuity) ≈ 1–2 GPU-h inside §15.

## §14 Pre-registered prediction grid (author's blind predictions)

| # | quantity | prediction | result | verdict |
|---|---|---|---|---|
| B1 | K/P1 | shared ≫ iid on ppl (≥10× damage at matched R²); VQA gap smaller | — | — |
| B2 | K/P1g | fit exponent within [−0.6, −0.4] (attention pools like an average); measured n_eff 10²-ish | — | — |
| B3 | K/P2 | permuted quant loses ≥ half its VQA damage (coherence carries it) | — | — |
| B4 | K/P3 | per-token subspaces ≪ shared at matched rank+energy (em-family re-scoped) | — | — |
| B5 | S | disjoint-support: VQA dark cells in (white×fine/quant-like) region, ppl dark cells in (DC×top-band); overlap coefficient < 0.3 | — | — |
| B6 | S named rows | U_unt row separates from its band twin (positive control embedded); B\* row ≈ its band twin (R1b re-expressed) | — | — |
| B7 | A | **H_mean-shift** — the gain-matched cell reproduces ≥0.8 of the collapse; the row I promoted my own lead behind | — | — |
| B8 | W | **H_stratified** — mid-band displacement on MLP types, top-band alignment on attention types; clean H_ntk-aligned does not land | — | — |
| B9 | V2 | **H_thin-ball** — the 25%-energy ensemble's diameter < 0.3× unconstrained | — | — |
| B10 | V3 | direction-dependence reappears at E ≤ 5% (the energy law is a high-energy statement) | — | — |
| B11 | V1 | the positive control re-detects (gate green first try) | — | — |
| B12 | program | the surface exists (both axes live), lead 1 resolves as mean-shift, lead 2 resolves as stratified offset — and the program's headline is the surface itself | — | — |

Filled 1:1 at adjudication, whatever lands; misses stay visible (the grids have earned their
keep for five studies running — REGRAIN's taught the most *because* it scored worst).

## §15 Compute budget

- **V:** ≈ 3–5 GPU-h (positive control + level-set cells) + CPU sampling.
- **K:** ≈ 5–8 GPU-h (trio × levels × draws + g-sweep + sealed pass).
- **S:** ≈ 12–20 GPU-h (2 sites × 2 signs × 5+3 bands × 3 modes × 2 amplitudes × 3 draws,
  batched; frozen drop order under pressure).
- **A:** ≈ 4–6 GPU-h. **W:** CPU + ≈ 2–3 GPU-h (covariance harvest extension). Figures ≈ 1–2.
- **Total ≈ 30–45 GPU-h + CPU.** Protected curiosity slices: the fat-level-set cell (V3) and the
  named-subspace surface rows (F-S3) — the cells most likely to return the quiet answer and most
  valuable when they don't. Unspent budget does not roll.

## Freeze checklist (per arm)

- [ ] §3 ledger re-grepped; NEW injectors + sampler + profile math confirmed absent then scoped;
      REGRAIN/GRAIN bank shas verified.
- [ ] Gate-0 complete (Σ eigenbases + band edges frozen; injector purity green on real
      activations; sealed-exposure audit; ppl gate; U_unt/U_wr loaded; n_eff capture smoke).
- [ ] Weight-free dry-runs green (injector invariants; sampler telemetry; profile math on planted
      spectra; every §1.2 branch reachable).
- [ ] Threshold recipes frozen (δ_K, gain-match fraction 0.8, overlap coefficient formula,
      thin-ball fraction 0.3, drop orders); §14 re-affirmed; journal open with this doc as
      entry one.
- [ ] §11 lit gate run; re-scoping applied pre-freeze.
- [ ] §13 suite bound into each arm's job plan (figures are stage outputs; F-0 schematic
      committed pre-freeze; reading guides + outcome legends from the first render).
- [ ] Tag `bispec-<arm>-freeze-<date>` + SHA + UTC; execute §12 autonomously.
