# PRE-REGISTRATION — W12 / Gain vs Routing: the form of the LM re-weighting

**The lineage program's most load-bearing word is "re-weighting," and it is unpinned. Is the
LM-install ΔW a *gain* change (rescale existing input→output direction pairs — diagonal in
W_before's SVD basis) or a *routing* change (recombine existing directions into new couplings —
off-diagonal), and is any of it *out-of-span* (genuinely new directions)? Measure it, instrument-free,
on the weights — with the dimension-counting null the existing literature mostly omits.**

- **Status:** PRE-REGISTRATION, frozen before the real ΔW decomposition is computed (§9). Post-freeze
  **exploratory extension** (workstream **W12**; executes the deferred §7 W1 "parameter-space
  interpretation" deepening). **NO confirmatory weight** (parent §2.5): it enriches/qualifies the W7
  synthesis + the conceptual note (`2026-05-31_conceptual_lessons.md` §2-Computation, §3.6) — it
  cannot overturn anchors A1/A2.
- **Parent spec (frozen):** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10`
  (`80b1167`). Inherits §2.0 split, §4 control trinity, §5 SAP, §6 blind protocol, §7.0 schema.
- **Siblings reused:** W1 (the real-tower ΔW + the eff-rank machinery); GraftLM E4 (the *no-retrain
  weight-graft → capability* harness — the §6C causal test is GraftLM E4 with a gain/routing
  truncation instead of a rank-k one); W11 (the SigLIP/base-init gate; the KL≠capability lesson).
- **Freeze of record:** tag `w12-gain-routing-prereg` at the §9-step-3 commit, UTC-stamped, before
  any real ΔW is projected.
- **Compute:** AWS `pg` (or CPU box). The decomposition is **CPU, instrument-free, on cached weights**
  (~free); the §6C causal reconstruction is ~2–4 GPU-h (forward-only, reuses the GraftLM eval harness).
- **Design doctrine (inherited):** Platt strong inference · blind analysis · **controls beat the
  right null** (here: a *matched random matrix*, not zero) · ICH E9 estimand discipline ·
  provenance-first · claims backed by number + CI + null before any figure.

> **Provenance discipline (parent CLAUDE.md).** No baseline number is baked into prose. The W1
> eff-rank / rel-Frob anchors and the GraftLM CEILING/FLOOR are **recomputed from their artifacts**
> (`w1_real_dw/`, `results/e4_*`) at analysis time and cited with the read-time SHA.

> **fp64 mandate (repo spectral-roundoff trap).** All SVDs, projections, and energy sums run in
> **float64**. fp32 has a known roundoff floor on cos-gram / spectral diagnostics in this repo
> (`modal_b200_ogbench_gotchas`); the gain (diagonal) energy is small relative to total and is exactly
> where fp32 error would masquerade as signal. Preflight asserts the fp64 reconstruction identity
> (§9-1c).

---

## 1. Mission tie-in, question, competing hypotheses

**Mission tie-in.** A1+W1+W4+W9+W11 establish *that* the LM is rewritten full-rank, in-span, without
new SAE features, overwriting its prior capability. The conceptual note shows the mechanism word
"re-weighting" connotes **gain** (volume knobs) while the LLM literature (Jin et al. 2508.16546; Si
et al. 2505.23099; DoRA 2402.09353) leans **routing** (singular vectors rotate, values ~frozen). W12
settles it for PaliGemma — and does so more rigorously than the cited LLM work, which reports raw
rotation/angle without controlling for the dimension-counting baseline (§5 N3).

**The object.** For each LM decoder weight matrix, `ΔW = W_after − W_before`. Put it in W_before's
SVD basis, `W_before = U Σ Vᵀ`, and form `M = Uᵀ ΔW V`. The decomposition (exact; orthonormal U,V so
`‖ΔW‖² = ‖M‖² + ‖ΔW_⊥‖²`):

| component | formula | exact meaning (no first-order assumption) |
|---|---|---|
| **gain** | `‖diag(M)‖²` | keeps each existing pairing `v_i → u_i`, rescales it |
| **in-span routing** | `‖offdiag(M)‖²` | creates cross-couplings `v_j → u_i` (i≠j) among *existing* directions |
| **out-of-span / new** | `‖ΔW‖² − ‖M‖²` | energy in output/input directions outside W_before's span (intruder dimensions) |

(The reading "gain = singular-value change `dσ`" is only first-order — valid when vectors barely
rotate; the *exact* reading above — rescale-existing-pairing vs create-cross-coupling — is what we
report, with `dσ` as a cross-check, §6B.)

**Competing hypotheses + falsification.** All stated **relative to the matched random-matrix null**
(§5), because raw fractions are dimension-dominated (a random ΔW is ~`1−1/r` "routing" for free).

| Hypothesis | Meaning | Killed by |
|---|---|---|
| **H_gain** | the rewrite preferentially **rescales existing pairings** — diagonal energy **enriched** ≫ the `1/r` random baseline | gain-enrichment CI overlaps 1 (diagonal at chance) |
| **H_routing** | the rewrite **recombines** existing directions — off-diagonal energy **structured** (concentrated in a low-dim top subspace) **above** the random spread, gain at/near chance | routing energy spread like the random null (no concentration) **and** gain enriched |
| **H_new** | substantial **out-of-span** energy (new directions) above the null | out-of-span fraction ≤ null (would *confirm* W8 in-span, not H_new) |
| **H_null** | the whole split (gain-enrichment, routing-concentration, out-of-span) is within the matched-random-matrix + method null | every metric within the null band at pre-set FDR |

H_gain and H_routing make **opposite** predictions on **gain-enrichment** and **routing-concentration**
— that pair is the crucial cut (§2.4 analog). The literature predicts **H_routing**; W8 predicts
**out-of-span ≈ 0** (¬H_new).

---

## 2. Estimand (ICH E9)

- **Population:** the LM decoder weight matrices — **26 layers × {Q, K, V, O, MLP-gate, MLP-up,
  MLP-down}** (the unit of analysis is one `(layer, projection)` matrix). Embeddings/final-norm
  excluded (different role; logged). Report per-projection-type and per-depth, not pooled.
- **Treatment/object:** `ΔW = W_after − W_before`. **AFTER = PG2-3b-pt LM** decoder weights; **BEFORE
  = base gemma-2-2b** decoder weights (the A1 PRIMARY-B / W1 extraction — *the substrate-install delta
  the conceptual note's "re-weighting" refers to*). PT→Mix is a logged secondary (§ secondary), not
  the headline.
- **Variables (primary):** per matrix — **gain-enrichment** `E_gain = (‖diag(M)‖²/‖M‖²) / (1/r)`
  (r = #singular values; `1/r` is the random expectation), **routing-concentration** `C_route`
  (fraction of off-diagonal energy in the top-k singular block vs the random-uniform expectation),
  **out-of-span fraction** `f_⊥ = (‖ΔW‖²−‖M‖²)/‖ΔW‖²`. **Secondary diagnostics:** per-index Δσ_i,
  per-index `cos(u_i^b,u_i^a)`/`cos(v_i^b,v_i^a)`, principal angles between top-r subspaces (Jin-style),
  DoRA per-column ΔM–ΔD correlation (to place us on the FT −0.62 / LoRA +0.83 axis).
- **Causal variable (§6C):** `R_cap` (and `R_KL`) recovered by a **gain-only** reconstruction
  `W_before + U·diag(M)·Vᵀ` vs a **routing-only** `W_before + U·offdiag(M)·Vᵀ` vs **full** `W_after`,
  measured on the GraftLM behavioral harness.
- **Intercurrent events:** a near-zero-ΔW matrix (rel-Frob below a pre-set ε) is reported but excluded
  from enrichment ratios (unstable denominator); a rank-deficient W_before handled by the §3 shape rules.
- **Summary:** per-matrix metrics with CIs (§7); distributions + per-type/per-depth profiles, not a
  single mean. The headline is the **enrichment/concentration relative to null**, never the raw fraction.

---

## 3. Design and what each piece adds

**Tier 1 — the decomposition (CPU, instrument-free, headline).** For each matrix: fp64 SVD of
W_before; `M = UᵀΔWV`; the three energy components; the secondary spectra. **Matrix-shape handling
(rigor):** for **square full-rank** W_before (attention Q/K/V/O), U,V are complete ⇒ `f_⊥ ≡ 0` by
construction (everything in-span — report it but it carries no information there); **out-of-span is
only meaningful for rectangular** matrices (MLP up/gate: output dim > input ⇒ U incomplete ⇒ new
*output* directions possible; MLP down: input dim > output ⇒ V incomplete ⇒ new *input* directions),
where `f_⊥` is the genuine intruder-dimension signal and the cleanest test of W8's in-span claim.

**Tier 2 — null calibration (§5).** The decomposition numbers are *meaningless raw* — calibrate every
one against a matched random matrix. This is the methodological core and the contribution over the
cited LLM work.

**Tier 3 — the causal test (§6C, GPU, the payoff).** The energy split alone doesn't say which
component carries the *capability* (the program's KL≠capability lesson). Reuse the GraftLM E4
no-retrain harness with a **gain/routing** truncation instead of rank-k: does freezing routing
(gain-only) preserve capability, or does freezing gain (routing-only)? This connects the weight
decomposition to the doc's thesis (capability lives in the computation) and is the SVF/Transformer²
(gain-only) vs SVFT-off-diagonal (routing) prediction, measured causally on PaliGemma.

**MDE (parent §2.4 analog):** Tier-1 **gain-enrichment + routing-concentration vs the §5 null**.
Those two settle gain-vs-routing. The causal test and the secondary spectra corroborate and assign
the capability.

---

## 4. Data

- **Weights:** PG2-3b-pt LM decoder + base gemma-2-2b decoder, exact `repo@revision` SHAs pinned in the
  manifest (the A1/W1 extraction). **No activations, no SAE, no data** for Tier 1 (it is a pure
  weight-space measurement) — Tier 3 reuses the GraftLM RefCOCO/eval harness.
- **Base-init gate (the dominant confound — §8).** Verify base gemma-2-2b is PG2's *exact* LM init
  (revision, tokenizer, tensor shapes) before any ΔW is formed; mismatch contaminates ΔW and every
  downstream split. This is the same gate W11 used on the SigLIP side; here it underwrites the entire
  W1/W12/F2 "full-rank rewrite" line. HALT on mismatch (§9-1a).

## 5. Controls — calibrate against the *right* null, not zero

- **Positive control (arithmetic validity).** Synthetic ΔW with **known** splits: (a) pure-gain
  `U·diag(g)·Vᵀ` → pipeline must report gain-fraction ≈ 1; (b) pure-routing `U·offdiag·Vᵀ` →
  routing ≈ 1; (c) pure-out-of-span (energy orthogonal to U/V) → `f_⊥` ≈ 1. Fail → decomposition code
  is wrong, HALT.
- **N3 matched random-matrix null (THE control).** For each real matrix, draw random ΔW_rand matched
  in shape and Frobenius norm (Gaussian; also a rank-matched variant). Its **expected** raw split is
  gain ≈ `1/r`, routing ≈ `1−1/r` — i.e. *raw "routing-dominant" is the null, by dimension-counting.*
  Report the **real ΔW's gain-enrichment over E[gain | random]** and **routing-concentration over the
  random's uniform spread**. ≥30 random draws → a null *band* (percentiles), not a point. **Every W12
  conclusion is stated as enrichment/structure above this band.**
- **N1 identity.** W_after = W_before ⇒ ΔW = 0 ⇒ all metrics null/undefined; sanity floor.
- **Degeneracy control.** Near-equal singular values make U,V rotation *within* a degenerate block
  non-identifiable, inflating apparent routing. Detect degenerate blocks (gap < pre-set tol); report
  routing at the **block/subspace** level (principal angles between matched subspaces) for those, not
  per-vector — so degeneracy can't masquerade as routing.
- **fp64 + reconstruction identity** (§9-1c): assert `‖U M Vᵀ − ΔW_in-span‖/‖ΔW‖ < 1e-10`.
- **Stratification.** Q/K/V/O/MLP reported separately (attention vs MLP may differ); per-depth profile.

## 6. Metrics and frozen decision rules

Thresholds calibrated on the **synthetic positive control + the N3 null band** before unblinding (§9).

### 6A — gain vs routing (the cut)
- `E_gain` = gain-enrichment over the random `1/r`. **Rule:** `E_gain` CI **> a pre-set τ_gain**
  (τ from the null band, e.g. the 99th pct) → real gain structure (H_gain support). CI overlapping 1
  → diagonal at chance (no preferential rescaling).
- `C_route` = top-k off-diagonal concentration over the random-uniform expectation. **Rule:** `C_route`
  **above** the null band → **structured** routing (recombination concentrated in a top subspace,
  Si/Jin-style), not generic noise. Both `E_gain≈1` and `C_route` high → **H_routing** (re-routing,
  not re-weighting). Both enriched → mixed (report the split).

### 6B — cross-check spectra (corroborate, must agree)
Per-index `Δσ_i`, `cos(u_i^b,u_i^a)`, `cos(v_i^b,v_i^a)`, principal angles. Expect (if H_routing):
small `Δσ` (values stable) + low same-index cosine in the top block (vectors rotate) — the Jin/Si
signature. If the diagonal-energy story and the cosine/angle story **disagree**, report the
discrepancy (likely degeneracy — §5).

### 6C — which component carries capability (causal, GraftLM harness)
`R_cap`/`R_KL` for **gain-only**, **routing-only**, **full** reconstructions vs FLOOR (W_before) and
CEILING (W_after), on the frozen GraftLM RefCOCO + a text-forgetting (W11-A MMLU) probe.
- **Rule:** gain-only recovers ≥ (1−δ)·full → capability is gain-carried (SVF prediction). routing-only
  recovers ≥ (1−δ)·full → capability is routing-carried (SVFT/Jin prediction). Both partial → split,
  report the fractions. **KL≠capability lesson applies:** capability metric is primary, KL secondary.

### Honest scope statement (one line, mandatory in the result)
State which of {gain-enriched, routing-structured, out-of-span≈0} the data support, **relative to the
random-matrix null** — never quote the raw routing fraction as a finding.

## 7. Statistical analysis plan (frozen)
- Bootstrap/jackknife CIs on every per-matrix metric (resample over the singular-index dimension for
  within-matrix; report the across-matrix distribution per type/depth). No bare point estimates.
- N3 null as a **band** (≥30 draws), percentiles; enrichment = real vs band.
- BH-FDR q=0.05 across the (layer × projection) family for the "enriched above null" tests.
- Stability across the rank-matched vs norm-matched null variants reported.
- fp64 throughout; degenerate blocks handled at subspace level (§5).

## 8. Threats to validity (budget; stat ± syst)

| Threat | Effect | Mitigation |
|---|---|---|
| **Base-init mismatch** (BEFORE ≠ PG2's true init) | contaminates ΔW + every split; the dominant confound for W1/W12/F2 | §9-1a base-init gate, HALT on mismatch |
| **Dimension-counting artifact** | raw "routing-dominant" is trivially true | N3 random null; report enrichment/concentration only (§5) |
| diag(M) ≠ dσ when vectors rotate | "gain = Δσ" misreads | report the *exact* pairing-rescale vs cross-couple split; Δσ as cross-check only (§6B) |
| Singular-value degeneracy | rotation within a degenerate block fakes routing | subspace-level (principal-angle) reporting for degenerate blocks (§5) |
| fp32 spectral roundoff | small gain energy faked | fp64 mandate + reconstruction-identity assert (§9-1c) |
| Square full-rank ⇒ f_⊥≡0 | "in-span confirmed" over-read | f_⊥ only interpreted for rectangular matrices (§3) |
| Causal off-distribution recon | inflated/deflated R_cap | reuse GraftLM's validated mean/resample harness; capability metric primary |

## 9. Blind protocol + execution runbook (strict order; fail-fast)
1. **Preflight gate (HALT on any failure).** (a) **base-init match** — base gemma-2-2b = PG2 LM init
   (revision/tokenizer/shapes); (b) reproduce the W1 eff-rank/rel-Frob for one matrix from
   `w1_real_dw/` (pipeline-port check); (c) **fp64 reconstruction identity** `‖U M Vᵀ − ΔW_∥‖/‖ΔW‖ <
   1e-10` on one matrix.
2. **Develop on control data only.** Build the decomposition + null on the **synthetic positive
   controls + N3 random draws**; freeze τ_gain, the concentration threshold, and the degeneracy tol
   from the null band. **No peek at the real ΔW split.**
3. **Freeze.** Tag `w12-gain-routing-prereg` + commit SHA + UTC + controls SHA.
4. **Controls live (gate).** Positive control recovers the planted splits; N3 band measured; identity = 0.
5. **Unblind once.** Compute `E_gain`, `C_route`, `f_⊥` + spectra on the real ΔW (all 26×7 matrices)
   a single time; apply the frozen §6 rules. Then run the §6C causal reconstructions once.
6. **Figures + critic** (§10) on a different base model (parent §10).
7. **Fold into W7 + the conceptual note** — replace "re-weighting, form unmeasured" with the measured
   verdict (gain / routing / mixed), tagged DISCOVERY.

A **critic subagent on a different base model** reviews steps 4–5 before belief — specifically that no
conclusion is stated without the N3 enrichment baseline.

## 10. Artifacts, logs, and figure suite

### 10.1 Artifacts (`w12_gain_routing/` on the results volume)
- `weights_manifest.json` — W_before/W_after repo@rev SHAs, base-init gate result, per-matrix shapes/ranks.
- `decomposition.parquet` — per `(layer, projection)`: ‖ΔW‖, gain/routing/out-of-span energy + fractions,
  `E_gain`, `C_route`, `f_⊥`, degeneracy flags, + the null band percentiles per matrix.
- `spectra.parquet` — per-index Δσ, cosines, principal angles.
- `causal.json` — gain-only/routing-only/full R_cap + R_KL + CIs (§6C).
- `controls.json` (positive + N3 band + identity), `run.log` + `events.jsonl`, `artifact_registry.json`.

### 10.2 Figure suite (each backed by number + CI + null; PNG+PDF; provenance footer; critic-reviewed)
1. **`fig_w12_enrichment`** — *headline.* per-matrix gain-enrichment `E_gain` vs the N3 random band
   (shaded) — "is there real rescaling above chance?" at a glance.
2. **`fig_w12_split`** — stacked gain / in-span-routing / out-of-span fractions by projection type &
   depth, with the random-null split overlaid as the reference.
3. **`fig_w12_spectra`** — Δσ-vs-index and same-index-cosine-vs-index (the Jin/Si signature; rotation
   concentrated in the top block?).
4. **`fig_w12_causal`** — gain-only vs routing-only vs full R_cap (the "which carries capability" bar).
5. **`fig_w12_controls`** — positive-control planted-split recovery + the N3 null band + identity=0.

## 11. Pre-registered prediction grid (filled at unblinding)

| signal | H_gain | H_routing (lit-predicted) | H_new | H_null |
|---|---|---|---|---|
| gain-enrichment `E_gain` | ≫ 1 (above null band) | ≈ 1 (at chance) | — | within band |
| routing-concentration `C_route` | low | high (top-subspace structured) | — | at random spread |
| out-of-span `f_⊥` (rectangular) | ≈ 0 | ≈ 0 | > null | ≈ null |
| Δσ vs rotation (§6B) | large Δσ, vectors stable | small Δσ, top vectors rotate | — | both ≈ null |
| §6C causal carrier | gain-only ≈ full | routing-only ≈ full | — | neither |

The **MDE** is `E_gain` + `C_route` vs the §5 null. Pre-commit to reporting the full grid whichever way
it lands; the result must replace the conceptual note's "form-unmeasured" with the measured verdict.

## Appendix — method references
SVFT (diagonal=gain / off-diagonal=routing in W's SVD basis), arXiv:2405.19597 · DoRA (magnitude vs
direction; FT −0.62 vs LoRA +0.83), arXiv:2402.09353 · Shuttleworth et al., intruder dimensions
("LoRA vs Full FT: An Illusion of Equivalence"), arXiv:2410.21228 · Jin et al. (values frozen, vectors
rotate; principal angles), arXiv:2508.16546 · Si et al. (Weight Spectra), arXiv:2505.23099 · SVF /
Transformer² (gain-only), arXiv:2501.06252 · Salinas & Sejnowski, *Gain modulation* (Neuron 2000) ·
parent `prereg-v10` (`80b1167`); siblings W1 `w1_real_dw/`, GraftLM E4, W11 `e57447d`.
