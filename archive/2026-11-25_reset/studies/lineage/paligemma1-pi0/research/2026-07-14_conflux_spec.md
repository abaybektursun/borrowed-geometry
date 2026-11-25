# CONFLUX — is the shared fine-tune backbone the base model's sensitive subspace?

**A pre-registration.** Cached-weights, eval-only. No training. No cross-model leg.

---

## 0. Status & provenance

- **Type:** pre-registration (confirmatory core + a labelled discovery scan).
- **Freeze:** tag `conflux-v1` @ `<SHA-at-freeze>` · `<UTC-at-freeze>` (stamped at the freeze commit; nothing below is analysed against decisive data before this tag exists).
- **Program:** PaliGemma-1 lineage. Successor to HANDLE (`2026-07-13_handle_spec.md`), SPECTER (`2026-07-11_specter_spec.md`), CARRY (`2026-07-12_carry_spec.md`).
- **Model (single, frozen):** `google/paligemma-3b-pt-224` (Gemma-1, 18 decoder layers, d=2048). Eager attention only (the SDPA prefix-LM mask gotcha — `reference_paligemma_sdpa_wrong_forward`). **Cross-lineage firewall:** PG2/Gemma-2 is out of scope by construction; no cross-model claim is made or gated here.
- **Provenance rule (Principle #6).** Every motivating number below is a pointer to an artifact, recomputed at analysis time — never transcribed into a decision. Motivating pointers:
  - `handle_t.json` @ science/handle `0fe4684`: `cross_overlap_med`, `core_uwr_overlap_med`, `core_uunt_overlap_med`, `haar_p95`.
  - SPECTER operator + spike banks (S3, `reference_specter_instrument`) @ science/specter `1a4b23a`.
  - CARRY banked Q eigenvectors + stiff projector @ science/carry `e544b86`.
  These seed the design; they are **not** thresholds. Every threshold in §6 is frozen on control data only.

---

## 1. Question, hypotheses, falsification table

### 1.1 The question

We hold two subspaces of the d=2048 residual stream that were discovered in completely different ways:

- **U_bb — "the backbone."** HANDLE found that rank-20 cores extracted from 24 *different* fine-tunes' weight updates overlap each other far above the matched-rank floor (`cross_overlap_med` ≈ 0.83 vs `haar_p95` ≈ 0.04 per `handle_t.json`), yet overlap the two *known* shared structures — the consensus write `U_wr` and the conserved core `U_unt` — only ≈ 0.035 each. So there is a shared subspace every adaptation routes through, and it is **not** either structure we had already named. Call its rank-r shared estimate **U_bb**.
- **U_sus — "the sensitive subspace."** SPECTER measured, on the *frozen base model* with no fine-tuning and no labels, the top eigendirections of the activation-space susceptibility operator Q (the pullback Fisher/GGN). These are the directions where the model's outputs are most sensitive to a residual-stream perturbation. Call its rank-r top eigensubspace **U_sus**.

**These two were never compared.** CONFLUX asks the one question that decides whether they are the same object:

> **Does the shared fine-tune backbone U_bb coincide with the base model's sensitive subspace U_sus, beyond what shared energy alone would produce?**

### 1.2 Why the decision matters

The two landings lead to *different next programs*, so this is a real experiment (Phase 0):

- **If they coincide (beyond energy):** four threads snap into one object. The backbone gets an identity — it *is* the base model's sensitive subspace; CARRY's "fine-tuning writes into stiff directions" becomes "fine-tuning writes into the shared backbone *because* that is where the model is sensitive"; and SPECTER's damage-predictor and HANDLE's new shared structure are the same thing seen from two sides. The successor characterises *why that subspace is the universal skill route*.
- **If they do not coincide:** the backbone is a genuinely independent third shared structure — shared across all adaptations, yet not explained by curvature and (per HANDLE) not `U_wr`/`U_unt`. The successor's object is *"what is this backbone, if it is neither curvature nor the two known structures?"* — a sharper naming problem.

### 1.3 Competing hypotheses (mutually exclusive; the middle one is the boring one)

Let `o(A,B) = ‖AᵀB‖²_F / r ∈ [0,1]` be the rank-normalised subspace overlap (Haar floor `r/d`), computed by `gauge_rmt.subspace_overlap`.

| # | Hypothesis | One-line claim | Signature on the primary readout |
|---|---|---|---|
| **H_identity** | *curvature-identity* (the seductive unification — **held as a hypothesis-to-kill**) | U_bb **is** U_sus | `o(U_bb,U_sus)` beats the Haar floor **and** the energy-matched null; U_sus is a *better* partner for U_bb than `U_wr`/`U_unt`/an energy-matched draw |
| **H_energy** | *energy-coincidence* (the artifact) | Both merely live in the high-energy shell | `o(U_bb,U_sus)` beats the Haar floor but **not** the energy-matched null |
| **H_independent** | *independent-backbone* | The backbone is a distinct third structure | `o(U_bb,U_sus)` does **not** beat the Haar floor |

### 1.4 Falsification table (Principle #1 — each hypothesis names the observation that kills it)

| Hypothesis | Killed by |
|---|---|
| **H_identity** | `o(U_bb,U_sus)` fails to exceed the **energy-matched null** at the primary rank (CI-lo of the excess ≤ 0), **or** an energy-matched random subspace partners U_bb as well as U_sus does. |
| **H_energy** | `o(U_bb,U_sus)` exceeds the energy-matched null (excess CI-lo > 0) at the primary rank. |
| **H_independent** | `o(U_bb,U_sus)` exceeds the Haar floor (excess CI-lo > 0) at the primary rank. |
| **any** (→ VOID) | the energy-matched null **saturates** — its own overlap with U_sus reaches the saturation ceiling `c_sat` (§6), so the rung cannot discriminate identity from chance. Rung reported VOID, never as a hit (REGRAIN's low-rank/high-energy saturation lesson; `reference_regrain_instrument`). |

If no possible result could falsify H_identity, the design is broken — the energy-matched null and the reference-partner comparison are precisely what make it falsifiable.

---

## 2. Estimand (ICH E9 — five attributes + the exact instrument)

- **Population.** The 24 real PG1 fine-tunes' weight updates {ΔW_i} (the HANDLE/CARRY battery), and the frozen base PG1 forward on the SPECTER susceptibility item set.
- **Contrast.** `o(U_bb, U_sus)` measured against, in order of decisiveness: (a) the energy-matched null, (b) the Haar floor, (c) the reference partners `o(U_bb,U_wr)`, `o(U_bb,U_unt)`.
- **Variable (per unit).** Rank-normalised subspace overlap ∈ [0,1], per rank rung r and per residual layer L.
- **Intercurrent events.** Rank-dependence of overlap (floor grows as r/d) → compared **within-rung only**, never across. Gauge/massive-activation inflation → the sink-quotient control (§5). Operator identity ambiguity → the exact instrument is pinned below.
- **Summary measure.** FT-level median with a 95% pair-bootstrap CI (resample the fine-tunes); the **excess** over each null with its own CI; BH-FDR across the rank ladder.

**Exact instrument (Principle #13 — an estimand attribute).**
- **U_sus** := top-r eigenvectors of the materialised susceptibility operator Q on the **frozen base PG1, eager forward** (`carry_core.materialize_q(spikes_U, spikes_lam, band_bulk, basis, sb_slices)` → eigendecompose → top-r; equivalently `specter_core.stable_spikes` for the r≤8 spike regime). This is the **measured-operator** object (SPECTER M4), *not* the raw-ΔW out-of-span object — the two must never be conflated (`reference_fperp_two_objects`).
- **U_bb** := top-r eigenvectors of the mean core projector `M = (1/N)·Σ_i U_i U_iᵀ`, where `U_i = handle_core.core_basis(gauge_rmt.outlier_subspaces(ΔW_i, r))`. (The single-subspace estimator of the shared span whose pairwise version HANDLE reported as `cross_overlap_med`.)
- **Alignment key.** Every overlap is a pair `(rung r, layer L)`; per-unit results are paired by `(r, L)` across all partners and nulls.
- **Overlap statistic.** `comwrite_core.subspace_overlap` → `gauge_rmt.subspace_overlap` (the one /r-normalised in-repo implementation), same-shape asserted.

---

## 3. Design — the MDE and what each arm adds

**Minimum Decisive Experiment.** At the primary rank r* (§6), compute U_bb and U_sus, and test `o(U_bb,U_sus)` against the energy-matched null. One number, one decisive null. Everything else is the rank sweep and corroboration.

All six arms are **eval-only on cached weights** (banked ΔW, banked Q eigenvectors, banked SPECTER operator). No arm trains anything; no arm requires a forward pass beyond re-materialising banked operators.

| Arm | Adds | Cost |
|---|---|---|
| **O — overlap ladder (primary)** | `o(U_bb,U_sus)` across the rank ladder, each vs Haar floor + energy-matched null + reference partners `U_wr`,`U_unt`. The headline. | banked tensors |
| **E — energy adjudication** | The decisive control: is U_sus a *better* partner for U_bb than an energy-profile-matched random subspace? Separates H_identity from H_energy. Carries the saturation guard + VOID. | banked tensors |
| **D — per-layer** | Where in the 18-layer stack the coincidence (if any) concentrates. Full-stack heatmap. | banked per-layer Q + cores |
| **C — carrier three-way** | HANDLE named the top-8 spike subspace as the coherent-noise **carrier** (`handle_n_carrier.json`, τ=0.611). Is U_bb *also* the carrier? Three-way `bb ∩ sus ∩ carrier`. Tests whether backbone, sensitive subspace, and damage-carrier are one object. | banked spikes |
| **N — boundary characterisation** | If U_bb does **not** reduce to U_sus, characterise the residual `U_bb ⊖ U_sus`: its energy profile, whether it is the massive-activation/sink direction, its RoPE-frequency signature. Names whatever is left over. | banked tensors |
| **B — curiosity (cheap predictive)** | Does backbone-membership predict a held-out fine-tune's forgetting as well as susceptibility-membership? Correlate each held-out ΔW's off-U_bb vs off-U_sus energy fraction with that FT's banked forgetting. A predictive angle with **no training**. | banked ΔW + banked battery scores |

**Rank ladder** (reused from HANDLE, `handle_core.ladder_ks`): `K = {5, 10, 20, 50, 150, 350, 679}`. r=20 is HANDLE's core rank; r=350 is HANDLE's k_half; r=679 is k_stiff.

---

## 4. Data & split

- **Manifest.** {ΔW_i} for the 24 FTs (content-hashed, banked S3); base PG1 Q eigenvectors and SPECTER spike banks (content-hashed, banked S3); banked per-FT forgetting scores from the HANDLE/CARRY behavioural battery. No new data is generated.
- **Discovery/confirmation split (Principle #5).** U_sus is measured on the **base model** — it does not depend on the fine-tune set, so it is fixed and blind-safe. Only U_bb depends on the FTs. Split the 24 FTs **12 discovery / 12 confirmation** (the HANDLE partition, reused for comparability). Estimate U_bb on the **discovery** half, run the full ladder scan, and promote the primary rank r* by the frozen rule (§6). Then **re-estimate U_bb on the sealed confirmation half** and test the headline `o(U_bb^conf, U_sus)` **once** under BH-FDR. The confirmation estimate is the headline; discovery values are upward-biased generators (winner's curse).
- **Forward parity.** U_sus and every Q-derived object use the identical eager base-PG1 forward and item set as SPECTER — no forward-condition drift.

---

## 5. Controls (the trinity — each gates a specific claim)

- **Positive controls (the instrument detects a known-present alignment).**
  - `o(U_sus, U_stiff)` where `U_stiff = carry_core.stiff_split(Q, 0.5)` — the stiff subspace is the top-trace slice of Q, so it must overlap U_sus strongly by construction. If it does not, the overlap wiring is broken → halt.
  - `o(U_bb^disc, U_bb^conf)` — the backbone must be stable across FT halves (HANDLE's `cross_overlap_med` ≈ 0.83 is the expected scale). Confirms U_bb is a real shared object before we ask what it coincides with.
- **Null controls (beat the best achievable null, never zero — Principle #3).**
  - **Haar floor:** `gauge_rmt.haar_overlap_floor(r, d)` — the matched-rank random-subspace floor r/d. Gates H_independent.
  - **Energy-matched null (the decisive one):** random rank-r subspaces drawn with the **matched per-coordinate energy / spectral profile** of U_sus (the residual-stream activation covariance), via the ATLAS matched-energy machinery (`atlas_core.make_hook_tangential(orthogonalize=False)` convention + `gauge_rmt` MP bulk fit `analyze_matrix`). Gates H_energy. **Two-sided:** it must be *beaten* (floor) and must not *saturate* (ceiling, §6).
- **Shuffle control.** Coordinate-permute U_bb's basis → `o` collapses to the Haar floor. Confirms the overlap is carried by the aligned *directions*, not by a coordinate artifact.
- **Gauge/sink quotient control (threat-specific).** Re-run the primary overlap after projecting out the massive-activation/attention-sink direction (the ~gauge dominant residual direction; ATLAS gauge quotient, `gemma4_attention_no_scaling`/sink literature). If the coincidence survives the quotient, it is not an artifact of the one dominant direction inflating every overlap.

---

## 6. Metrics & frozen decision rules

All thresholds are calibrated on **control data only** (Haar draws, energy-matched draws, the discovery half) before the confirmation overlap is computed.

**Primary rank r\*.** The smallest ladder rung on the **discovery** half at which `o(U_bb,U_sus)` exceeds the energy-matched null with excess CI-lo > 0 **and** the null has not saturated; if none qualifies, r* := 20 (HANDLE's core rank) as the pre-declared default so the confirmation test is always defined.

**Excess statistics** (per rung, FT-level pair bootstrap, `handle_core.median_ci`):
- `excess_energy(r) = o(U_bb,U_sus) − o(U_bb, energy-null)`
- `excess_haar(r)   = o(U_bb,U_sus) − r/d`
- `excess_partner(r)= o(U_bb,U_sus) − max(o(U_bb,U_wr), o(U_bb,U_unt))`

**Saturation ceiling (every null gets a ceiling — `feedback_one_sided_thresholds`).** `c_sat := ` the overlap at which the energy-matched null is itself indistinguishable from identity, calibrated as the 95th percentile of `o(energy-null, U_sus)` across draws at that rung. If `o(energy-null, U_sus) ≥ c_sat` — i.e. a matched-energy random subspace *already* looks like U_sus — the rung is **VOID** (uninformative), reported as VOID, not as evidence for any hypothesis.

**Verdict rule (frozen branch order; applied once, on confirmation, at r\*):**

1. **VOID-range** — if r* is VOID by the saturation ceiling, report VOID and fall back to the next non-VOID rung's reading as descriptive-only.
2. **H_independent** — if `excess_haar(r*)` CI-lo ≤ 0: the backbone does not reach even the random floor with U_sus → *the backbone is a distinct third structure; it is not curvature.*
3. **H_energy** — if `excess_haar` CI-lo > 0 but `excess_energy(r*)` CI-lo ≤ 0: real overlap, fully explained by shared energy → *backbone and sensitive subspace coincide only as much as any two energy-concentrated objects; the boundary is drawn.*
4. **H_identity** — if `excess_energy(r*)` CI-lo > 0 **and** `excess_partner(r*)` CI-lo > 0: the backbone aligns with the sensitive subspace beyond energy and better than the known shared structures → *the backbone is the base model's sensitive subspace* (report as the unification, having survived the null designed to kill it).

No rule is reinterpreted after unblinding (`feedback_no_post_unblind_rule_swap`).

---

## 7. Statistical analysis plan

- **CIs.** FT-level pair bootstrap (resample the 12 confirmation FTs), 95%, `handle_core.median_ci` (n_boot per house default, seed 1337).
- **Multiplicity.** BH-FDR (q=0.10) across the 7 ladder rungs for the discovery scan; the confirmation headline is a **single** pre-registered test at r*.
- **Effect vs null, never vs zero.** Every reported effect is an *excess over a null with its own CI* (§6), and every null carries a ceiling + VOID branch.
- **Stability.** Report the overlap ladder for two core-extraction seeds and two operator-probe batches; the verdict must be seed-stable.
- **Degenerate inputs.** All-tied/rank-deficient bases → overlap := Haar floor (the blind-safe completion, SPECTER's E16 successor rule; `feedback_one_sided_thresholds`).

---

## 8. Threats-to-validity budget

| # | Threat | Effect on result | Mitigation |
|---|---|---|---|
| T1 | **Energy-matched null saturates** at low rank / high energy (REGRAIN lesson) | overlap test cannot discriminate; false H_identity | `c_sat` ceiling + VOID branch (§6); report the null's own overlap at every rung |
| T2 | Rank confound (floor grows as r/d) | cross-rung comparison spurious | within-rung comparison only; full ladder; per-rung nulls |
| T3 | Operator-object ambiguity (measured Q vs raw-ΔW cotangent) | wrong U_sus; conflation | pinned to the SPECTER measured operator, eager forward (`reference_fperp_two_objects`, `reference_specter_instrument`) |
| T4 | Gauge/massive-activation inflation | one dominant direction inflates every overlap | sink-quotient control (§5); verdict must survive the quotient |
| T5 | Core-extraction rank sensitivity | U_bb depends on r | ladder sweep; two seeds; stability report |
| T6 | Winner's curse on r* | discovery overlap upward-biased | discovery/confirmation split; headline is the sealed-half single test |
| T7 | Cross-lineage leakage | importing a PG2 number | firewall — PG1 only, no PG2 leg exists here |

Report `value ± stat ± syst`. Any mitigation that cannot be run is disclosed as a limitation, not hidden.

---

## 9. Blind protocol & runbook (autonomous, strict order)

1. **Preflight (Principle #12).** Reproduce one banked HANDLE census number bit-exact — recompute `o(core, U_wr)` and match `handle_t.json:core_uwr_overlap_med` to ≤1e-6. Proves the overlap wiring on a known number before any new contrast. Gate the run behind it.
2. **Dry-run logic gate (Principle #13, weight-free).** On tiny synthetic bases: overlap = 1 for identical spans, = Haar floor for orthogonal random spans, saturation ceiling fires on a deliberately-saturated null, shuffle collapses to floor, degenerate-input → floor. Seconds on CPU, no model.
3. **Controls before contrast.** Positive controls (§5) green; Haar + energy-matched nulls calibrated; `c_sat` frozen; r* rule frozen — all on discovery/control data.
4. **Discovery scan.** Full ladder on the discovery half; log predictions in the journal **before** unblinding (§11); pick r*.
5. **Unblind once.** Re-estimate U_bb on the sealed confirmation half; compute the headline at r*; fill the prediction grid 1:1 whatever it says.
6. **Arms D/C/N/B** as corroboration, each with its own null.

**Autonomy.** Every fork is pre-resolved: a VOID rung → fall to the next non-VOID rung (rule §6.1); a saturated null → VOID + report; a blocked bank reload → recompute the operator from banked spikes (no new training path exists to block on). The executor never pauses for a decision. Compute: banked-tensor re-analysis (CPU `pg run --type r7i --no-weights` suffices for the overlap arithmetic; a single GPU only if Q must be re-materialised from banked spikes). **No expensive path is in this spec by construction.**

Critic-before-belief (Principle #9): an adversarial reviewer audits the headline and the saturation call before either is believed. Fail-loud; no try/except swallowing; no null spun as signal.

---

## 10. Artifacts & figure suite

- **Artifacts.** `conflux_o.json` (ladder overlaps + all nulls + excesses + CIs), `conflux_e.json` (energy adjudication + `c_sat` + VOID flags), `conflux_d.json` (per-layer), `conflux_c.json` (three-way), `conflux_n.json` (residual characterisation), `conflux_b.json` (predictive), `controls.json`, `run.log`, `events.jsonl`, an artifact registry mapping every figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures (every panel: CI band, null overlaid, plain-language title, provenance footer; colourblind-safe; PNG+PDF; `bbox_inches="tight"`):**
  1. **Headline — the overlap ladder.** `o(U_bb,U_sus)` across the 7 rungs, with the Haar floor, the energy-matched null band, and the two reference partners `U_wr`/`U_unt` all overlaid; r* marked; VOID rungs greyed. (The complete-sweep figure — all rungs, all component curves, per `feedback_complete_sweep_visualization`.)
  2. **Energy adjudication.** `excess_energy(r)` with CI and the `c_sat` ceiling line — the panel that adjudicates H_identity vs H_energy.
  3. **Per-layer heatmap** (Arm D): overlap × 18 layers × rungs.
  4. **Three-way Venn/overlap** (Arm C): backbone ∩ sensitive ∩ carrier.
  5. **Residual characterisation** (Arm N): energy / sink-alignment / RoPE-frequency of `U_bb ⊖ U_sus`.
  6. **Predictive scatter** (Arm B): off-U_bb vs off-U_sus energy fraction against banked forgetting.

---

## 11. Pre-registered prediction grid (filled once, at unblinding)

| Readout | Prediction (log before unblind) | Landed |
|---|---|---|
| `excess_haar(r*)` CI-lo > 0? | _____ | _____ |
| `excess_energy(r*)` CI-lo > 0? | _____ | _____ |
| `excess_partner(r*)` CI-lo > 0? | _____ | _____ |
| r* (primary rank) | _____ | _____ |
| Any rung VOID by saturation? which? | _____ | _____ |
| Verdict (H_identity / H_energy / H_independent / VOID) | _____ | _____ |
| Arm C: is U_bb the carrier too? | _____ | _____ |
| Arm B: does backbone-membership predict forgetting ≥ susceptibility? | _____ | _____ |

The author records a contemporaneous prediction in `2026-07-14_conflux_journal.md` before step 5. **H_identity is registered as a hypothesis-to-kill:** the elegant unification is exactly the shape that has misled this program before (the storage constant, the point of no return), so the energy-matched null and the reference-partner comparison exist to break it. Whatever lands is reported in the same plain register — a coincidence, a boundary, or a new object are all wins of the measurement.

---

## 12. Reuse ledger (verified against the tree at authoring — NEW vs REUSED)

| Symbol / file | Status | Verified surface |
|---|---|---|
| `gauge_rmt.subspace_overlap` | REUSED | `handle/infra/pg/gauge_rmt.py:231` — ‖U₁ᵀU₂‖²_F/r, floor r/d |
| `gauge_rmt.outlier_subspaces` | REUSED | `:221` — top-k outlier subspace of a ΔW |
| `gauge_rmt.mean_pairwise_overlap`, `haar_overlap_floor`, `analyze_matrix` | REUSED | `:242,:258,:157` — shared-span, Haar floor, MP energy fit |
| `handle_core.core_basis`, `band_basis`, `ladder_ks`, `median_ci`, `assert_nesting` | REUSED | `handle_core.py:87,95,78,166,113` |
| `carry_core.materialize_q`, `stiff_split`, `random_eigsplit` | REUSED | `carry_core.py:56,77,92` |
| `specter_core.stable_spikes`, `participation_ratio` | REUSED | `specter_core.py:393,417` |
| `atlas_core.make_hook_tangential(orthogonalize=False)` | REUSED | `atlas_core.py:90` — matched-energy null convention |
| `comwrite_core.subspace_overlap` | REUSED | `comwrite_core.py:200` — /r-normalised wrapper |
| HANDLE census `core_uwr_overlap`/`core_uunt_overlap`/`haar_p95` | REUSED | `handle_core.py:321` (`adjudicate_rt` census) |
| `conflux_core.py` — U_bb mean-projector estimator, energy-matched **subspace** null draw, `c_sat` saturation guard, verdict `adjudicate_conflux`, Arms D/C/N/B | **NEW** | to be written; each is a thin composition of the REUSED surfaces above + the §6 rules |

The single genuinely new piece is the energy-matched *subspace* null draw + its saturation ceiling; everything else composes verified surfaces. Every REUSED line was grepped against the science/handle tree at authoring, not transcribed (Principle #13).

---

## 13. Compute budget & references

- **Budget.** Eval-only, cached weights. Overlap arithmetic on banked tensors → CPU (`pg run --type r7i.*xlarge --no-weights`, Standard quota, `no_modal_credits`/`aws_pg_infra`). One GPU pass only if Q must be re-materialised from banked SPECTER spikes; no training, no forward sweeps beyond the banked operator. **No expensive path exists in this spec.**
- **Infra.** `.pgvenv` symlink into the CONFLUX worktree before any `pg run` (`reference_pgvenv_per_worktree`); `HF_HUB_DISABLE_XET=1` if any download occurs (`reference_hf_xet_wedge`); artifacts to S3 `pg-lineage-769063704696`, fetched with `--profile fuelos`.
- **Parent docs.** HANDLE `2026-07-13_handle_spec.md` / `2026-07-14_handle_result.md`; SPECTER `2026-07-11_specter_spec.md` / `2026-07-12_specter_result.md`; CARRY `2026-07-12_carry_spec.md`; literature registry `2026-07-12_lit_registry.md` (the only permitted citation source; cite-verify gate `feedback_cite_verify_gate`).
- **Index.** On landing, update **both** `studies/lineage/RESEARCH_INDEX.md` and `studies/lineage/README.md` (they drift — `reference_research_index`).

---

*One sentence.* CONFLUX asks whether the subspace every fine-tune routes its skill through is the same subspace the frozen model is most sensitive in — a single cached-weights overlap, held against an energy-matched null built to break the elegant answer, that either snaps five programs into one object or names a genuinely new third structure.
