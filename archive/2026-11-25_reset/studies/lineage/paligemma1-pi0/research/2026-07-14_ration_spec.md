# RATION — does the susceptibility map allocate a compression budget better than energy?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**A pre-registration.** The first *causal* test of the two-regime law: an intervention that either
earns the practical gate or draws its boundary. Forward-eval only. No training.

---

## 0. Status & provenance

- **Type:** pre-registration (confirmatory primary + labelled discovery calibration + corroboration arms).
- **Freeze:** tag `ration-v1` @ `<SHA-at-freeze>` · `<UTC-at-freeze>` (stamped at the freeze commit).
- **Program:** PaliGemma-1 lineage. Successor to SPECTER (`2026-07-11_specter_spec.md` / `2026-07-12_specter_result.md`), CARRY (`2026-07-12_carry_result.md`), CONFLUX (`2026-07-14_conflux_result.md`). Cashes the two-regime law and the reconstruction≠damage result into one intervention.
- **Model (single, frozen):** `google/paligemma-3b-pt-224` (Gemma-1, 18 decoder layers, d=2048). **Eager attention only** (the SDPA prefix-LM mask gives wrong ppl — `reference_paligemma_sdpa_wrong_forward`). Weights stay full precision throughout — the intervention is on **activations**, so the claim is isolated to the activation-space map. **Cross-lineage firewall:** PG1 only; no PG2 leg.
- **Provenance rule (Principle #6).** Every baseline behavior number (clean AI2D accuracy, clean wikitext ppl) is **recomputed in-run** from the canonical harness at the freeze SHA and cited by artifact — never transcribed from a report (`docs/BASELINES.md` discipline; the pre-PR#20 vs best-ckpt trap). Motivating priors are pointers, not thresholds:
  - Two-regime law: SPECTER `2026-07-12_specter_result.md` (ρ_M4=0.649 vs ρ_M0=0.000, measured operator predicts within a level set where energy is flat).
  - Reconstruction ≠ damage: `reference_latablate_ablation_instrument`, `reference_regrain_instrument` (R² cannot rank behavioral damage; quantization error benign vs matched-shuffled error).
  - Banked susceptibility operator Q: `carry_scope/carry_q_bank.pt` (PG1, L0, ppl-mode, k_stiff=679), loaded exactly as CONFLUX loaded it.

---

## 1. Question, hypotheses, falsification table

### 1.1 The decision

Compression allocates a scarce budget — bits, or retained rank — across the model. Standard practice allocates by **energy**: keep the high-variance / high-magnitude directions, discard the rest (PCA/Eckart-Young, magnitude pruning, variance-aware quantization). The two-regime law says energy is the *wrong* axis *within a level set*: at matched perturbation size, the **susceptibility** operator Q predicts behavioral damage where energy is flat. If that law is prescriptive and not merely diagnostic, then **allocating a compression budget by susceptibility should preserve behavior better than allocating it by energy, at matched budget** — and it should do so *even though energy allocation is provably better on reconstruction error* (our reconstruction≠damage result, now as a lever).

**The decision this settles:** is our map a *prescription* (it tells you where to spend a real resource, beating the standard axis) or a *diagnostic* (it predicts damage but does not transfer to an intervention)? A positive and a null lead to different next programs, so this is a real experiment.

### 1.2 The intervention (one knob varies, everything else fixed)

At a decoder layer L, replace the residual activation `x` (d=2048) with a quantized reconstruction
`x̂ = R · Q_b(Rᵀx)`, where `R` is a fixed orthonormal basis and `Q_b` is a per-coordinate uniform
quantizer whose bit budget `b_i` is water-filled from a per-coordinate **importance** `w_i` at a fixed
average `b̄`:  `b_i = clip(round(b̄ + ½·log₂(w_i / geomean(w))), 0, b_max)`, renormalised to hold `b̄`.
**The only thing that differs between policies is the pair `(R, w)`** — same quantizer, same budget,
same eval. That isolates the map's contribution exactly.

| Policy | Basis `R` | Importance `w_i` |
|---|---|---|
| **susceptibility** (the claim) | eigvecs of Q | Q eigenvalues `λ_i` |
| **variance** (the standard rival) | eigvecs of activation covariance `Σ_x` | activation variance `σ_i²` |
| **sink-aware variance** (the *strong* rival) | eigvecs of `Σ_x` with the massive-activation/sink coords pinned to `b_max` | `σ_i²`, sink pinned |
| magnitude (crude standard) | coordinate axes | mean\|x_i\| |
| uniform (floor) | coordinate axes | constant |
| random (null) | eigvecs of Q, **shuffled** `w` | permuted `λ_i` |
| oracle (ceiling) | eigvecs of Q | measured per-coordinate Δbehavior |

### 1.3 Competing hypotheses (the middle two are the boring ones)

| # | Hypothesis | Signature on the primary readout (behavior at matched `b̄`) |
|---|---|---|
| **H_prescriptive** | the map earns the gate | susceptibility beats **sink-aware variance** on behavior (excess CI-lo > 0), and approaches the oracle |
| **H_energy-suffices** | the map is diagnostic-only | susceptibility ties/loses to variance on behavior — energy is enough |
| **H_sink-only** | the only practical content is known | susceptibility beats *naive* variance but **not** sink-aware variance — "don't waste bits on the sink," already known |
| **H_no-range** (→ VOID) | no dynamic range at this budget | uniform allocation shows no measurable behavioral loss — the benign-error regime; re-pick the budget lower on discovery |

### 1.4 Falsification table (Principle #1)

| Hypothesis | Killed by |
|---|---|
| **H_prescriptive** | susceptibility fails to beat sink-aware variance on sealed behavior (excess CI-lo ≤ 0), **or** the win vanishes once the sink is handled (→ H_sink-only). |
| **H_energy-suffices** | susceptibility beats sink-aware variance on sealed behavior (excess CI-lo > 0) while variance beats susceptibility on reconstruction MSE (the mirror holds). |
| **H_sink-only** | susceptibility beats **sink-aware** variance, not merely naive variance. |
| **the whole instrument** (halt) | variance does **not** beat susceptibility on reconstruction MSE — variance allocation is MSE-optimal by construction; if it loses on MSE the quantiser wiring is broken. |
| **any** (→ VOID) | uniform allocation at the tested budget loses no measurable behavior (range guard) — no headroom, re-pick budget. |

H_prescriptive is falsifiable at its named killer (sink-aware variance) and cannot be rescued by the sink trick — that is the point of the strong rival.

---

## 2. Estimand (ICH E9 + exact instrument)

- **Population.** Frozen base PG1; AI2D test items (multimodal VQA) and wikitext-2-raw chunks.
- **Contrast.** `Δbehavior(policy) = behavior(full-precision) − behavior(policy @ b̄)`, and the **primary excess** `E = Δbehavior(sink-aware-variance) − Δbehavior(susceptibility)` at the frozen `(L*, b̄*)` — i.e. how much *less* behavior the map's allocation costs, paired by item. (Positive `E` ⇒ susceptibility preserves more behavior.)
- **Variable (per unit).** Per-item correctness (AI2D, 0/1) and per-chunk cross-entropy (wikitext); reconstruction MSE per item for the mirror.
- **Intercurrent events.** No dynamic range → range guard + VOID (§6). Sink domination of variance → sink-aware rival is primary. Benign-error saturation → budget chosen on discovery to sit in the sensitive regime.
- **Summary measure.** Item-paired bootstrap median of `E` with 95% CI; the rate-distortion curve (behavior vs `b̄`) per policy; bit-savings at matched behavior as the headline scalar.

**Exact instrument (Principle #13).**
- **Behavior:** `eval_p1.run_ai2d_eval` (AI2D test, big_vision exact-match scorer, `to_lower=False`; base ≈ 74.7) — **primary**, real image forward. `text_eval.clean_text_perplexity` (wikitext-2-raw) — secondary. Both eager.
- **Q (susceptibility):** top eigvecs + eigenvalues of the banked operator `carry_scope/carry_q_bank.pt` (PG1, layer L, ppl-mode), the SPECTER measured-operator object (M4) — *not* the raw-ΔW cotangent (`reference_fperp_two_objects`).
- **Σ_x (energy):** residual-stream activation covariance at layer L, accumulated over the discovery eval split (a cheap forward; banked).
- **Injection:** `specter_core.make_residual_injector(layers, L)` extended to substitute `x̂` for `x` (the quantised reconstruction), not add a delta.
- **Alignment key.** Every behavioral comparison is paired by AI2D `item_id` / wikitext chunk index; every policy sees the identical items at the identical `b̄`.

---

## 3. Design — the MDE and what each arm adds

**Minimum Decisive Experiment.** At the frozen layer L\* and budget b̄\* (picked on discovery where uniform allocation shows measurable AI2D loss), compute the two policies **susceptibility** and **sink-aware variance**, and test the sealed paired excess `E` on AI2D. One layer, one budget, two policies, one decisive contrast. Everything else corroborates.

| Arm | Adds | Readout |
|---|---|---|
| **P — primary (MDE)** | susceptibility vs sink-aware variance at `(L*, b̄*)`, sealed, paired | AI2D excess `E` + CI; the verdict |
| **R — rate–distortion sweep** | behavior vs `b̄` for **all** policies at L\* (full-sweep figure, `feedback_complete_sweep_visualization`) | bit-savings at matched behavior (headline scalar) |
| **M — reconstruction mirror** | the same policies scored on residual **MSE** | variance wins on MSE (self-validation + reconstruction≠damage lever) |
| **S — sink adjudication** | naive-variance vs sink-aware-variance vs susceptibility | is the win more than "don't quantise the sink"? |
| **L — layer sweep** | the intervention at each of the 18 layers | where the map's leverage lives (ends vs mid-stack, per SPECTER outlier structure) |
| **O — oracle range guard** | leave-one-eigendirection-out Δbehavior on a coarse grouping | headroom exists (oracle ≫ uniform); else VOID |
| **K — KV-cache extension** (labelled corroboration, *not* in the MDE) | apply the allocation to K/V activations; RoPE-aware on K (`reference` RoPE frequency-coherence) | the high-practical-value special case (long-context memory) |

**Budget grid** `b̄ ∈ {2, 3, 4, 6, 8}` bits average; `b_max = 16`. **Rank variant** (optional, same machinery): retain top-r of the basis at matched retained-energy vs matched-retained-susceptibility — a pruning analog of the same claim.

---

## 4. Data & split

- **Manifest.** AI2D test (content-hashed; the `run_ai2d_eval` split, base ≈ 74.7). wikitext-2-raw. Banked `carry_q_bank.pt` (hashed). No training data; nothing is trained.
- **Discovery/confirmation split (Principle #5).** Split AI2D test **50/50 by item-id hash** into discovery and confirmation. On **discovery**: accumulate Σ_x, run the oracle range guard, pick L\* and b̄\* by the frozen rule (§6), calibrate the sink set, calibrate the water-filling clip. On **confirmation**: compute the single primary excess `E` at `(L*, b̄*)` **once**. The analyst never sees confirmation items while choosing L\*, b̄\*, or the sink set.
- **Forward parity.** Every policy and the full-precision reference use the identical eager PG1 forward, identical items, identical batch order.

---

## 5. Controls (the trinity — each gates a specific claim)

- **Positive controls (instrument detects a known-present effect).**
  - **The mirror (M):** variance allocation **must** beat susceptibility on reconstruction MSE at every budget (variance water-filling is MSE-optimal by Eckart-Young). If it does not, the quantiser is mis-wired → **halt** (Principle #9, fail-loud).
  - **Oracle headroom (O):** oracle allocation must beat uniform on behavior at b̄\* — proves there is something to allocate. If oracle ≈ uniform, there is no dynamic range → VOID the budget, re-pick lower.
- **Null controls (beat the best achievable null, not zero — Principle #3).**
  - **Random allocation:** susceptibility must beat the shuffled-importance null (same basis, permuted `w`). Isolates *ranking* from *rotation*.
  - **Sink-aware variance:** the **decisive** rival — the strongest energy baseline, already crediting the known sink. H_prescriptive lives or dies here.
- **Shuffle/rotation control.** Susceptibility basis with permuted eigenvalues (random) vs coordinate-axis magnitude — separates "the Q *rotation* helps" from "the Q *ordering* helps."
- **Gauge/sink control (built into S).** The massive-activation coords (CONFLUX `MASSIVE_COORDS` 738/674/604/2015; re-detected on discovery) are the ~gauge direction; the sink-aware rival neutralises the cheap win so the map must earn the rest.

---

## 6. Metrics & frozen decision rules

Thresholds calibrated on **discovery only**, before any confirmation item is scored.

**Layer & budget selection (discovery).** L\* := the layer with the largest oracle-over-uniform AI2D headroom. b̄\* := the smallest budget in the grid at which **uniform** allocation loses ≥ `δ_range` AI2D accuracy (measurable range) **and** full-precision behavior is intact — i.e. the sensitive regime, not the benign-error plateau. `δ_range` frozen from the discovery uniform-degradation curve (the noise floor of AI2D at the eval n). If no budget satisfies this, the study is VOID-no-range and reports the benign-error boundary as the finding.

**Primary excess** (confirmation, paired item bootstrap, `battery_tasks.bootstrap_S_ci` estimator):
`E = Δbehavior(sink-aware-variance) − Δbehavior(susceptibility)` at `(L*, b̄*)`.

**Ceilings & VOID (every null two-sided — `feedback_one_sided_thresholds`).**
- Floor: `E` CI-lo > 0 to claim H_prescriptive.
- Ceiling (headroom): oracle−uniform > `δ_range` (else VOID-no-range).
- Saturation guard: if random-allocation Δbehavior ≈ uniform ≈ 0 at b̄\* (all policies lossless), VOID.
- Mirror guard: variance−susceptibility MSE excess > 0 (else halt-miswired).

**Verdict rule (frozen branch order; applied once on confirmation):**
1. **VOID-no-range** — range/saturation guard fires → report the benign-error boundary (a bounded truth: at deployable budgets on PG1 activations, allocation axis does not matter because error is benign).
2. **halt-miswired** — mirror guard fails → fix wiring, do not interpret.
3. **H_sink-only** — susceptibility beats naive variance but `E` (vs **sink-aware** variance) CI-lo ≤ 0 → the practical content is the known sink.
4. **H_energy-suffices** — susceptibility ties/loses to sink-aware variance and to naive variance (`E` CI-lo ≤ 0, no naive-variance win) → the map is diagnostic-only; **the boundary of the two-regime law's reach is drawn** (a complete, publishable truth).
5. **H_prescriptive** — `E` CI-lo > 0 **and** the mirror holds (variance wins MSE) → the map allocates behavior better than energy at matched bits, and it is not the sink → **the two-regime law is prescriptive.**

No rule is reinterpreted post-unblind (`feedback_no_post_unblind_rule_swap`). The independence firewall holds: no SOTA-quantiser number is imported as a threshold.

---

## 7. Statistical analysis plan

- **CIs.** Item-paired bootstrap (resample AI2D items), 95%, seed 1337; the same estimator for the full-precision reference and each policy so `E` is a paired difference.
- **Multiplicity.** BH-FDR (q=0.10) across the budget grid for the discovery R-sweep; the confirmation headline is a **single** pre-registered test at `(L*, b̄*)`.
- **Effect vs null.** `E` is reported against the sink-aware rival (best achievable energy baseline), never against zero; the rate curve is reported with the random-allocation and oracle envelopes overlaid.
- **Stability.** Two quantiser seeds (stochastic rounding off/on) and two eval subsamples; the verdict must be seed-stable. Report `value ± stat ± syst`.
- **Degenerate inputs.** Tied importances → uniform bits (blind-safe completion, the SPECTER E16 successor rule).

---

## 8. Threats-to-validity budget

| # | Threat | Effect | Mitigation |
|---|---|---|---|
| T1 | **Benign-error regime** — no dynamic range at deployable bits | false VOID / no signal | range guard picks b̄\* in the sensitive regime on discovery; VOID-no-range reported as a real boundary, not hidden |
| T2 | **Sink dominates variance** — susceptibility wins only by avoiding the sink | inflated H_prescriptive | sink-aware variance is the **primary** rival; Arm S adjudicates |
| T3 | Reconstruction-optimality confound | variance looks bad for the wrong reason | the mirror (M) *requires* variance to win MSE — self-validation |
| T4 | Q-object identity (ppl-mode vs vqa-mode, `H_field`) | wrong map | ppl-mode Q for ppl readout; report vqa-mode Q on AI2D as a labelled robustness leg (SPECTER item-conditionality disclosed) |
| T5 | Single layer / single site | anecdote | Arm L sweeps all 18 layers; L\* justified on discovery |
| T6 | Scope over-claim (beating SOTA quantisers) | inflated practical claim | claim is the **allocation axis** (susceptibility vs energy) in a controlled static-quantiser setting, **not** beating GPTQ/QuaRot — stated as honest scope (Principle #10) |
| T7 | Activation-only ⇒ limited deployment reach | external validity | disclosed; the weight-space pullback is named as the follow-up, not claimed here |
| T8 | Cross-lineage leakage | firewall breach | PG1 only; no PG2 number enters |

---

## 9. Blind protocol & runbook (autonomous, strict order)

1. **Preflight (Principle #12).** Reproduce the clean base AI2D accuracy with the full-precision forward through the injection hook (identity quantiser, b_max) to the canonical `run_ai2d_eval` number (≤ 0.3 pt); reproduce clean wikitext ppl to the SPECTER-gate value (`base_ppl ≈ 22.43`, eager — `reference_paligemma_sdpa_wrong_forward`). Proves the hooked forward is the true forward before any quantisation.
2. **Dry-run logic gate (Principle #13, weight-free).** On tiny tensors: water-filling hits `b̄` exactly; identity quantiser (b_max) is lossless; variance water-filling minimises MSE vs a random basis; tied importances → uniform bits; the injection substitutes (not adds). Seconds, no model.
3. **Discovery.** Accumulate Σ_x; oracle range guard → headroom; pick L\*, b̄\*, sink set; freeze `δ_range`, the water-filling clip, all policy definitions. Log predictions in the journal **before** unblinding (§11).
4. **Unblind once.** Confirmation half: single paired `E` at `(L*, b̄*)`; fill the grid 1:1 whatever it says.
5. **Arms R/M/S/L/O**, then **K** (KV extension), each with its own null/guard.

**Autonomy.** Every fork pre-resolved: no-range → VOID-no-range branch (a reported boundary, not a halt); mirror fails → halt-miswired (a wiring bug, documented, fixed, re-run — the only legitimate halt); a dry GPU pool → fall to the next accelerator (`feedback_aws_gpu_preference`), never idle-wait. Critic-before-belief (Principle #9): an adversary audits the headline `E`, the range-guard call, and the mirror before any is believed. Fail-loud; no try/except swallowing; no null spun as signal — a VOID-no-range or an H_energy-suffices is reported in the same plain register as a win (`feedback_truth_is_the_win`).

**Compute.** Forward-eval only, one GPU (p5.4xlarge H100 first, g6e L40S fallback; `feedback_aws_gpu_preference`, `aws_pg_infra`). ≈ 7 policies × 5 budgets × (AI2D discovery+conf + wikitext) forward passes + the L-sweep; a few GPU-h. Q banked (no operator re-measurement). This is the intervention spend the mission requires — bounded, forward-only, no training.

---

## 10. Artifacts & figure suite

- **Artifacts.** `ration_disc.json` (Σ_x, oracle headroom, L\*/b̄\*/sink selection, δ_range), `ration_conf.json` (the sealed `E` + CI + verdict + seed2), `ration_rate.json` (all policies × budgets behavior + MSE), `ration_layer.json`, `ration_kv.json`, `controls.json`, `run.log`, `events.jsonl`, an artifact registry mapping every figure/number → script + input hash + DISCOVERY/CONFIRMATORY tag.
- **Figures** (each: CI band, null/baseline overlaid, plain-language title, provenance footer; colourblind-safe; PNG+PDF; `bbox_inches="tight"`):
  1. **Headline — the two rate–distortion curves.** AI2D accuracy vs `b̄` for susceptibility vs sink-aware variance, with random (null) and oracle (ceiling) envelopes; b̄\* marked; the bit-savings-at-matched-behavior annotated. (The complete-sweep figure — all policies, all budgets.)
  2. **The mirror — the two axes disagree.** Same policies: behavior-loss (susceptibility wins) beside reconstruction-MSE (variance wins), side by side — the reconstruction≠damage lever made visual.
  3. **Sink adjudication** (S): naive vs sink-aware variance vs susceptibility at b̄\*.
  4. **Layer leverage** (L): the AI2D excess `E` across all 18 layers.
  5. **Oracle headroom** (O): oracle vs uniform vs the policies at b̄\* — how much of the available headroom the map captures.
  6. **KV extension** (K): the practical memory–behavior curve.

---

## 11. Pre-registered prediction grid (filled once, at unblinding)

| Readout | Prediction (log before unblind) | Landed |
|---|---|---|
| Range guard: does a sensitive budget b̄\* exist? | _____ | _____ |
| L\* (most-leveraged layer) | _____ | _____ |
| Mirror: variance beats susceptibility on MSE? | _____ | _____ |
| Primary `E` (susceptibility vs sink-aware variance) CI-lo > 0? | _____ | _____ |
| Does susceptibility beat *naive* variance? | _____ | _____ |
| Susceptibility vs oracle (fraction of headroom captured) | _____ | _____ |
| Verdict (H_prescriptive / H_energy-suffices / H_sink-only / VOID-no-range) | _____ | _____ |
| Arm K: does the map help KV-cache too? | _____ | _____ |

The author records a contemporaneous prediction in `2026-07-14_ration_journal.md` before step 4. **All four landings are wins of the measurement:** H_prescriptive earns the practical gate; H_energy-suffices and H_sink-only draw the exact boundary of the map's reach (a complete truth we have never had); VOID-no-range establishes that PG1 activations are benign at deployable budgets — itself a bounded, reportable fact. No landing is spun; each is reported in the same plain register (`feedback_truth_is_the_win`).

---

## 12. Reuse ledger (verified against the tree at authoring — NEW vs REUSED)

| Symbol / file | Status | Verified surface |
|---|---|---|
| `specter_core.make_residual_injector` / `make_proj_injector` | REUSED | `handle/infra/pg/specter_core.py:109,128` — residual/proj hook (extended: substitute x̂, not add δ) |
| `eval_p1.run_ai2d_eval` | REUSED | `eval_p1.py:79` — AI2D test, big_vision exact-match scorer, base ≈ 74.7 |
| `text_eval.clean_text_perplexity`, `mmlu_blankimg` | REUSED | `text_eval.py:12,156` — wikitext ppl (eager gate 22.43), in-dist MMLU |
| `battery_tasks.bootstrap_S_ci` | REUSED | `battery_tasks.py:61` — paired bootstrap estimator |
| banked Q operator `carry_q_bank.pt` + loader | REUSED | `carry_scope/` (loaded as in CONFLUX; PG1 L, ppl-mode, k_stiff=679) |
| `carry_core.materialize_q`, `stiff_split`; `gauge_rmt` eig/overlap | REUSED | `carry_core.py:56,77`; `gauge_rmt.py` |
| massive-activation coord set | REUSED | CONFLUX `MASSIVE_COORDS` (re-detected on discovery) |
| `ration_core.py` — water-filling bit allocation, quantise-in-basis reconstruction (x̂=R·Q_b(Rᵀx)), the 7 policy `(R,w)` builders, Σ_x accumulation, oracle leave-one-out, `adjudicate_ration` | **NEW** | to be written; each is a thin composition of the REUSED surfaces + the §6 rules; the only non-trivial new logic is the water-filling + per-coordinate uniform quantiser |

The single genuinely new component is the rate-distortion bit allocation and the in-basis quantiser; everything measured (Q, Σ_x, behavior, MSE) reuses verified surfaces. Every REUSED line grepped against the science/handle tree at authoring, not transcribed (Principle #13).

---

## 13. Compute budget, scope, references

- **Budget.** Forward-eval only, one GPU, a few GPU-h; Q banked, nothing trained. The justified intervention spend (the mission's practical gate cannot be tested on cached tensors alone).
- **Scope (honest — Principle #10).** The claim is about the **allocation axis** — susceptibility vs energy — under a fixed static quantiser on PG1 activations. It is **not** a claim to beat production quantisers (GPTQ/QuaRot/KIVI), and **not** a weight-compression claim (weights stay full precision). The weight-space pullback and a SOTA-quantiser head-to-head are named follow-ups, gated on this result.
- **Infra.** `.pgvenv` symlink into the RATION worktree before any `pg run` (`reference_pgvenv_per_worktree`); `HF_HUB_DISABLE_XET=1` (`reference_hf_xet_wedge`); `hf_online_setup()` before transformers import (`reference_pg_hf_online_before_transformers`); artifacts to S3 `pg-lineage-769063704696`, fetched `--profile fuelos`.
- **Parent docs.** SPECTER / CARRY / CONFLUX result docs; literature registry `2026-07-12_lit_registry.md` (the only permitted citation source; cite-verify gate `feedback_cite_verify_gate`) — the reconstruction≠damage and bit-allocation anchors cited claim-level.
- **Index.** On landing, update **both** `studies/lineage/RESEARCH_INDEX.md` and `studies/lineage/README.md` (they drift — `reference_research_index`).

---

*One sentence.* RATION takes the one map that survived every blind test and asks it to spend a real resource — compression bits — better than the energy axis everyone uses, on real behavior, forward-eval only: it either earns the practical gate (susceptibility beats energy at matched bits while losing on reconstruction, exactly as the two-regime law predicts) or draws the precise boundary of where our map stops being useful — and both are truths we do not yet have.
