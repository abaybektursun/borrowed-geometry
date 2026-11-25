# RATION — execution journal

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Live lab journal for RATION (`2026-07-14_ration_spec.md`). Append at every milestone
(`feedback_dispositional_journals`). Predictions logged **before** unblinding (§11).

---

## 2026-07-14 · Grounding + pre-freeze amendments (§0.5-style)

Worktree `science/ration` off `science/conflux` (richest `infra/pg/` + parent result docs).
`.pgvenv` symlinked; `pg ps` clean ($0 idle); S3 artifacts confirmed present:
`carry_scope/out/carry_q_bank.pt` (16.8 MB), `specter_o/out/{operator,library}_bank.pt`,
`specter_o_l8l14/out/operator_bank.pt`.

Two grounding sweeps (parent result docs + reuse-surface signatures) surfaced **three real
instrument defects** in the spec's reuse ledger. Each is resolved here as a **pre-freeze
amendment**, decided + documented + executed (`feedback_autonomous_research_specs`); none is a
question for the user. The amendments preserve the estimand exactly — they fix *which verified
surface* realises it.

### A-RATION-1 (intervention layer) — primary = **L0**, layer-sweep = labelled transfer arm
The susceptibility operator Q is banked **only at L0** (`carry_q_bank.pt`, `metric_key="L0/dc/ppl"`;
CONFLUX `conflux_result.md:85,116` — *"only L0 Q is banked", "no cross-layer Q is banked"*). Its
top eigenstructure is **layer-specific** (SPECTER R5: L0 spikes are new structure not recurring at
L8/L14; `specter_result.md:62-68`). The existing loader `load_completion_env` hardwires
`sigma_basis_L0`, so a *matched* Q at L8/L14 is not readily materialisable.
→ **The MDE contrast (susceptibility vs sink-aware variance) runs at L0**, the one layer where Q is
the matched, validated object (also the strongest per-layer write-excess site, CONFLUX R8
`conflux_result.md:81-86`). **Arm L (18-layer sweep)** is re-scoped to a *labelled transfer arm*:
the L0-Q basis is applied at every layer to ask **where the L0 map retains leverage** — reported as
transfer, never as a per-layer matched operator. This removes a basis-mismatch confound from the
headline while keeping the sweep's scientific content.

### A-RATION-2 (behavior instrument) — primary readout = **wired PG1 VQA harness**, not `run_ai2d_eval`
`eval_p1.run_ai2d_eval` is **unusable** for RATION: it self-loads **PaliGemma-2-mix-224 with SDPA**
(`eval_p1.py:98-104`), takes **no hook**, and returns **aggregate only** (no per-item, no item-ids).
That violates the PG1 firewall, uses the wrong-forward SDPA (`reference_paligemma_sdpa_wrong_forward`),
and cannot be injected or paired. The "≈74.7 AI2D" pointer is **absent from every parent doc** (the
only "74.7" in the corpus is an unrelated re-learning figure, `lit_registry.md:248`).
→ The multimodal behavior readout is the **wired PG1 VQA harness** actually used by CARRY —
`inherit_pg1.pg1_tasks()["vqav2"]` + `load_items` + `eval_pg1(..., ctx=install())`, which is
**PG1-eager, hookable, per-item 0/1 exact-match, paired by content hash** (base VQAv2 through this
harness ≈ **0.846**, n=800 — `carry_result.md:45`, ample range). The secondary readout is wikitext
ppl (`safe_ppl_gate`/`clean_text_perplexity`, per-window), which is **modality-matched to the
ppl-mode Q**. Estimand unchanged (a real multimodal VQA accuracy, item-paired, on frozen PG1 through
the injection hook).
**Co-primary framing:** because Q is ppl-mode, the **ppl leg is the modality-matched prescription
test** (guaranteed range, base_ppl 22.42583 eager) and the **VQA leg is the transfer/practical test**.
Both are pre-registered with equal rigor; each gets its own b̄* via its own range guard; VQA VOIDs
gracefully if base pt-224 shows no VQA range. The headline verdict is stated per readout.

### A-RATION-3 (estimator) — item-paired bootstrap, not `bootstrap_S_ci`
`battery_tasks.bootstrap_S_ci` bootstraps an **unpaired 3-arm normalized** `S=(cfg−floor)/(ceil−floor)`
— not the item-paired difference the estimand (§2/§7) specifies. → E is a **paired-item bootstrap**
(resample items once, recompute both policies' per-item damage, difference), seed 1337, two-sided CI
(`carry_core.paired_gain` family — the lineage's paired estimator). Matches §7 verbatim.

### A-RATION-4 (Q object identity + no-circularity note)
Susceptibility `(R,w) = (evecs, evals)` read **directly** from `carry_q_bank.pt` (L0, ppl-mode,
k_stiff=679) — the dense materialised completion operator (ρ=0.927), **not** the K-FAC weight-space
`Q(ΔW)` that failed (ρ=0.103; `specter_result.md:118-121`). The intervention **rotates** activations
into the Q eigenbasis (full-rank orthonormal R) and quantises per-coordinate — it is **not a
projection** (no rank reduction) and the readout is independent behavior, so the CONFLUX R9
Q-projection circularity (`conflux_result.md:88-92`) does **not** apply. `MASSIVE_COORDS =
{738,674,604,2015}` (`carry_result.md:47`; re-detected on discovery).

### Fixed design constants (frozen at freeze, listed for the D-suite)
- Quantiser range per coordinate in basis R: `center ± K_SIGMA·std`, `K_SIGMA=4`, derived from banked
  `(mean_x, C_x)` at L0. Uniform mid-tread, `2^b` levels; `b=0 → 1 level = center`.
- Water-fill: `b_i = clip(round(b̄ + ½·log₂(w_i/geomean(w))), 0, b_max)`, renormalised to hold b̄
  (integer renorm by greedy ±1 on the largest fractional residuals).
- Sink-aware variance: Σ_x eigenbasis; eigendirections carrying the sink (Σ over sink coords of
  u_j[c]² ≥ 0.5) pinned to b_max on discovery; rest water-filled by σ² to hold b̄.
- Budget grid `b̄ ∈ {2,3,4,6,8}`, `b_max=16` (spec §3).
- Discovery/confirmation: 50/50 by content-hash (the `carry_split` salt, re-salted `ration|`).

## 2026-07-14 · Freeze + gates green

- **D-suite** (`ration_dryrun`, r7i CPU): **12/12 green** (26.8 s). Caught two real threshold bugs
  mid-build — the ±K_SIGMA·σ clip makes b_max *near*-lossless (rel≈6e-5), not exact; the EXACT
  identity is the passthrough path (spec=None). Lesson folded: the GPU preflight uses passthrough for
  hook transparency, b_max for a near-lossless check. Every §6 verdict branch + the two designed-to-fail
  guard replays (VOID dominates a positive floor; halt-miswired precedes the hypotheses) constructed.
- **Offline gate** (`ration_offline`, r7i CPU, no forward): **6/6 green** on the REAL banked operator.
  `carry_q_bank.pt` loads d=2048, **k_stiff=679** (matches spec), evals descending in [1.9e-7, 6.2e-5]
  (≈320× dynamic range → ±4 bits of water-fill spread). Sink detection recovers all 4 planted
  directions; all 7 policies × 5 budgets build specs holding b̄; adjudicate integrates; split 0.497.
- **FREEZE `ration-v1` @ `aa2924e`** (2026-07-14 19:39 -0500), branch `science/ration` off
  `science/conflux`. Code + spec + journal committed. No retroactive edits after this SHA.
### A-RATION-5 (b̄* selection + oracle-headroom sign) — caught in the pre-launch re-read
A critical-read of the jobs before spending GPU caught two issues (the "validate/fix confounds" step):
(a) **oracle-headroom sign**: headroom = **uniform_loss − oracle_loss** (POSITIVE when the informed
ceiling beats uniform); I had it inverted, which would have failed the `headroom > δ_range` gate and
falsely VOID-ed. (b) **b̄* rule**: the spec's "smallest budget with uniform loss ≥ δ_range" resolves to
the *most aggressive* budget (b=2) under the monotone loss(b̄), risking saturation + poor discrimination.
→ **b̄* := the budget with the LARGEST oracle-over-uniform headroom among budgets with a measurable
uniform loss** (off the benign plateau) — the spec's own Arm-O "largest oracle-over-uniform headroom"
criterion, repurposed from L-selection (moot, L=L0) to budget-selection; policy-agnostic (uniform +
oracle, never susceptibility → no firewall leak), and it targets the budget where the allocation axis
has the most leverage. Fixed in `ration_disc.pick_bbar`, `ration_conf` (headroom sign), and the
`adjudicate_ration` docstring. Caught pre-unblind, no results seen → a legitimate pre-freeze amendment.

- **Discovery launched** (`ration_disc`, p5.4xlarge H100 → g6e fallback, budget 110 min). Preflight
  embedded: clean ppl must match base_ppl anchor 22.42583 (±0.5, eager) through the passthrough hook;
  passthrough must be byte-identical to no-hook on VQA; base VQA must have range (>0.30). Then Σ_x at
  L0 → sink → oracle band-LOO → discovery sweep → freeze (δ_range, b̄*_ppl, b̄*_vqa). Predictions will
  be logged HERE from the discovery-only output BEFORE the confirmation job launches (§11 ritual).

## 2026-07-14 · Discovery landed (run 4) + two more confounds + contemporaneous prediction

Discovery run 4 completed clean (exit 0) after the preflight + `ppl_goodness` fixes. Preflight was
**bit-exact** (clean ppl 22.42583 = FUNC anchor, |Δ|=0.0000, n_seq=120), passthrough transparent,
**base VQA 0.576** (ample range), Σ_x over 130,900 rows, sink = **1** Σ_x eigendirection (coord 738
dominates), oracle max-band Δnll **+0.96** (real per-band structure). I examined the FULL discovery
sweep (discovery-only, no confirmation leak) — it is decisive and exposed two more confounds.

### The discovery signal (ppl leg, matched to the ppl-mode Q — already clean)
At the clean quantization-dominated budgets (b̄ = 2, 3, 4), **variance (energy) beats susceptibility
on BOTH behavior AND reconstruction MSE**:

| b̄ | susc ppl-loss | var ppl-loss | susc MSE | var MSE |
|---|---|---|---|---|
| 2 | **9.03** | 2.32 | **27541** | 2470 |
| 3 | 0.97 | 0.70 | 4913 | 1022 |
| 4 | 2.04 | 0.71 | 1490 | 681 |

Susceptibility allocation **starves high-energy / low-sensitivity directions** (Q ranks by curvature,
not variance) → catastrophic reconstruction (MSE 10× variance) → behavior dies. **The two-regime
dissociation — susceptibility wins behavior WHILE losing MSE — appears NOWHERE**; the two axes track
together (variance wins both where quantization dominates; they converge at fine budgets where the
clip floor dominates). **Mechanism:** compression allocation creates *unmatched* perturbations (a
starved high-energy direction gets a LARGE error there), violating the two-regime law's
matched-perturbation premise. So the map is a **diagnostic** (predicts damage at matched size) not a
**prescription** (cannot allocate a real resource better than energy). → **H_energy-suffices**, the
exact boundary the spec named. On VQA, variance also wins decisively (var@4b preserves VQA to −0.01;
susceptibility destroys it).

### Two confounds caught in the discovery data (both fixed pre-unblind, `493898f`)
1. **Mirror-sign bug** (`ration_conf`): `variance_mse − susceptibility_mse` is negative when variance
   wins → would have false-fired `halt-miswired`. Fixed to `susceptibility_mse − variance_mse` (>0 =
   mirror holds). At b=2 the mirror HOLDS cleanly (var MSE 2470 ≪ susc 27541) — the positive control
   passes; the quantiser is correctly wired.
2. **VQA clip confound**: ±4σ ranges calibrated on blank-image ppl activations catastrophically clip
   real-image VQA (uniform destroys VQA even at 8 bits), which fooled the argmax-headroom rule into
   b̄*_vqa=8 (a clip artifact, not allocation leverage). Fixed: Σ_x now calibrated on a MIX of ppl
   windows + 256 real-image VQA items (representative-set calibration). Variance (the winner) was
   robust to this either way — the fix sharpens the VQA b̄* and the uniform/susceptibility numbers,
   not the direction. Re-running discovery (run 5) with the mix.

### Contemporaneous PREDICTION (logged BEFORE the confirmation job — §11 ritual)
Based on the discovery-only pattern (not on any sealed data):

| Readout | Prediction |
|---|---|
| Range guard: sensitive b̄* exists? | **Yes** (ppl obliterates by b̄=2; VQA has range post-mix) |
| L* | **L0** (fixed, A-RATION-1) |
| Mirror: variance beats susceptibility on MSE? | **Yes** (Eckart-Young; b=2 var MSE ≪ susc MSE) |
| Primary E (susc − sink-aware) CI-lo > 0? | **No** — susc LOSES (E strongly negative) |
| Susc beats naive variance? | **No** — susc loses to variance too |
| Susc vs oracle (headroom fraction) | susc captures ~0.5 of headroom (beats uniform, not variance) |
| **Verdict** | **H_energy-suffices** — the two-regime map is diagnostic-only; it does NOT transfer to a compression-allocation prescription. A complete, mechanistically-explained boundary. |
| Arm K (KV machinery-reach) | variance ≫ uniform on KV too (energy axis dominates compression) |

This is a **win of the measurement**: the prediction that RATION would earn the practical gate does
NOT land; the result CORRECTS that prior and draws the precise boundary of the map's reach (a truth
we did not have — `feedback_truth_is_the_win`). Reported in the plain register, neither spun nor
softened. Confirmation will test this on the sealed half at the frozen (L0, b̄*).

## 2026-07-14 · Discovery FROZEN (run 6, mix-calibrated) + oracle-ceiling finding

Run 6 (mix Σ_x over 199,851 rows = 130,900 ppl + 68,951 VQA; hook-return bug fixed) completed clean.
**FREEZE:** L*=L0, b̄*_ppl=**2**, b̄*_vqa=**8**, δ_range ppl=0.0628/vqa=0.0719, sink=1 Σ_x eigendir,
banks + selections written to `results/ration_disc/out/ration_banks.pt`. Verdict prediction (logged
@ `46f86e9`) stands: **H_energy-suffices**.

**PPL (matched primary) — variance beats susceptibility at EVERY budget** (susc/var ppl-loss):
b2 8.79/2.53 · b3 1.32/0.27 · b4 0.83/0.22 · b6 1.80/0.21 · b8 1.22/0.21. Mirror holds at the MDE
budget (b=2: susc MSE 21200 ≫ var MSE 2098). **VQA (post-mix, now clean)** — variance preserves VQA
(loss 0.02–0.03 for b≥4) while susceptibility is worse at aggressive budgets (susc 0.119 vs var 0.031
at b=4); uniform (coord basis) still ~0.45 (energy concentrates in the eigenbasis, not coord axes).

**New finding — the oracle is a mis-specified ceiling (Arm O):** allocating by MEASURED per-band
Δbehavior ALSO starves energy (oracle@4b ppl-loss **44.69**, worse than uniform). So the failure is
NOT specific to the Q map — *any* importance/sensitivity axis (Q eigenvalues OR measured damage)
fails for compression, because it ignores reconstruction, and reconstruction (energy) governs
behavior under the LARGE, unmatched perturbations compression creates. **Mechanistic core:** the Q
operator's high-sensitivity directions carry LOW energy (SPECTER's "Q predicts damage where energy is
flat" ⇒ Q ⊥ energy), so a Q-informed bit budget starves the high-energy directions → catastrophic
reconstruction → behavior dies. Consequence: the "susceptibility-captures-X%-of-oracle-headroom"
metric is void (variance beats the oracle); variance is near the true behavioral ceiling. This is a
DEEPER, cleaner boundary than the spec anticipated — reported as the finding, not spun.

**b̄* caveats (disclosed, verdict-robust):** b̄*_ppl=2 is the max-discrimination clean-regime budget
(mirror holds, susc obliterated). b̄*_vqa=8 is a WEAK-discrimination point (the contaminated
oracle-headroom rule picked it; susc/var both preserve VQA there) — so the VQA HEADLINE is the full
rate–distortion curve (variance wins at b=4–8), not the single b̄*=8 point. The verdict
(H_energy-suffices) is robust across the entire grid on both readouts; the frozen b̄* selections are
honored (no post-hoc swap, `feedback_no_post_unblind_rule_swap`).

## 2026-07-14 · UNBLINDED — confirmation landed (sealed half). Verdict: H_energy-suffices.

Pipeline `ration_run` (conf→layer→kv) complete on one instance. The sealed confirmation reproduces
discovery to the digit. **Prediction (@ `46f86e9`) LANDED.**

### §11 prediction grid — filled at unblinding
| Readout | Prediction | Landed (sealed) |
|---|---|---|
| Sensitive b̄* exists? | Yes | **Yes** — ppl obliterates by b̄=2 (uniform loss 8.84) |
| L* | L0 | **L0** |
| Mirror: variance beats susceptibility on MSE? | Yes | **Yes at b=2,3,4** (var MSE 2121<21103, etc.); INVERTS at b=6,8 (clip regime) |
| Primary E (susc − sink-aware) CI-lo > 0? | No (susc loses) | **No** — E=**−6.17** CI **[−6.24,−6.10]** (excludes 0) |
| Susc beats naive variance? | No | **No** — E=−6.23 CI [−6.30,−6.16] |
| Susc vs oracle headroom fraction | ~0.5 (superseded) | **0.026** — susc captures ~2.6% of the (contaminated) headroom |
| **Verdict (ppl, matched)** | **H_energy-suffices** | **H_energy-suffices** ✓ (mirror holds at b̄*=2) |
| Arm K (KV) | variance ≫ uniform | **Yes** — variance@2b 0.62 vs uniform 2.01; energy dominates KV compression |

### Sealed confirmation sweep (ppl-loss / vqa-loss / MSE)
| policy | b2 | b3 | b4 | b6 | b8 |
|---|---|---|---|---|---|
| susceptibility | 8.77/.53/21103 | 1.30/.53/2644 | 0.82/.08/1781 | 1.77/.02/506 | 1.19/.02/435 |
| variance | 2.54/.34/2121 | 0.28/.04/1025 | 0.23/.03/760 | 0.22/.04/676 | 0.22/.03/667 |
| sink-aware var | 2.60/.35/2127 | 0.28/.03/1026 | 0.22/.03/760 | 0.22/.04/676 | 0.22/.03/667 |
| oracle | 6.05/.53/5967 | 6.00/.53/5920 | **45.27**/.53/11739 | 0.87/.20/997 | 0.88/.03/466 |

### Verdicts (per readout)
- **PPL (matched primary): H_energy-suffices — SEALED, CLEAN.** susceptibility loses to sink-aware
  (E=−6.17, CI excludes 0) AND to naive variance (E=−6.23); the mirror positive control HOLDS at the
  MDE budget (var MSE 2121 ≪ susc MSE 21103). The two-regime map does NOT transfer to a compression
  prescription.
- **VQA (transfer): halt-miswired at frozen b̄*=8** — mirror=−232<0 because at 8 bits CLIPPING (not
  quantization) dominates MSE, so variance is not Eckart-Young-optimal there (the mirror holds only in
  the quantization-dominated regime, b≤4). NOT a wiring bug; the frozen (contaminated) oracle-headroom
  rule landed b̄*_vqa in the clip regime, where the VQA E is null (+0.007, straddles 0). The VQA
  ALLOCATION signal lives in the curve (variance beats susceptibility at b=4: 0.03 vs 0.08), which
  corroborates the ppl finding. Honored the frozen b̄* (no post-hoc swap); reported as a disclosed
  limitation of the selection rule.
- **Arm L (transfer): susceptibility loses at ALL 18 layers** (E_ppl<0, CI excludes 0 everywhere;
  strongest L0 −6.17, L4 −4.63). The L0-Q map transfers as a prescription NOWHERE.
- **Arm O (oracle): even MEASURED-damage allocation fails** (oracle ppl-loss 45.27 at b=4) — no
  importance axis beats energy for compression.
- **Arm K (KV): variance dominates KV-cache compression** (variance ≪ uniform/magnitude at every KV
  budget) — the machinery reaches KV; energy is the right axis there too.

**This is a win of the measurement** (`feedback_truth_is_the_win`): the "it will earn the practical
gate" prior did NOT land; the result CORRECTS it and draws the precise, mechanistically-explained
boundary — the two-regime susceptibility map is a **diagnostic** (matched-perturbation damage
predictor), not a **prescription** (compression-budget allocator), because importance ⊥ energy and
compression creates unmatched perturbations governed by reconstruction. IFF practical-bar NOT cleared
→ a bounded, complete truth. Adversarial critic auditing the headline before it is banked.

## 2026-07-14 · Adversarial critic — headline SURVIVES; execution closeout

An independent adversarial agent audited the ppl `H_energy-suffices` headline against the artifacts
(critic-before-belief, Principle #9), instructed to REFUTE. Every number reconciled from source:
- **Firewall clean** — δ_range (3.0×SE(uniform@8 discovery)=0.0628, reproduced to 1e-12), b̄*
  (policy-agnostic argmax-headroom; susceptibility never in the selector), sink, oracle_w all from
  discovery; conf loads the frozen banks. No sealed number touches any selection.
- **Paired E** correct: −6.1727 = −(8.7711−2.5984) on the 149 conf windows, item-paired, CI excludes
  0 by ~174 SE; frozen branch order, applied once.
- **Mirror** holds at b̄*=2 by ~9× (+18982) and gates the verdict (branch 2, before the H-branches).
- **Mechanism isolated by the `random` control** (NEW leverage from the audit): same Q basis, shuffled
  λ → MSE 5692 ≈ uniform 5800, vs susceptibility 21103 → the catastrophe is the λ-ORDERING
  anti-aligned with energy, NOT the rotation and NOT a quantiser bug. Q ⊥ energy read directly.
- **Oracle** strengthens (no importance axis beats energy); range guard passed on a genuinely
  sensitive regime (uniform 8.84 vs variance 2.54, 6.3-nat spread; random not saturated).

**Verdict: the ppl headline SURVIVES; nothing to re-run or re-scope.** Two disclosures folded into the
result doc R7 + limitations: (i) the VQA `halt-miswired` LABEL is a misnomer — it is the benign
clip-dominated regime (the mirror is a valid bug-detector only at b≤4); (ii) the refutation is of
susceptibility as a **standalone** compression axis — a within-level-set energy+susceptibility HYBRID
is untested and is the honest boundary of "diagnostic, not prescription."

**Execution complete, end-to-end.** Freeze `ration-v1` → D-suite 13/13 → offline gate 6/6 → preflight
bit-exact → discovery/freeze (6 runs, every failure instrument-not-science, all regression-guarded) →
sealed confirmation → arms R/M/S/L/O/K → 6-figure suite → adversarial critic → result +
RESEARCH_INDEX + README. Fleet clean ($0 idle); nothing trained; ~a few GPU-h on one L40S.

**Reuse verified (file:line, grepped not transcribed):** `inherit_pg1.load_pg1` /
`decoder_layers` / `eval_pg1` / `pg1_tasks` / `load_items` (`inherit_pg1.py:35,47,141,150,177`),
`inherit_core._split_hidden` (`inherit_core.py:70`), `_specter_shared.{build_ppl_item,build_vqa_item,
safe_ppl_gate,wikitext_windows,clean_forward}`, `carry_core.{materialize_q,stiff_split,paired_gain}`,
`_carry_shared.load_q_bank`, `_regrain_shared.{fetch,pinned_pg1_sha,effect_from,effect_se}`,
`specter_core.range_guard`, `bispec_core.saturation_guard`. NEW: `ration_core.py` only.
