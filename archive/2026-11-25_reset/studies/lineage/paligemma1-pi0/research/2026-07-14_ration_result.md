# RATION — the two-regime susceptibility map is a diagnostic, not a compression prescription

**Result doc.** Pre-registration: `2026-07-14_ration_spec.md`. Journal (amendments A-RATION-1..5,
contemporaneous prediction, unblinding): `2026-07-14_ration_journal.md`. Freeze `ration-v1`;
executed on AWS `pg` (PG1, eager, forward-only). Branch `science/ration`.

Baseline discipline: every behavior number below is recomputed in-run from the canonical harness at
the freeze SHA (`docs/BASELINES.md` discipline); base ppl anchor 22.42582860877315 reproduced
**bit-exact** in preflight.

---

## Question

The SPECTER two-regime law established a *diagnostic*: at matched perturbation size, the susceptibility
operator **Q** predicts behavioral damage in directions where **energy** (activation variance) is flat
(ρ_M4=0.649 vs ρ_M0=0.000). RATION asks the one question that turns a diagnostic into a prescription:

> **Does allocating a compression bit-budget by susceptibility (Q) preserve behavior better than
> allocating it by energy, at matched average bits?** — i.e. is the map a *prescription* (it spends a
> real resource better than the standard axis) or a *diagnostic-only* object (predicts damage but does
> not transfer to an intervention)?

## Setup

Frozen PG1 (`google/paligemma-3b-pt-224`, eager, bf16, 18 layers, d=2048). At layer L the entering
residual `x` is replaced by a quantised reconstruction `x̂ = R·Q_b(Rᵀx)` — a per-coordinate uniform
quantiser whose bits `b_i` are water-filled from a per-coordinate importance `w_i` at fixed average
`b̄`. **Only the pair `(R, w)` differs between policies**; the quantiser, budget, and eval are
identical, isolating the map's contribution. Seven policies: **susceptibility** (R,w = Q eigvecs,Q
eigenvalues, read directly from the banked SPECTER operator `carry_q_bank.pt`, L0, ppl-mode,
k_stiff=679), **variance** (Σ_x eigvecs, σ²), **sink-aware variance** (Σ_x eigvecs, sink-carrying
directions pinned to b_max — the strong energy rival), **magnitude**, **uniform** (floor), **random**
(shuffled-λ null), **oracle** (Q eigvecs, measured per-band Δbehavior). Budget grid b̄∈{2,3,4,6,8}.

**Pre-freeze amendments** (journal; each fixes a spec instrument defect, decided before any sealed
data): primary layer **L0** (the only banked/matched Q; the 18-layer sweep is a labelled *transfer*
arm — A-RATION-1); behavior readout = the **wired PG1 VQA harness** (eager, hooked, per-item) + blank-
image wikitext ppl, NOT `eval_p1.run_ai2d_eval` which is a PG2-mix/SDPA/aggregate harness incompatible
with PG1+injection+pairing (A-RATION-2); **item-paired bootstrap** for E, not the unpaired `bootstrap_
S_ci` (A-RATION-3); Q read direct as a full-rank ROTATION, not a projection, so no CONFLUX-R9
circularity (A-RATION-4); b̄* = argmax oracle-over-uniform headroom among budgets with measurable
uniform loss (A-RATION-5). Discovery/confirmation split 50/50 by content hash; b̄*/δ_range/sink/oracle
frozen on discovery only; the single primary excess computed once on the sealed half.

The ppl readout is **modality-matched** to the ppl-mode Q (the clean prescription test); the VQA
readout tests **transfer** of the ppl-calibrated map to multimodal behavior.

---

## Results (sealed confirmation half unless noted)

**R1 — H_energy-suffices (the headline, ppl, sealed).** At the frozen (L0, b̄*=2), allocating by
susceptibility preserves **less** behavior than the strong energy rival: the item-paired excess
`E = Δbehavior(sink-aware-variance) − Δbehavior(susceptibility)` = **−6.17 nll**, 95% CI **[−6.24,
−6.10]** (excludes 0). Susceptibility also loses to *naive* variance (E=−6.23, CI [−6.30,−6.16]). The
verdict is **H_energy-suffices**: the two-regime map does **not** transfer to a compression-allocation
prescription. (Susceptibility ppl-loss 8.77 vs variance 2.54 at b̄=2; variance beats susceptibility at
**every** budget in the grid — Fig 1.)

**R2 — the mirror positive control HOLDS, and it is a lever, not a coincidence.** Variance
water-filling is MSE-optimal by Eckart-Young, and at the MDE budget it wins reconstruction decisively:
susceptibility MSE **21103** vs variance MSE **2121** (mirror excess +18982 > 0). So variance beats
susceptibility on **both** behavior and reconstruction — the two-regime *dissociation* (susceptibility
wins behavior while losing MSE) appears **nowhere**. The quantiser is correctly wired (the control
passes); the axes simply agree.

**R3 — the mechanism: importance ⊥ energy, so importance-allocation starves reconstruction, and the
`random` control isolates it to the ORDERING.** Q ranks directions by curvature, not variance, and
SPECTER already showed Q predicts damage *where energy is flat* — i.e. Q's high-sensitivity directions
carry **low energy**. A Q-informed budget therefore gives few bits (large quantisation error) to
high-**energy**/low-sensitivity directions, producing 10× worse reconstruction (R2). The isolation is
clean: the **random** control uses the *same* Q eigenbasis but *shuffles* the eigenvalues, and it
reconstructs fine — MSE **5692 ≈ uniform 5800** — whereas susceptibility (same basis, *true* λ order)
gives **21103**. So the catastrophe is neither the rotation nor a quantiser bug; it is the
**λ-ordering being anti-aligned with in-basis energy** — Q ⊥ energy, read directly off the data. Under
compression the perturbations are **large and unmatched** (you choose the error size per direction),
and the local quadratic susceptibility does not govern them — **reconstruction (energy) does**. This is
the precise boundary of the two-regime law's reach: valid for matched (small) perturbations, silent for
the unmatched (large) perturbations that resource allocation creates.

**R4 — the map transfers as a prescription NOWHERE up the stack (Arm L).** Applying the L0-Q basis at
each of the 18 layers, the ppl excess E(susc − sink-aware) is **negative at every layer** (CI excludes
0 everywhere), deepest at L0 (−6.17) and L4 (−4.63), shallow but still negative at the ends (Fig 4).
Energy allocation beats the susceptibility basis at every site.

**R5 — even a MEASURED-damage oracle fails (Arm O).** The oracle allocates by *measured* per-band
Δbehavior, yet it too starves energy and is catastrophic at moderate budgets (oracle ppl-loss **45.27**
at b̄=4, worse than uniform; Fig 5). So the failure is **not specific to Q** — *no* importance/sensitivity
axis (Q eigenvalues **or** measured damage) beats energy for compression, because none accounts for
reconstruction. Variance is near the true behavioral ceiling; the spec's "oracle" ceiling is void.

**R6 — the machinery reaches the KV cache, and energy wins there too (Arm K).** Applying the quantiser
to all 18 layers' k/v-projection outputs (RoPE-aware — k_proj output is pre-RoPE), variance dominates
uniform and magnitude at every KV-bit budget (variance ppl-loss 0.62 vs uniform 2.01 at 2 bits; variance
preserves VQA to ≤0.02). Honest scope: no KV-Q is banked, so this demonstrates the allocation
*machinery* reaching the high-value long-context-memory setting; the map-transfer to KV is a follow-up.

**R7 — the VQA transfer leg: a disclosed selection limitation, corroborating in the curve.** At the
frozen b̄*_vqa=8 the adjudicator returns the label `halt-miswired`, but that label is a **misnomer here**:
the mirror positive control is a valid wiring-bug detector only in the quantisation-dominated regime
(b≤4, where it holds: +18982/+1619/+1021 at b=2/3/4), and it **inverts** at b≥6 (−170/−232) not because
the quantiser is broken but because at fine budgets **clipping**, not the quantisation step, dominates
MSE, so variance is no longer Eckart-Young-optimal (Fig 2). The frozen (oracle-contaminated) headroom
rule landed b̄*_vqa=8 in this clip regime, where the VQA excess is null (+0.007, CI straddles 0 — both
policies preserve VQA at 8 bits). The VQA **allocation** signal lives in the curve: at b̄=4 variance
beats susceptibility on VQA (loss 0.03 vs 0.08). We honor the frozen b̄* (no post-hoc swap) and report
the VQA leg as **clip-regime-invalid at the single point b̄*=8** (not a wiring bug) that corroborates the
ppl finding through the rate–distortion curve. The mirror-as-bug-detector should be gated to b≤4 in the
successor spec.

**Robustness.** The sealed confirmation reproduces discovery to the digit (susc/var ppl-loss at b̄=2:
8.77/2.54 sealed vs 8.79/2.53 discovery). Sink = 1 Σ_x eigendirection (coord 738 dominant), so
sink-aware ≈ naive variance — susceptibility loses to both, and H_sink-only is excluded.

---

## What this settles, and what it does not

**Settled (predictive ∧ mechanistic).** The SPECTER two-regime susceptibility operator is a
**diagnostic** — a matched-perturbation damage predictor — and **not a prescription**: it cannot
allocate a compression bit-budget better than the standard energy axis, on PG1 activations, at any
tested budget, at any of the 18 layers, and it is beaten even by a measured-damage oracle. The
mechanism is that importance is orthogonal to energy, so importance-allocation starves reconstruction,
which governs behavior under compression's unmatched perturbations. This draws the precise boundary of
the two-regime law's reach.

**IFF practical-bar: NOT cleared (a boundary, not a win of the gate).** The mission's practical gate
(faster/less-data/less-compute/higher-score via the map) is not earned — energy already does the job.
Per `feedback_truth_is_the_win`, this is a *win of the measurement*: the "it will earn the practical
gate" prior did not land; the result corrects it and yields a complete, mechanistically-explained
boundary we did not previously have. Reported in the plain register, neither spun nor softened.

**Not known / limitations.** (1) The VQA leg's frozen b̄*=8 is clip-invalid; a clean VQA allocation
verdict would re-pick b̄*_vqa in the quantisation-dominated regime (the curve already shows energy
winning). (2) The oracle is a mis-specified ceiling (importance-weighted, ignores reconstruction); the
"headroom fraction" metric is therefore void — but the range guard is unaffected (uniform loss 8.84 ≫
δ_range 0.063 establishes range independently). (3) Weights stay full precision — this is an
activation-allocation-axis result, not a claim about weight compression or beating production
quantisers (GPTQ/QuaRot/KIVI); the weight-space pullback of Q is the named follow-up. (4) PG1 only;
no PG2 number enters. (5) **The precise scope of the refutation** (the honest boundary,
per the adversarial critic): what is decisively dead is susceptibility as a **standalone** compression
axis — pure water-fill by λ vs energy. A **within-level-set hybrid** — protect high-energy directions
first, then break energy ties by susceptibility — is *untested*, and is the one setting where the
two-regime law's matched-perturbation premise actually holds (perturbations are matched *within* an
energy level set). It does not rescue the pre-registered H_prescriptive (the map cannot spend a budget
on its own), but "diagnostic, not prescription" is bounded to the standalone axis; the hybrid is the
natural successor — though the oracle result (R5) bounds how much *any* behavior-informed axis can add
over pure energy.

---

## Provenance & reuse

- **Instruments.** `ration_core.py` (NEW: water-fill, in-basis quantiser, 7 policy builders, paired
  bootstrap, `adjudicate_ration`, residual+proj substitutors; D-suite 13/13 green + offline gate 6/6
  green on the real Q bank). Everything measured reuses verified surfaces: `inherit_pg1.{load_pg1,
  eval_pg1,pg1_tasks,ppl_gate}`, `_specter_shared.{build_ppl_item,build_vqa_item,wikitext_windows}`,
  `carry_scope/carry_q_bank.pt` loader, `_regrain_shared.{fetch,pinned_pg1_sha,effect_from}`.
- **Artifacts (S3 `pg-lineage-769063704696`).** discovery `results/ration_disc/out/`; confirmation +
  arms `results/ration_run/out/{conf,layer,kv}/`; figures `results/ration_figures/out/` (6-figure
  suite, PNG+PDF).
- **Compute.** Forward-eval only, single GPU (g6e.8xlarge L40S), ~a few GPU-h; Q banked, nothing
  trained. Every failure during execution was instrument/plumbing caught fail-loud (clip floor, ppl
  anchor n_seq, hook-return semantics, mirror sign, VQA calibration, window locatability) — none
  touched the science; each is regression-guarded.
- **Index.** Registered in `studies/lineage/RESEARCH_INDEX.md` and `studies/lineage/README.md`.

*One line.* RATION took the one map that survived every blind test and asked it to spend a real
resource — compression bits — better than the energy axis everyone uses: it cannot, anywhere, because
susceptibility is orthogonal to energy and compression is governed by reconstruction, so the two-regime
law is a diagnostic of matched-perturbation damage, not a prescription for allocating a budget.
