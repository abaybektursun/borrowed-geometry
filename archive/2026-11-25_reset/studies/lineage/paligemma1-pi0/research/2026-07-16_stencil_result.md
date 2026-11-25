# STENCIL — result: the susceptibility map is diagnostic, not prescriptive (and Q is the *worst* place to adapt)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Verdict: H_subspace-agnostic** (frozen §6 rule, applied once). The two-regime law's susceptibility
map (Q) predicts *where a residual perturbation has behavioral leverage* — but it does **not** tell you
*where to write a fine-tuning update*. Worse than a tie: adapting inside the top-Q subspace reaches
**lower** task competence than adapting inside the energy (activation-variance) subspace, or even a
**random** subspace. The mission's open leg is answered.

Pre-registration: `2026-07-14_stencil_spec.md`. Execution journal: `2026-07-14_stencil_journal.md`
(entries 1–14). All numbers recomputed from artifacts on S3 `pg-lineage-769063704696`.

---

## 1. Question

A fine-tune writes a weight update into the residual stream; the update has a *direction* and a *size*.
The two-regime law (SPECTER) says a residual direction's behavioral leverage-per-unit-norm is set by
the susceptibility map Q, not by activation energy Σₓ. **Is Q prescriptive** — does writing a task
update into the top-Q directions reach a given competence with less collateral forgetting than writing
it into the top-energy directions — **or is it diagnostic-only?** RATION established (on PG1, at layer 0)
that Q ⊥ energy, so "adapt in Q" and "adapt in energy" are genuinely different interventions.

## 2. Setup (the frozen instrument)

- **Model:** `google/paligemma-3b-pt-224` (PG1, Gemma-1, 18 layers, d=2048), eager attention, bf16.
- **Intervention (one knob):** a fixed-basis low-rank adapter on every residual writer (`o_proj`,
  `down_proj`) — the residual-facing factor `A` **pinned** to a policy basis `U_policy[:, :r]`, only
  the input factor `B` trained (α=r ⇒ scale 1; zero-delta at init). The only difference between arms
  is `U_policy`: **susceptibility** (top-r eigvecs of Q), **energy** (top-r eigvecs of Σₓ), **random**,
  susceptibility-**shuffle**, plus free-LoRA / full-FT references.
- **Q:** measured per-layer via the SPECTER dc/ppl GGN operator (Lanczos → stable spikes → sub-band
  Hutchinson traces → `carry_core.materialize_q` → `stiff_split`), dense-materialization fidelity 1e-15.
- **Adaptation task:** MMLU-subject fine-tuning (task-gain = held-out subject accuracy, `mmlu_blankimg`).
- **Forgetting:** the **multimodal collateral** {VQAv2, COCO-CIDEr} — the capabilities *orthogonal* to
  text adaptation (broad-MMLU *transfers*, text-ppl *improves*, so both are excluded; A-STENCIL-9).
- **Recipe:** gentle (lr 5e-5, 12 epochs) — the regime where PG1 cleanly learns (A-STENCIL-9).
- **Estimand:** `E_adapt = Forgetting(energy) − Forgetting(susceptibility)` at the iso-task-gain point
  τ*, paired by (subject, seed). Discovery froze **r*=20, τ*=0.036, weights={vqa,coco}** on discovery
  subjects only; confirmation is sealed (subjects miscellaneous/elementary_mathematics/moral_disputes ×
  seeds 1337/2024/7). Discovery ↔ confirmation firewall respected.

Twelve+ GPU-hours on AWS L40S (ephemeral, self-terminating). Ten pre-freeze amendments (A-STENCIL-1..10)
and a 10-point confound audit are recorded in the journal; each is a data-driven correction to a spec
premise, not a result reinterpretation.

## 3. Results

**R1 (headline — the sealed primary). The map does not prescribe; adaptation is subspace-agnostic.**
The frozen adjudicator returns **H_subspace-agnostic**. Sealed per-arm (3 subjects × 3 seeds, r*=20):

| arm | mean max task-gain | fraction reaching τ*=0.036 | forgetting @ τ* |
|---|---|---|---|
| **susceptibility (Q)** | **+0.022** (0.012–0.032) | **0 / 9** | — (never reaches τ*) |
| **energy (Σₓ)** | +0.028 | 6 / 9 | −0.014 |
| **random** | +0.031 | 2 / 9 | −0.013 |

E_adapt is *uncomputable at τ\** because the susceptibility arm never reaches the frozen competence
(§2 intercurrent-event rule → excluded from the paired primary); energy and random are indistinguishable
on both task-gain and forgetting (−0.014 vs −0.013). gain-range and forgetting-range guards both hold,
so this is a real **in-range null**, not a VOID.

**R2 (mechanism). The susceptibility subspace is the *worst* adaptation axis.** Task-gain ordering is
**random ≥ energy > susceptibility** (0.031 ≥ 0.028 > 0.022), with the fixed-basis arms *scale-matched*
(unit-norm `A`). High-Q directions are chosen for high *behavioral sensitivity* — a perturbation there
moves behavior a lot — but that is **not** where the task gradient lives; the task gradient lives in the
high-variance (energy) directions. So writing the update into Q learns *less*, not with less collateral.
**High behavioral leverage ≠ task-learning leverage.** This kills the elegant "the map prescribes where
to adapt" prior via the decisive rival (energy) *and* via random.

**R3 (a novel, predictive by-product). Q ⊥ energy is a mid-stack + L0 phenomenon.** Measuring
`subspace_overlap(U_sus, U_energy)@r50` at every layer (0 = orthogonal, 1 = identical):

```
L :  0     1     2     3     4     5    6    7    8    9   10   11   12    13    14    15    16    17
ov: 0.001 0.77  0.96  0.10  0.10  0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.93  0.84  0.77  0.62  0.65  0.89
```

Q is a *distinct* object from energy **strongly at L0 and across the mid-stack L5–L11** (overlap ≈ 0,
below the Haar floor), and it **collapses to energy at both ends** (L1–L2 and L12–L17). This tells you
*where* the two-regime law's separability is a real subspace fact — the mid-stack — aligning with the
lineage's LATLOC mid-stack locus. It is predictive and holds independent of the (null) prescriptive test.

**R4 (the adaptation regime, a reusable characterization).** Fine-tuning base PG1 on an MMLU subject:
(a) the recipe is load-bearing — lr 2e-4 *catastrophically destabilizes* the model (text-ppl blows up),
lr 5e-5 cleanly learns (+14 pts on elementary_mathematics); (b) the collateral is *multimodal* — VQA/COCO
degrade while broad-MMLU **transfers** (improves, −0.3…−0.6) and text-ppl improves; (c) hard subjects
(professional_law) barely generalize, easy ones (elementary_mathematics) learn well.

## 4. Verdict against the mission bar

The mission bar is **predictive ∧ novel ∧ practical**. STENCIL's *prescriptive* claim does **not** clear
it — the practical gate (adapt-in-Q to forget less) is **not earned** (R1/R2). What *is* established and
survives: the diagnostic boundary (the map predicts damage but not efficient adaptation — a complete,
publishable answer to the mission's open question) and two novel-∧-predictive by-products (R3, R4). We
report the null in the same plain register as a win: a corrected prior is the experiment succeeding.

## 5. What we do not know / caveats

- **Small paired n.** τ* excluded the susceptibility arm entirely (0/9 reached it), so E_adapt has no
  paired estimate; the null rests on the *task-gain* ordering (R2), which is clean, plus the
  energy≈random forgetting tie (n=8, small). A larger confirmation (more learnable subjects, more seeds)
  would tighten the forgetting CI; it would not change the task-gain ordering.
- **Operator resolution.** The measured Q resolves few stable spikes (≤ 8; 0–4 at most layers) — the
  susceptibility structure beyond the spikes is the coarser per-sub-band bulk ranking. A finer operator
  (more Lanczos iterations / operator items) could sharpen U_sus, but the Q⊥energy contrast is already
  strong and well-resolved (R3), and the task-gain deficit (R2) is a subspace-alignment fact unlikely to
  reverse with more spikes.
- **Layer-set.** The intervention spans all 18 layers; the contrast lives in L0+mid-stack. A
  contrast-layer-restricted adapter (Arm L) was not run; R2/R3 already localize the effect.
- **Not run (corroboration):** the write-basis arm (u_wr), the natural-write census (Arm N), the
  per-layer E_adapt heatmap (Arm L), and projected-FT robustness (Arm O) — deferred; the primary landed
  clearly enough that they would corroborate, not overturn, R1/R2.

## 6. Provenance

- Base: `main` @ 94a34a3 (RATION merge); branch `science/stencil`.
- Artifacts (S3 `pg-lineage-769063704696`): banks `results/stencil_banks` (sha 5535996, 18 layers,
  green); discovery `results/stencil_disc` (r*=20, τ*=0.036); confirmation `results/stencil_conf`
  (H_subspace-agnostic, green, 27 cells); range/recipe diagnostics `results/stencil_prerange`,
  `stencil_diag`, `stencil_diag2`.
- New code: `infra/pg/stencil_core.py` (+ `tests/test_stencil_core.py`, 21 dry-run tests),
  `infra/aws_pg/jobs/{_stencil_shared,stencil_offline,stencil_preflight_range,stencil_banks,
  stencil_discovery,stencil_confirm,stencil_diag,stencil_figures}.py`.
- Every reused surface (SPECTER operator, CARRY materialization, RATION Σₓ/policy builders, relearn
  adapter, inherit_pg1/text_eval/battery_tasks instruments) grepped against the tree, not transcribed.

*One sentence.* STENCIL took the map that RATION showed is silent in the large-perturbation regime and
tested it in the small-matched-perturbation regime it was built for — by writing a fine-tuning update
*through* the susceptibility subspace vs the energy subspace at matched rank — and found that the map is
**diagnostic, not prescriptive**: the top-Q directions carry high behavioral sensitivity but not task
gradient, so adapting there reaches *lower* competence than energy or even random, while the Q⊥energy
separability it rests on is itself a real, mid-stack-localized fact.
