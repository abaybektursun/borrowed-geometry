# STAGEDIFF — remediation plan after the W4 reviews (2026-09-05)

As-of: branch `stagediff` @ bb6bd6c7 + the w5 probe artifacts; tag `stagediff-freeze-1` = 8515b32a; fleet idle.
Inputs folded here: the executor's review (`results/REVIEW_2026-09-05.md`, D1–D5, P1–P5), the research director's
review (defects 1–10, received 08:41 CDT), and the different-model critic (two additions: the no-BOS coincidence and
the carry-gate arithmetic). Every number in this plan was recomputed from an artifact named beside it.

The frozen spec is not edited. Everything below lands as a dated addendum (§15.20), retagged claims, re-rendered
results, new cells under fresh prefixes, or code that reads those cells.

---

## 0. What the plan does

1. Correct the two headline labels that the artifacts do not support: "only DROID loses" and "distributed".
2. Add the missing instrument statements (start token, I2 energy, J-lens power, ROT floor, TRACE reach, I3 naming).
3. Run three small experiments that decide what the measured quantity is (E1), floor ROT (E2), and separate the
   trace from the mean direction (E3).
4. Re-render every document and figure from the corrected verdict; retag the claims ledger; record the reading.

It does not re-open the design, add hops, or change any frozen rule. Frozen rules still decide the headline; the
addendum says where they had no room.

---

## 1. The result that survives (the sentence the write-up carries)

Two robot-only fine-tunes of MolmoAct2 (LIBERO, DROID) lower next-token accuracy on 73 held-out plain-text items by
0.10–0.12 under the checkpoints' own start token and by 0.07–0.15 under two other start tokens, and double wikitext-2
perplexity (9.9 → 22.7 across the three MolmoAct2 stages), while five-shot MMLU cloze (a relative choice among four
options) moves at most 0.03 at any hop and the logit lens still ranks the intermediate in the top 10 at the parent's
rate. The LIBERO head's shared-vocabulary rows are byte-identical to the parent's, so no head repair is possible
there; at DROID a head transplant recovers 5 of the 9 lost items (18/73 vs child 13/73, parent 22/73), a same-norm
random head 1 of 9. Which of the two robot hops "loses most", and whether either clears the frozen rule, depends on
the start token and on the bootstrap seed. Whether the loss is a loss of the answer or a flattening of the output
distribution is what E1 decides.

---

## 2. Consolidated defect register

Sources: **Dir n** = director's defect n; **Ex Dn/Pn** = executor's review; **Cr** = critic. Fix type: **doc** = addendum /
retag / re-render; **code** = verdict or renderer; **exp** = new cell. Plan items are in §3–§5.

| ID | defect | source | verified evidence (artifact) | blast radius | fix → items |
|---|---|---|---|---|---|
| F1 | Carry gate could not pass: "distributed" is a no-power label | Dir 1, Cr | `verdict.json pairs.H5p.B1-beh.I1.R_se` = 0.480 → 2·SE 0.96; max margin = 1.0 − 0.11 = 0.89. Trace: 2·SE 3.68 | verdict `which_part_carries`, S-4, S-5, summary answer, grid R_head row, form Q3 | code C1, C2; doc D1, D2 |
| F2 | Phenomenon rule had no room and is seed-fragile: "only DROID loses" is an artifact of the 2000-draw seed-1337 bootstrap | Dir 2, Ex D1 | `flags[0]` floor B1-beh 0.117 ≥ τ 0.05 (already in the verdict, ignored by the prose); p_hop(H5′) 0.0195 ± 0.0049 over 11 seeds vs BH cut 0.0167; 20 000 draws: 1/11 seeds reject; exact McNemar 12/3 → 0.0176, ×2 = 0.035, not rejected; H5 misses by 0.008 | R1, S-1, primary-hop designation, every "at the primary hop" reading | code C1, C2, C5; doc D1, D2 |
| F3 | The loss and its per-hop attribution depend on the start token | Dir 3, Ex D2/P1, Cr | probe-w5 confirmation strict: C4 0.370 / 0.301 / 0.397, C5 0.274 / 0.205 / 0.247, C6 0.301 / 0.178 / 0.247 (none / im_end / endoftext); H5′ Δ −0.068 / −0.123 / −0.151; C0→C4 span −0.137 / −0.219 / −0.041; C6 no-BOS = C4 as run = 0.301 | R1 robustness, instrument statement §15.2 | exp E1 (grid completed); code C1; doc D1, D3 |
| F4 | The measured quantity may be output-prior flattening, not loss of the answer; ranking never measured | Dir 4 | `w1/bat-*/2 samples/B1-beh__clean.jsonl`: mean top-1 p 0.562 → 0.480 → 0.374 → 0.217 (C0, C4, C5, C6); share top-1 p < 0.2: 0.082 → 0.137 → 0.288 → 0.411; lost items go from p_target 0.93–1.00 at C4 to 0.01–0.11 at C6 with " " / " the" / "\n" on top; MMLU cloze flat; perplexity doubles | the question's framing; position vs SEFE (2505.02486 — the id 2506.00688 in the director's review resolves to a different paper; corrected 14:50Z) | exp E1; doc D3, D8 |
| F5 | I2's δ̄ is the mean/massive-coordinate direction; the random-difference control is not energy-matched | Dir 4, Ex D3/P3 | banks `trace_C4/C5/C6.pt`: removed-energy fraction of child band activations along unit δ̄: 0.94 (H5′ as run), 0.22 (H5 as run), 0.48 (H5 pos 1..4), μ_C 0.88 / 0.79, random 0.0005; cos(δ̄, μ_C) 0.75 at H5′; coordinate 4 = 257 of ‖μ_C‖ 266 at L20; probe: projecting μ_C itself → 0.000 / 0.014; every δ̄ variant → 0.00–0.055 | R3, HB/H1b, S-5, F4 figure, "10× more damaging than random" | exp E3; code C1, C2; doc D1, D2 |
| F6 | J-lens is behind the logit lens on every checkpoint; the W2 fit is converged, so this is the instrument, not fit size | Dir 5, Ex D5/P2 | probe lens sweep 16/32/64 pass@10: C0 0.248/0.251/0.252 vs logit 0.304; C4 0.064/0.070/0.068 vs 0.202; C5 0.063/0.065/0.069 vs 0.197; C6 0.112/0.113/0.104 vs 0.195; W2/W1 discovery ratio 0.85, 0.91, 1.01, 0.91, 0.51, 0.42, 0.28, 0.63 (C0a, C0b, C1..C6); released 479-prompt base lens 0.197 on C0 | R4, S-3, S-8, "J-lens collapse at C3" wording | code C2; doc D1, D2 |
| F7 | ROT has no instrument floor | Dir 6 | no floor key for ROT in `verdict.json` (`floors` holds pass@10, B1-beh, B2 only); the two C0 fits exist (`w2/fit-C0a/1`, `fit-C0b/1`) | S-7, "rotate little 0.94" | exp E2; code C1; doc D2 |
| F8 | TRACE relevance had no power (0 everywhere, null included) and is blind to the 2 955 added tokens | Dir 7, Ex D4/P4 | `flags[3..5]`; probe: δ̄ relevance 0 at all cells under both lenses, positions 1..4 included; μ_C reads " right, left, task, bowl" at L20 under the logit lens (0.2) but μ_P was not banked | S-6, HB verdict | exp E3 (μ_P, full-vocab relevance); doc D1, D2 |
| F9 | I3 is an ablation; "hallucination rate" names a quantity it does not measure; n 6–13 | Dir 8 | flip-to-alternative 0.00–0.08 on every side (`pairs.*.I3`); n 6–13 | R5, S-8 | code C2; doc D2 |
| F10 | Hour ledger empty; compute unreconciled | Dir 9 | `PROJECT.md` §1 "actual h" empty; S3: 39 attempts over 27 cells incl. w5 (35 / 23 before); reports said "about 20 GPU-hours", "8 superseded" | form Q-last, PROJECT | doc D5 (user fills hours) |
| F11 | Required reading skipped; positioning missing | Dir 10 | `CLAIMS.md` row 28: 2607.14280 "TO READ before W3"; rows 26–33 all TO READ; SEFE (2505.02486) not in the ledger | write-up positioning, S-8 | doc D8 |
| F12 | The prose did not print the verdict's own "no room" flags | Ex (this pass) | `flags[0..2]` exist; RESULTS.md head and EXECUTIVE_SUMMARY.md do not mention them | every reader | code C4 (standing rule) |
| F13 | Shared-prefix restriction hides action-token argmaxes on ≤ 3 % of items at C6 | Ex P5 | probe `controls.fullvocab_argmax_above_prefix_*`: 0/255 C0, C4; 1 C5; 4–8 C6 (`<action_N>` after numeric cues) | instrument statement only | doc D1 |
| F14 | Probe banked μ_C but not μ_P; robot words in μ_C at L20 unexplained | Ex P4 | probe `TRACE_probe.cells.meanC_logitlens` | HB wording | exp E3 |

---

## 3. Experiments (GPU). Written before taken.

Common: launcher `./infra/aws_pg/pg run <job> --args "…" --budget-min N --weights <dirs> --s3-prefix results/stagediff/w6/<cell>/<attempt> --json --detach`; profile `fuelos`, `us-east-1`, `g6e.2xlarge`, four concurrent. Every cell: discovery printed, confirmation sealed (the seal is a habit now, not a blind — the confirmation half was opened at 05:34Z; every reading below is **exploratory, post-unblind** and is labelled so in the addendum). Items, tokenization, BOS handling and forwards are the frozen modules (`stagediff_items.py`, `stagediff_models.py`); nothing is re-derived.

### E1 — What is lost: answer rank vs output-distribution shape, under three start tokens (decides F3, F4)

- **Quantity.** For each prompt and checkpoint, under start token ∈ {none, `<|im_end|>`, `<|endoftext|>`}:
  (a) strict correct (as frozen); (b) **candidate-rank correct** = the in-context target token has the highest logit
  among the set's candidate targets (candidate set = the union of in-context single-token targets of all strict items
  in that set, e.g. the digits for order-ops; defined per set, fixed before the run, banked); (c) target rank in the
  shared-prefix distribution; (d) next-token entropy over the shared prefix and over the full vocabulary (nats);
  (e) p_target, top-1 p, top-1 token.
- **Items.** All 255 target-set items over both halves: 136 strict (candidate-rank and strict readouts) and all 255 for
  the first-token variants. *Correction 2026-09-05 14:30Z, before any launch:* the plan's first draft counted the 538
  B1-int items as target-bearing; only the three target sets carry a next-token target (association, poetry and typo
  score intermediates, not targets), so n is 136 / 255, with a paired 2·SE of about 0.085 / 0.06 on a rate. The
  entropy readout is continuous and carries the power; the candidate-rank rule below is read with its own floor.
- **Checkpoints.** C0, C1, C2, C3, C4, C5, C6 (the full lineage; W1's bosflip covers only none / im_end).
- **Pairing and summary.** Same item, parent vs child per hop; paired item bootstrap 20 000 draws (seed 1337) for each
  of (a), (b); paired mean difference with CI for (d).
- **Floor / ceiling / VOID.** Floor for (b): the C0-vs-C0 identity is 0 by construction, so the floor is the paired 2·SE
  at n 674 (banked). Ceiling: (b) ≥ (a) always (a strict-correct item is candidate-correct); a hop where (a) drops but
  the candidate set has fewer than 4 members is VOID for that set. VOID if any convention's strict accuracy fails to
  reproduce W1/W5 item for item.
- **Pre-stated expectation (executor).** Candidate-rank accuracy drops at H5 and H5′ by less than strict accuracy
  (partial flattening); entropy rises monotonically C4 → C5 → C6 under all three start tokens.
  **Refuting observations:** candidate-rank Δ within its floor at both robot hops while strict Δ ≤ −0.07 → the loss is
  output-prior flattening (F4 as the director states it; the write-up's question is re-aimed); candidate-rank Δ equal to
  strict Δ within 2·SE → the answer itself is lost and the flattening reading is refuted.
- **Cost.** One cell per checkpoint, budget 20 min each (boot + sync ≈ 4, load 1, forwards < 2): 7 cells ≈ 70 GPU-min;
  two rounds at four concurrent ≈ 30 min wall.
- **Code.** New job `infra/aws_pg/jobs/stagediff_rank.py` (StageForward + `beh_items` + `int_items`; candidate sets
  banked in `out/inputs/candidates.json`; samples: one right and one wrong per set per convention with prompt, top-1,
  p_target, entropy). Stub dry-run that fails on a candidate set of size 1.
- **Prefix.** `results/stagediff/w6/rank-C{k}/1`.

### E2 — ROT instrument floor (decides F7)

- **Quantity.** The frozen ROT statistic (band median over layers 12..31 of the cosine between per-token read-out
  vectors v_t = J_ℓᵀ(γ ⊙ W_U[t]) of two lenses, parent head) computed between the two C0 half-lenses (`fit-C0a`,
  `fit-C0b`) on the same C0 weights; also with own heads (identical here).
- **Reading.** Floor = 1 − that value (fit noise of the instrument on an identity pair). ROT at H5′ (0.938) and H5 is
  "rotates little" only if 1 − 0.938 = 0.062 exceeds the floor by a margin the two C0 fits' spread supports; else
  ROT is stamped UNFLOORED → VOID as a reading and S-7 is retagged.
- **Pre-stated expectation.** Identity ROT ≥ 0.97 (floor ≤ 0.03). **Refuting observation:** identity ROT ≤ 0.94.
- **Cost.** One cell, budget 20 min. *Implementation note (14:40Z):* a dedicated job `infra/aws_pg/jobs/stagediff_rotfloor.py`
  (`--fit-a … --fit-b …`) instead of new flags on the pair job — smaller and it asserts the self-pair ceiling (a lens against
  itself = 1) before reading the identity pair.
- **Prefix.** `results/stagediff/w6/rot-floor-C0/1`.

### E3 — I2 with energy-matched controls; TRACE with the parent mean and the full vocabulary (decides F5, F8, F14)

- **Directions (unit vectors per band layer), child C ∈ {C5, C6}, parent C4:**
  1. δ̄ as run (positions 0..4);
  2. δ̄ ⊥ μ_C: δ̄ with its μ_C component removed, renormalised — the test of "anything beyond the mean shift";
  3. μ_C (child band mean), 4. μ_P (parent band mean);
  5. PC1 of the child's band activations over positions 1..4 (structured control from the same operator);
  6. **energy-matched random**: v = cos θ·μ̂_C + sin θ·r̂, r̂ ⊥ μ̂_C random, θ chosen per layer so that the removed-energy
     fraction E[(h·v)²]/E[‖h‖²] equals δ̄'s at that layer (banked); 4 draws;
  7. plain random unit directions, 2 draws (the old control, kept for continuity).
- **Banked per direction and layer.** cos with μ_C, cos with δ̄, removed-energy fraction; then B1-beh (both halves,
  strict and first-token) and B2 (285 items) under projection at all band layers, as in the frozen I2.
- **Reading rule.** δ̄ is a trace only if its accuracy loss exceeds the energy-matched control's by more than 2·SE
  (paired, 136 items) **and** δ̄ ⊥ μ_C's loss exceeds plain random's by more than 2·SE. Otherwise S-5 is retagged
  "VOID as a trace test: the projection removed 22–94 % of the activation energy; the effect is a norm ablation".
- **TRACE.** Logit-lens read-out (top-25) of μ_P, μ_C, δ̄, δ̄ ⊥ μ_C at layers 12..31; relevance over (i) the shared
  prefix with ROBOT_VOCAB, (ii) the full 151 936-row vocabulary with every added `<action_*>` / state token counted as
  robot vocabulary (list banked from the tokenizer). Report relevance(μ_C) − relevance(μ_P): the robot words at L20 are
  a finding only if they are absent from μ_P.
- **Floor / ceiling / VOID.** Floor: plain random's loss (≈ 0.02–0.04). Ceiling: μ_C's loss (≈ everything). VOID if
  the energy-matching misses δ̄'s fraction by more than 0.05 at any layer, or if the as-run arm fails to reproduce the
  pair cell's count (2/73 at C5, 3/73 at C6).
- **Pre-stated expectation.** δ̄ ⊥ μ_C costs no more than plain random at H5′ (the trace is the mean shift); at H5 it
  costs more than random but not more than the energy-matched control (the position-3 term). μ_P already reads
  " left / right / task" at L20 on C4. **Refuting observation:** δ̄ ⊥ μ_C's loss > energy-matched control + 2·SE.
- **Cost.** Two cells (C5, C6), budget 40 min each (load 1, 11 arms × (B1 3 s + B2 65 s) ≈ 13 min, TRACE 2 min);
  optional third cell for H4 (C3 → C4) at the same price.
- **Code.** Extend `infra/aws_pg/jobs/stagediff_probe.py` with `--i2-matched` (directions 2, 4, 5, 6 and the banks) and
  `--trace-fullvocab`; stub dry-run must fail when the energy match is off by > 0.05.
- **Prefix.** `results/stagediff/w6/i2m-H5/1`, `w6/i2m-H5p/1` (`w6/i2m-H4/1` optional).

### E3b — control matched to δ̄ ⊥ μ_C's own removed energy (added 16:00Z after E3 landed)

E3 at H5′ found that no mean-family direction can match δ̄'s removed energy (δ̄ 0.94 > μ_C 0.88; the cell stamped itself
VOID as designed) and that δ̄ ⊥ μ_C (0.067 of the energy) costs +0.125 of accuracy against +0.007 for random directions
(0.003). Whether that residual is a direction or a norm effect through the other high-variance axes needs a control matched
at 0.067. **Design.** `stagediff_probe.py --i2-matched --em-target perp`: four directions v = cos φ·p̂ + sin φ·r̂ with p̂ a
random unit vector in the span of the top-3 centred PCs of the child's band activations (μ̂_C component removed), r̂ random
and orthogonal, φ per layer so the removed energy equals δ̄ ⊥ μ_C's (tolerance 25 % of the target); arms δ̄ as run, δ̄ ⊥ μ_C,
emp0..3, two plain random, clean; B1-beh and B2. **Rule.** δ̄ ⊥ μ_C is a residual direction only if its loss exceeds every
matched draw's with a paired CI excluding 0 (136 items). **Expectation (journal, before launch):** the matched controls cost
as much. **Cells.** `w6/i2mb-H5p/1`, `w6/i2mb-H5/1`, 60 min budget each. *Outcome (17:15Z):* the 3-PC and 8-PC spans both fell
short of the target energy on most band layers (the match tolerance stamped VOID as designed; cells `i2mb-H5/{1,2}`,
`i2mb-H5p/3`); the reading is by inequality (H5: lower-energy controls cost more → no residual direction) and by the bank
axis analysis (H5′: δ̄ ⊥ μ_C is the maximum off-mean energy axis, |cos| 0.74–0.95 → no equal-energy control exists).

### Budget

| item | cells | GPU-min (budget) | wall at 4 concurrent |
|---|---|---|---|
| E1 | 7 | 140 (≈ 70 used) | ≈ 30 min |
| E2 | 1 | 20 | with E1's second round |
| E3 | 2 (+1) | 80 (+40) | ≈ 40 min |
| total | 10–11 | ≈ 240–280 budget, ≈ 2.5–3 GPU-h used | ≈ 75 min |

Launch order: E1's seven cells and E2 first (they decide the framing), E3 in the second round.

---

## 4. Code changes (offline, no GPU)

- **C1 `scripts/stagediff_verdict.py`.**
  - `verdicts["H0"]` keeps the frozen outcome and gains `frozen_rule_status`: "fired at H5′ under the 2000-draw
    seed-1337 bootstrap; no room (floor 0.117 > τ 0.05); not reproduced at 20 000 draws or by the exact test".
  - `verdicts["which_part_carries(B1-beh)"]` → "UNDECIDED — carry gate had no room" with a `carry_gate_room` block per
    arm: R_se, 2·SE, max achievable margin (1 − R_ctrl), `could_pass: false`.
  - Print absolute counts beside every R: parent, child, arm right-of-73.
  - Read E2: `floors["ROT"]` = 1 − identity ROT; stamp `pairs.*.ROT.floored` and VOID if below floor.
  - Read E1: `convention_table` (7 checkpoints × 3 start tokens, strict and candidate-rank, entropy) and per-hop Δ
    under each; `quantity_verdict` from E1's rule.
  - Read E3: `pairs.*.I2_matched` (loss vs removed-energy fraction per direction; the two 2·SE tests) and
    `TRACE.full_vocab`, `TRACE.meanP_vs_meanC`.
  - I3 keys rendered as `ablation_flip_rate`; artifact keys unchanged.
- **C2 `scripts/stagediff_results_md.py`.** Rewrite R1–R6 and the executive summary's answer from the corrected verdict:
  R1 = the §1 sentence + the convention table + the fragility statement; R2 = counts 22/13/18/14 of 73 and the
  carry-gate arithmetic ("no outcome could have passed"); R3 = the energy numbers, VOID as a trace test, TRACE no power
  and added-token blindness; R4 = the J-lens instrument statement with the convergence sweep, L_int on the logit lens
  only; R5 = ablation flip rates with n; R6 = both robot hops together. Lines 24 and 68 (the "REFUTED" rows for H1a /
  H1b) become "UNDECIDED (gate had no room)" / "VOID (unmatched control)".
- **C3 Figures.** Regenerate F1–F6; add F7 (convention grid: 7 × 3 strict accuracy with the three hop-delta rows) and F8
  (accuracy loss vs removed-energy fraction, one point per direction, from E3).
- **C4 Standing rule in the renderer.** Any verdict flag containing "no room", "VOID" or "seed-fragile" is printed in a
  "Gates that could not fire" block above R1. The renderer refuses to run if `flags` is non-empty and the block is missing.
- **C5 `infra/pg/stagediff_stats.py`.** Add `mcnemar_exact(lost, gained)`; default 20 000 draws for every exploratory
  bootstrap (the frozen 2000-draw numbers stay as recorded).
- **C6 Jobs.** `stagediff_rank.py` (E1), `stagediff_pair.py --identity/--rot-only` (E2), `stagediff_probe.py
  --i2-matched --trace-fullvocab` (E3); each with a stub dry-run and a registered failing input.

---

## 5. Document changes

- **D1 `SPEC.md` §15.20 (dated, post-unblind, exploratory).** One entry with sub-items F1–F9, F12, F13: the defect,
  the artifact, what the frozen rule decided, what the corrected reading is, and which E-cell (if any) resolves it.
  Additions only; nothing above §15 is touched.
- **D2 `CLAIMS.md` retags.**
  S-1 → UNDECIDED (rule had no room and is seed-fragile; sign of the loss robust to start token);
  S-3 → MEASURED on the logit lens only, J-lens VOID with the instrument statement;
  S-4 → UNDECIDED (gate could not pass; counts 18/73 vs 13/73 vs 22/73, control 14/73);
  S-5 → VOID as a trace test (unmatched control; energy 0.94 vs 0.0005) pending E3;
  S-6 → VOID (no power; prefix-only) pending E3;
  S-7 → UNFLOORED pending E2;
  S-8 → renamed "ablation flip rate", exploratory, n 6–13;
  S-9 → "both robot hops show the same sign and the same undecided attribution".
  New rows: S-11 start-token dependence (probe numbers); S-12 J-lens instrument statement (convergence sweep);
  S-13 I2 energy match (from E3); S-14 quantity verdict (from E1). Reading rows 26–33 and SEFE 2506.00688 get a
  status after D8.
- **D3 Re-render** `results/RESULTS.md` and `results/EXECUTIVE_SUMMARY.md` (from C2) after E1–E3 land; interim
  re-render today with the F1/F2/F5/F6 corrections so no reader sees the old labels.
- **D4 `JOURNAL.md`.** Entry for the review day: reviews received, the probe results, and — **before launch** — the E1,
  E2, E3 expectations and refuting observations exactly as written in §3.
- **D5 `PROJECT.md`.** Cell roster rows for w5 and w6; compute reconciliation (39 attempts / 27 cells; banked in-job event
  spans; boot + sync estimate; Cost Explorer once populated); the hour ledger is the user's to fill.
- **D6 `handoff/S5.md`.** The state after this plan executes.
- **D7 Checkers.** CK-7 (prose vs artifact) re-run on the re-rendered documents; new brief CK-12 "gate room": for every
  gate in the verdict, the floor, the ceiling, the achievable range, and whether the observed value could have fallen
  on either side.
- **D8 Reading, before the write-up is finalised.** 2607.14280 (DiMaS: decodable but not steerable — bears on F9),
  2311.12786 / 2505.16831 / 2501.13453 (suppression not deletion), 2505.02486 (SEFE, ICML 2025; not 2506.00688 — superficial vs essential
  forgetting — the pattern MMLU-flat / argmax-and-perplexity-degraded must be positioned against it or the result reads
  as a relabel), 2509.22195 (VLM2VLA), 2604.00829 (LinguDistill). Full text for the specific claim; ledger rows updated.

---

## 6. Execution order and to-do lists

Owner: **Ex** = executor (this session or its successor), **U** = user. Done-criterion in brackets.

### Phase 0 — Today, offline (no GPU)
- [x] **Ex** C1 verdict corrections for F1, F2, F5, F6, F9, F12 [verdict.json carries `carry_gate_room`,
      `frozen_rule_status`, UNDECIDED / VOID labels; `flags` unchanged].
- [x] **Ex** C4 standing rule + C2 interim prose [RESULTS.md and EXECUTIVE_SUMMARY.md open with "Gates that could not
      fire"; no line says "distributed" or "only DROID" without the qualifier].
- [x] **Ex** C3 regenerate F1–F6 [file mtimes after the verdict's].
- [x] **Ex** D1 §15.20 [entry present, dated, "exploratory, post-unblind" in its header].
- [x] **Ex** D2 retags S-1, S-3–S-9; add S-11, S-12 [each row cites an artifact path].
- [x] **Ex** D4 journal entry with the E1–E3 expectations [timestamped before any w6 launch].
- [x] **Ex** C5, C6 code with dry-runs [each stub dry-run fails on its registered bad input and passes on the stub].
- [x] **Ex** commit named files (`git add` by path).

### Phase 1 — GPU (≈ 75 min wall)
- [x] **Ex** launch E1 ×7 and E2 under `w6/…/1` [queued 14:34Z; g6e capacity dry in every AZ, relaunched 14:38Z with g5.2xlarge as the last fallback — instance ids in the launch log once placed].
- [x] **Ex** poll `STATUS` / `out/metrics.json` only; on a failed cell, pull the traceback, fix, relaunch under `/2` [i2m-H5p/1 stalled on a g5.4xlarge (no heartbeat 31 min), killed and rerun as /2; operations note].
- [x] **Ex** launch E3 ×2 (+1) when slots free [i2m-H5 14:43Z, i2m-H5p/2 15:36Z; E3b ×2 queued 16:00Z].
- [x] **Ex** pull every finished cell to `results/w6/`; commit.

### Phase 2 — Offline read-in
- [x] **Ex** C1 reads E1–E3; verdict regenerated [`convention_table`, `quantity_verdict`, `floors.ROT`, `I2_matched`
      present; VOID stamps where the rules in §3 say so].
- [x] **Ex** C2/C3 final re-render, F7, F8 [numbers in prose equal `verdict.json` — CK-7 checks].
- [x] **Ex** D2 add S-13, S-14 with status; D3; D5 roster and compute; D6.
- [x] **Ex** commit.

### Phase 3 — Checks
- [x] **Ex** spawn CK-7 and CK-12 (read-only) on the re-rendered documents; answer FLAGs the same hour with a dated change [review-1 pass at 14:45Z: both FLAG, both answered (reports in `checks/reports/review-1_*`); review-2 pass on the final render: CK-7 FLAG (two stale literals) and CK-12 FLAG (ROT row room, one-item E1 clause, E3b void propagation, B2 sentence), both answered by 17:25Z; reports `checks/reports/review-2_*`].
- [ ] **U** spawn the different-model critic on the corrected artifacts (CLAUDE.md Provenance 3). *Ready: final render committed.*
- [ ] **U** fill the hour ledger; Cost Explorer reconciliation when it populates.

### Phase 4 — Write-up
- [x] **Ex/U** D8 reading (DiMaS full text; Jain et al. full text; SEFE full text, id corrected to 2505.02486; four abstracts) — ledger rows filled; positioning paragraph lands with the Phase-2 re-render.
- [ ] **U** form answers in the user's voice from the re-rendered executive summary.

---

## 7. Decision rules: how the w6 cells change the write-up

| cell result | write-up consequence |
|---|---|
| E1: candidate-rank Δ within floor at H5 and H5′, strict Δ ≤ −0.07, entropy up | Headline becomes "robot-only fine-tuning flattens the next-token distribution on plain text; the answer stays top-ranked among candidates". Position against SEFE. The head/trace/workspace question is re-aimed at the distribution shape (head + norm are the natural carriers; note I1 recovers 5 of 9). |
| E1: candidate-rank Δ ≈ strict Δ | "Loss of the answer" framing stands with the convention caveat; F4 closed as refuted. |
| E1: result differs across start tokens | The instrument statement says so; the write-up reports the range, not one number. |
| E2: identity ROT ≥ 0.97 | ROT 0.938 is a small measured rotation; S-7 MEASURED with floor. |
| E2: identity ROT ≤ 0.94 | ROT uninformative; S-7 VOID; F5 figure's ROT row removed. |
| E3: δ̄ ⊥ μ_C ≈ random | S-5 VOID as a trace test; R3 states "mean-direction ablation"; HB dropped from the summary. |
| E3: δ̄ ⊥ μ_C > energy-matched + 2·SE | A residual direction exists; TRACE it under the full vocabulary; S-13 MEASURED; new claim needs its own control in a later spec. |
| E3: μ_P already reads robot words at L20 | The robot words are a C4 property, not an H5′ finding. |

---

## 8. Risks and what would change this plan

- VcpuLimitExceeded after kills (3–7 min vCPU hold): the launcher's retry loop covers it; do not exceed four cells.
- E1's candidate sets: a set with fewer than four candidates (multilingual has few strict items) is VOID for that set;
  report per set, never pooled.
- E3's energy matching is per layer and may not close within 0.05 at layers where δ̄'s fraction is 0.99 (L12 at H5′);
  those layers are stamped and the test uses the layers that matched.
- If E1 says "flattening", the pre-registered question was aimed at a neighbour of the measured quantity; that is
  stated in the addendum as the reviews' finding, not softened.
- Nothing here changes the frozen rules; if the user wants a second pre-registration for the flattening question, that
  is a new spec, not an edit of this one.

---

## 9. Phase 5 — third review (director, 2026-09-05 20:14 CDT): fixes, reruns, clarifications

Register (D = director's numbering), each with its fix and where it lands.

| D | defect | fix | home |
|---|---|---|---|
| 1 | "VOID by construction" at DROID rests on a 0.7 cosine threshold I chose; `perp_axis_H5p.json` shows a mean-removed PC1 with equal band-mean energy (0.0674 vs 0.0668, exceeding it at layers 23–31) | relabel S-13 at H5′ "VOID: matched control not run" until E3c lands; drop the cosine branch from the verdict | verdict, S-13, §15.20, RESULTS/summary |
| 2 | the E3b matcher interpolates downward from a random top-PC base, so it could never reach the target | E3c: bases = mean-removed PC1 (`pc1`) and the max axis orthogonal to both μ̂_C and δ̄ ⊥ μ_C (`orth`); per-layer match where the base carries ≥ the target, else a single band-mean match (one θ for the band); per-layer status banked | `stagediff_probe.py --em-base pc1,orth --em-match layer|band`; cells `w6/i2mc-H5p/1`, `w6/i2mc-H5/1` |
| 3 | the "max off-mean axis" (uncentred, all positions) and PC1 (centred, positions 1–4) are different objects; δ̄ ⊥ μ_C at DROID is a first-position shift (offline: 96–100 % of its projection from position 0 at every band layer; coordinates 0 / 3 / 396) | bank the per-position shares (`stagediff_bank_axis.py`), say it plainly in R3 and the summary | review json, prose |
| 4 | the ROT "measurable" rule (median below the identity band minimum) was chosen after the numbers; §6.1's floor is max(2·SE, |Δ between the two C0 fits|) | print three readings — §6.1 floor (identity median difference 0.0155), band-minimum, script rule — and name §6.1's as the frozen one | verdict `pairs.*.ROT.floor`, F5 caption, §11 row, S-7 |
| 5 | SPEC §11 line 268 still says "as predicted" for ROT; the rendered grid prints raw JSON | dated fix of the §11 cell; grid cells rendered as key: value with rounding | SPEC §11 (dated), renderer |
| 6 | one-sided one-item stamp: H5′/none prints "no strict loss ≥ 0.07" beside −0.074 (fails only the CI clause by 0.007) | symmetric rule: a strict clause decided by < 1 item in either direction is UNDECIDED; tally and DROID range re-derived | verdict `review.quantity`, renderer |
| 7 | summary says "both occur" without a clause; does not say "answer lost" is one convention of six | clause-backed sentence | renderer |
| 8 | "every number is in verdict.json" false: cosine +0.75 lives in the w5 probe (μ_C over positions 1–4) while E3's cos is 0.96 (μ_C over positions 0–4); 0.94 cited to the review document | `review.definitions` names both cosines with keys; prose cites `review.i2_matched.H5p.energy.asrun` | verdict, renderer |
| 9 | E1 samples' `correct` field holds the candidate readout; no strict right/wrong pair banked | rename the field in the job (`sample_key`); derive strict pairs offline from per_item + banked prompts into `samples_derived/` | `stagediff_rank.py`, `results/w6/rank-C*/1/out/samples_derived/` |
| — | §15 header sentence ("none after the unblind") was rewritten to admit entry 20 | say so inside entry 20 | §15.20 |
| — | unmined: dose curve saturates (μ_C's cost equals clean accuracy), coordinates 3 and 56 | REVIEW addendum; no GPU | REVIEW_2026-09-05.md |

Order: E3c code → dry-run → launch both cells (GPU first) → offline fixes 3–9 while they run → read E3c → S-13 final label → CK-7 on the changed prose → commit.

Status 01:50Z: all of Phase 5 executed — E3c landed at both hops (`w6/i2mc-H5/1`, `w6/i2mc-H5p/1`, both clean on g6e.2xlarge), S-13 carries the final label (VOID as a trace test with the matched control run), D3–D9 and the header disclosure committed; CK-7 review-3 pass spawned on the final render.

---

## 10. Phase 6 — fourth review (director, 2026-09-06 11:30 CDT)

| D | defect | fix | home |
|---|---|---|---|
| 1 | LIBERO E3c is a measured negative (orthogonal matched controls, twelve intervals excluding 0), filed as VOID | relabel "MEASURED, residual-direction reading refuted"; S-5 stays VOID | verdict, S-13, RESULTS, summary |
| 2, 8 | the DROID caveat rested on the orth family's extra constraint (⊥ μ̂_C), unstated; the orth family's 0.039 / +0.037 not in RESULTS | state every family's constraint; print the orth family beside the PC1 control; **E3d**: μ̂_C-based control with r̂ ⊥ (μ̂_C, δ̄ ⊥ μ_C), per-layer matched, three draws, both hops | probe `--em-base mu`; cells `w6/i2md-H5p/1`, `w6/i2md-H5/1`; verdict, RESULTS |
| 3 | asymmetric clause rule (positive branch by CI, negative by points) | symmetric interval rule on both branches; DROID reads UNDECIDED until E3d | verdict |
| 4 | cells stamp no VOID when one family fails | per-family VOID stamps; verdict merges them | probe, verdict |
| 5 | "matched at every layer" false for band families (deviation up to 0.06) | per-layer deviation banked and printed; sentence corrected | probe, verdict, S-13 |
| 6 | unmatched families' draws coincide | `n_distinct_draws` banked; printed as one draw | probe, verdict |
| 7 | strict E1 pairs "have no artifact" | they exist (`results/w6/rank-C*/1/out/samples_derived/`, 21 files, tracked since 731e621a); now keyed in `review.e1_strict_samples_derived` and named in RESULTS | verdict, RESULTS |
| 9 | printed cosine is the base's | as-run cosine (`cos_perp_band` of the rotated direction) printed | verdict |

Order: code + dry-run → journal expectation (17:53Z) → launch (17:54Z, both on g6e.2xlarge) → verdict/renderer/docs while running → read E3d → final S-13 → CK-7 → commit.

---

## 11. Director's fifth pass (2026-09-06): ten questions — dispositions

| Q | disposition | done / owner |
|---|---|---|
| 1 format vs forgetting | agreed the decisive remaining check: one battery cell per robot checkpoint (and C4) under the child's own prompt template, text-only chat format and with a blank image; never on the roster; ~10 min per cell | optional GPU (user's call) |
| 2 primary readout resolution | agreed; the write-up leads with perplexity (9.9 → 22.7) and entropy (+0.7 / +2.5 nats), next-token accuracy as the confirmation detail | write-up (user) |
| 3 trace arm testable | agreed; line added in R3: blind to the 2 955 added rows by construction since amendment 9; full-vocabulary read-out reported, not adjudicated | done |
| 4 energy as equivalence class; DROID range | agreed; label changed to "not resolvable at this n" (clean 0.21 → ~3 levels); banked as `e3c.resolution` | done |
| 5 LIBERO mechanism in one sentence | added to R3 and the summary | done |
| 6 identical LIBERO head | line added in R2; the added rows were never compared (five-minute cell if wanted) | done; optional check |
| 7 J-lens: models or fits | fit-size sweep flat 16 → 64 (converged); the child's-own-distribution fit is the untested arm | write-up caveat; optional cell |
| 8 hook point across classes | code read: one anatomy table, block output[0] for every class; logit-lens continuity across the class boundary; the last-layer identity was asserted on the stub only | write-up caveat; a five-line assertion in any next cell |
| 9 six hops a family | agreed; design choice of the frozen spec; the hop answer was expected, the mechanism is the contribution | write-up |
| 10 stop polishing, write | adopted: E3 line closed; ledger from the S3 list (54 attempts, in-job 11.6 h); write-up | user |

