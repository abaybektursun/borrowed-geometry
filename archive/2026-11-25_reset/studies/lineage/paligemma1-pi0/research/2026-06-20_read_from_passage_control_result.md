# read-from-passage control — RESULT

**Confirmatory, unblinded once 2026-06-20.** Fills the frozen §11 prediction grid of
`2026-06-20_read_from_passage_control_prereg.md` (tag `rfp-freeze-2026-06-20`, commit `c178f23`).
Decision rules (§6 `reader_verdict`) were frozen in code before any contrast; all baselines recomputed
in-run. Every number below is from the artifact `read_from_passage_control/read_from_passage_control.json`
(run `results/rfp_control`, instance i-0fbd9982b04daaf9c, g6e.8xlarge L40S, torch 2.12.0+cu130, 5551s).

## Verdict

**π0 (own-embed): H_reader-dead — robust across all three splits.** On a 4-way task whose answer is in
the prompt and needs no stored fact, the π0 backbone read as a standalone Gemma-1 text model scores at
the FLOOR (full-split read-from-passage cloze **25.1%**; confirmation 26.0%, CI 23.2–28.8) — and its
read-from-passage − matched-random-ΔW (generic-damage null) contrast straddles zero on **every** split
(full CI [−0.013, 0.044]). π0 is indistinguishable from generic damage of its own magnitude. Base reads
the identical task at **99.55%**. π0 MMLU-recall cloze = **24.16%** (at floor — replicates PCR exactly).

**π0.5 (own-embed): frozen confirmation verdict H_reader-dead, but FRAGILE → the honest reading is
H_partial-reader (weak).** π0.5 read-from-passage cloze is **stable** across splits (discovery 31.9%,
confirmation 30.2%, full 31.1%) and beats the matched-random-ΔW generic-damage null on **all three**
splits (full rfp−null CI [0.048, 0.106]). The frozen rule labels the confirmation half "dead" only
because that half's random-decoder FLOOR is an upward sampling outlier (29.8% vs 24.0% on discovery —
a 5.8 pp swing in a near-chance binomial); on discovery and full the rule returns **H_partial-reader**.
Per the no-post-unblind-rule-swap discipline the frozen confirmation verdict is reported as-is, but the
defensible scientific reading is: **π0.5 retains a weak but reliable sliver of in-context reading
(~31%), still ~69 pp below base's 99.55%.**

**Both policies floor MMLU recall AND read-from-passage; reading and recall co-vary (die together).**
Across π0→π0.5 both axes move in the same direction (read-from-passage 25.1%→31.1%; MMLU 24.2%→26.5%).
There is **no knowledge-specific dissociation**: it is not the case that the fact died while the reader
survived. The pre-registered H_reader-intact ("knowing and reading are separable; one died with the
other intact") is **falsified**.

## What this does to the PCR headline

PCR (`pcr-freeze-2026-06-19`) concluded `H_genuine-deletion`: free-standing knowledge is *genuinely
deleted* by the deployed π0/π0.5 policy. That was asserted on a readout (own-embed Gemma-1 text shell,
cloze + MCQ) that **presupposes the backbone can read text**. This control runs the same readout on a
task needing only reading, and the backbone **floors that too** (π0 at the floor; π0.5 a sliver above).
Therefore PCR's MMLU floor is **not specifically "the knowledge is erased."** The deployed policy
backbone, read as a standalone text model, has lost essentially all free-standing text faculty —
recall **and** reading. The "knowledge dies on the way to the robot" framing, *as distinct from generic
loss of standalone-text ability*, is **retracted / heavily qualified.** The honest claim is narrower:

> By the time Gemma-1 ships as a π0/π0.5 policy, its backbone retains **no measurable free-standing text
> ability of any kind (recall or in-context reading)** when read through the own-embed Gemma-1 text
> shell — and this is indistinguishable from generic weight damage of the same magnitude. π0 is flat at
> the reader floor; π0.5 keeps a faint residual of both reading and recall.

## §11 prediction grid (filled at unblind)

Read-from-passage = 4-way cloze, answer-in-prompt, no stored fact; full split unless noted. FLOOR =
random-decoder; null = matched-random-ΔW (generic damage). All recomputed in-run, freeze `c178f23`.

| model (own-embed) | MMLU-recall cloze | read-from-passage cloze | rfp vs [FLOOR, CEILING] | rfp − FLOOR CI (full) | rfp − null CI (full) | verdict |
|---|---|---|---|---|---|---|
| base gemma-2b (CEILING) | 41.80% | **99.55%** | = CEILING | — | — | reads (ceiling) |
| random-decoder (FLOOR) | 24.60% | 26.90% | = FLOOR | — | — | — |
| matched-random-ΔW (null) | — | 23.45% | ≈ FLOOR | — | — | generic damage |
| base, NO-PASSAGE (leakage) | — | **24.85%** | ≈ FLOOR | — | — | needs reading ✓ |
| **π0** | **24.16%** | **25.10%** | at FLOOR | [−0.046, 0.011] | [−0.013, 0.044] | **H_reader-dead** (all splits) |
| **π0.5** | **26.46%** | **31.05%** | just above FLOOR | [0.011, 0.076] | [0.048, 0.106] | conf **H_reader-dead** / disc+full **H_partial-reader** (honest: weak partial) |

## Controls (all valid)

| control | result | reading |
|---|---|---|
| dynamic range | CEILING 99.55% vs FLOOR 26.90%, span 0.727 (CI 0.707–0.747) | full power to detect a live reader |
| no-passage leakage | base without passage 24.85% ≈ FLOOR (leaks=False) | the task needs reading, not priors |
| label-shuffle | CEILING shuffled 24.50% ≈ chance | cloze axis tracks answer content |
| own-vs-base-embed | π0 own 25.10% ≈ base-embed 24.35%; π0.5 own 31.05% ≈ base-embed 31.90% (artifact=False) | the floor is NOT an own-embed interface artifact |
| MMLU replication | π0 24.16% (= PCR `pcr-freeze-2026-06-19`) | the readout reproduces PCR's deletion |

## Critic fold (critic-before-belief)

An independent adversarial audit (verdict **SUPPORTED-WITH-QUALIFICATION**) recomputed `reader_verdict`
by hand from the JSON (all booleans/verdict strings internally consistent), confirmed the controls, and
flagged the **mandatory caveat**, folded above:

> The π0.5 "H_reader-dead" confirmation verdict is fragile and is **not** the honest call — it flips to
> H_partial-reader on discovery and full, the flip is driven by a 5.8 pp sampling fluctuation in the
> per-split random-decoder FLOOR (not by π0.5, stable ≈0.31), and π0.5 beats the generic-damage null on
> both halves. The robust claim is **π0-only at the reader floor; π0.5 a weak partial reader.** F3
> visualizes this. Figures were regenerated post-critic (honest F1 title via the full-split null test;
> corrected F2 caption; new F3 split-sensitivity panel).

The critic also noted the MCQ-letter axis has weak dynamic range (CEILING 42.05%) — the verdict is
**cloze-only**; do not lean on the letter axis.

## Scope limit (load-bearing — do not over-read)

The readout reads the backbone **decoder in a base Gemma-1 text shell**. PCR's matched-random-ΔW also
floored everything. So this result **cannot** distinguish "the backbone's text faculty is genuinely
gone" from "the text-shell readout is out-of-distribution for a policy backbone and floors anything."
The most it licenses: *under the own-embed Gemma-1 text-shell readout, π0 is indistinguishable from a
dead reader (and from generic damage); π0.5 is weakly above generic damage.* It does **not** license a
frame-independent claim about the policy's native multimodal+action forward. Crucially, **this same
scope limit applies to PCR's original deletion claim** — PCR's MMLU floor and this read-from-passage
floor live in the **same shell** — so the dead-reader confound is a genuine confound for PCR's headline,
and the retraction is valid *within PCR's own instrument*.

## Pre-unblind prediction outcome (anti-HARKing)

The journal logged, before the contrast: H_reader-dead/INDETERMINATE ~0.70 for π0 (leaning π0 does not
beat the generic-damage null), and a QUALIFIED/RETRACTED PCR headline. **Both landed.** I had entered
the study expecting H_reader-intact; the smoke moved me off it and the full run confirmed the reversal.

## Mission assessment (honest)

This is a **guardrail / diagnostic** result: it corrects a prior over-claim (PCR's knowledge-specific
framing) and falsifies the "separable, one-died" story. Per `memory/project_success_criteria.md`
(predictive ∧ novel ∧ practical), a diagnostic-only finding does **not** by itself clear the mission
bar — and this does not. Its value is epistemic hygiene: the loudest claim in the lineage was protected
from a confound that would otherwise have propagated. The open, mission-central question it sharpens:
**is the standalone-text faculty genuinely destroyed, or merely unreadable through the text shell?** —
answerable only by a readout that does not extract the backbone into a text shell (e.g. probing the
policy's native forward).

## Provenance

- Result JSON: `read_from_passage_control/read_from_passage_control.json` · banks
  `…_banks.json` · items `…_items.json` (synth content_sha1 `bc8744f5eec2`, n=2000).
- Figures: `read_from_passage_control/figures/{F1_reader_ladder, F2_dissociation, F3_split_sensitivity}.{png,pdf}`
  + `figures_registry.json`. Freeze `c178f23`.
- Code: `infra/pg/read_from_passage.py`, `infra/aws_pg/jobs/{read_from_passage_control,rfp_dryrun,rfp_figures}.py`.
