# PLENUM — execution journal

Live from day one (`feedback_dispositional_journals`), appended at every milestone, never in batch.
Spec: `2026-07-28_plenum_program_spec.md`. Branch `science/plenum`, worktree
`../ntm-frozen-gemma-plenum`.

---

## 2026-07-28 — Arm 0 complete: the map is a data structure

`infra/pg/plenum_map.py` + `scripts/plenum_map_render.py` + the frozen impossible enumeration.

**1054 cells** = 34 unit rows × 31 probes. Frozen dispositions, written BEFORE measurement:
99 structurally impossible, 218 rule-selected-out (§3.4), **737 expected**. `pending=0` is now a
mechanical predicate over that structure, not a judgment in prose.

Two properties the renderer enforces rather than trusting discipline to:
- a MAP cell is verdict + scope + pointer, and a verdict containing a **digit raises** — the
  mechanical form of the no-snapshot rule;
- a `VOID` record without a named gate is **pending**, not terminal.

## 2026-07-28 — G0 offline gate: two defects in my own instrument

16 pure-logic checks pass. Two were found by the gate and fixed pre-freeze — recorded because a
caught error is a win of the process, not an embarrassment to smooth over.

**(1) `G_identity` could not fail.** Written as the bare inequality `same_seed_cos >
cross_stream_cos`, it PASSES on `same=0.45 / cross=0.44` — a 0.01 margin of pure sampling noise.
That is exactly the shape `feedback_one_sided_thresholds` names. The gate now requires
DISCRIMINATION (margin ≥ 0.15) **and** SELF-CONSISTENCY (seeds agree with themselves ≥ 0.50), each
able to fail on its own, and the G0 check now asserts both failure modes fire.

**(2) The law's LOO had to drop a UNIT, not a row.** `savb.loo_r2` leaves out one row, which would
let a unit's other five faculties predict its sixth — the model would score by memorising the unit
mean, which is the claim under test. `loo_r2_grouped` drops the unit's whole block. On a synthetic
grid built from pure unit effects it is strictly more conservative (R² **−0.13** vs row-LOO
**+0.02**), which is the check that the grouping does something.

The law instrument is gated in BOTH directions: it recovers a planted membership effect
(ΔLOO 0.87, p_perm 0.002, CI excludes 0) and does **not** fire on a null membership predictor
(p 0.80) or on pure noise (p 0.68).

## 2026-07-28 — data-stage gate on pg CPU (exit=0)

Real datasets + the real processor, everything except the model forward.
- Forced choice builds valid sets on all four mm tasks. RefCOCO's "already correct" test is
  geometric, not textual: a distractor box with IoU > 0.3 against gold is rejected and redrawn,
  below the task scorer's own 0.5 threshold, or chance would not be the floor.
- Candidate tokenization holds ONE `[prompt | continuation]` framing across all 4 candidates on 32
  items × 4 tasks — the assertion `score_item` would otherwise raise on mid-GPU-run.
- Roster re-derived from HF is exactly the frozen 24, both MDE units present.

## 2026-07-28 — freeze: ledger, roster, recipes

- **ledger** (§13 mechanized as importable symbols) caught my own error before any launch:
  `grain_bsf` exports `BlockTopKSAE` / `train_block_sae`, not the `BlockSparseFeaturizer` I had
  written. This is why the ledger is executable rather than an `ls`.
- **recipes**: all 24 cards cite-verified claim-level. The check is real, not a rubber stamp —
  **23 distinct evidence lines over 24 units** (the two A-OKVQA variants correctly share one), each
  naming the actual fine-tuning dataset with its citation URL.

## 2026-07-28 — pre-freeze amendment: H_similarity could not fail either

Inspecting the sealed predictions BEFORE any grid job: the frozen similarity values are compressed
into **[0.895, 1.000]** (mean-pooled gemma-2b embeddings are anisotropic), so the absolute rule
`retained iff similarity ≥ 0.5` labelled **168/168 cells `retained`**. A hypothesis whose prediction
is constant cannot lose.

The *ordering* is informative — `ft-vqav2` peaks on vqa (0.986), `ft-refcoco-seg` peaks on
grounding (0.986) — so the fix keeps the predictor and replaces the threshold with a **within-unit
rank**: H_similarity predicts `retained` for the top-k faculties by similarity, k = the number of
law-faculties in that unit's recipe. H_recipe and H_similarity now predict the SAME NUMBER of
retained cells per unit and differ only in WHICH, so the contest is graded-similarity vs
binary-membership at matched sparsity, with no base-rate advantage to either.

The REGRESSION predictor is untouched: the law fit standardizes similarity per LOO fold, so the
narrow range costs it nothing and ΔLOO(similarity) remains a real test.

---

## 2026-07-28 — MDE prediction, sealed BEFORE the 2×2 is unblinded

§9 step 5. The MDE is `{ft-vqav2, ft-refcoco-seg} × {VQAv2, RefCOCO}` forced-choice, with `pg1` as
CEILING and `matched_dw` as FLOOR, n=1500, choice-seed 20260728.

**Registered prediction (mine, before seeing any cell): `anti_diagonal` — H_recipe.**
`ft-vqav2` retains VQA and drops grounding; `ft-refcoco-seg` retains grounding and drops VQA.

What each rival predicts on the same 2×2, mechanically (`plenum_core.mde_pattern`):
| hypothesis | pattern | what I would see |
|---|---|---|
| H_recipe | `anti_diagonal` | d1·d2 < 0 — the within-unit splits point opposite ways |
| H_fragility | `same_order` | d1·d2 > 0 — both units rank the two faculties identically |
| H_magnitude | `uniform` | \|d1\|,\|d2\| < 0.15 — no within-unit split at all |
| none | `unpatterned` | a legal, reportable outcome (§6: all four can lose) |

**P1 rides this job for free.** LACUNA banked `pg1 | vqav2 | forced-choice | real = 0.7747`
(n=1500, same choice-seed). My generalized `choices_for_task` must reproduce that number on the
VQAv2 path, or the generalization changed the instrument. Banked floor `matched_dw = 0.2220` sits
BELOW chance 0.25, so the floor bites and the N1 gap (≈0.553) clears POWER_MIN_GAP (0.15) with room.

*Result appended below when the job lands — whatever lands.*

## 2026-07-28 — MDE run 1: P1 passes exactly, then the instrument breaks on RefCOCO

**P1 landed, digit-for-digit.** My generalized `choices_for_task` reproduced the LACUNA banked
forced-choice read on the VQAv2 path: `pg1 | vqav2 | real = 0.7747` against the banked **0.7747**,
and `gray = 0.7107` against the banked **0.7107**. The ppl anchor came back
**22.42582860877315** against the 22.42583 reference. Generalizing the readout from one task to
four did not change the instrument on the task where both can be compared.

**Then the job crashed on the third cell** — `pg1 | refcoco | real` — with
`AssertionError: prompt not [shared|sep]: lcp=261 lcs=0`.

Root cause, read off the source rather than guessed: two of the four battery prompts **already end
in a newline** — `REFCOCO_PREFIX_FMT = "detect {expr}\n"` and `COCO_PREFIX = "caption en\n"` —
while PaliGemma's processor appends its own trailing `\n`. In the prompt-only encoding those two
newlines are adjacent and tokenize as one unit; in the prompt+candidate encoding the candidate
separates them, so they do not. The shared SUFFIX that `score_item`'s framing assertion requires
therefore vanishes (`lcs=0`). VQAv2 and TextVQA prefixes carry no trailing newline, which is
exactly why VQAv2 sailed through and RefCOCO did not.

**Why the offline gate missed it — the more useful half of this entry.** The G0 data check
tokenized TEXT ONLY (`tok(prompt)`), which is not the path `score_item` takes. The real path is
`proc(text=…, images=…)`, which prepends 256 image tokens plus BOS and appends the newline. A
text-only check cannot see a newline-merge that only happens in the processor's own framing, so the
gate passed a construction the real processor rejects: **the gate was measuring the wrong object.**
It now drives the actual processor with a real image and fails on the control plane for the same
reason the GPU job would.

**Fix:** `plenum_core.fc_prompt` strips the prompt's own trailing newline. This is a
readout-format choice, applied identically to every unit including the CEILING and the FLOOR, so S
is computed inside one consistent frame — and it is a **no-op for VQAv2**, which means P1 remains a
valid check of the generalization rather than being redefined by the fix.

Two consistency bugs fell out of the same fix and were repaired with it: the Arm-4 donor capture
and the Arm-2 activation capture had to move to the same prompt form as the scored forward, or the
donor residuals would have been captured on a token sequence one position off from the one they are
written back into — a silently shifted transplant rather than a loud failure.

## 2026-07-28 — which ΔW the FLOOR is matched to, and which way it biases

`matched_dw` is LACUNA's R6, and LACUNA's AMENDMENT-1 pinned it to the **PG1→π0 LM ΔW** — the VLA
hop — because LACUNA only ever scored policy rows against it. PLENUM scores 24 *fine-tunes* against
the same floor, and an FT's ΔW is far smaller than the VLA hop's. Scoring a small perturbation
against a floor calibrated to a large one is not neutral, so the direction has to be named before
the grid is read rather than discovered afterwards.

**Direction of the bias:** a floor calibrated to a *larger* perturbation sits *lower* than a
properly matched one, which inflates S = (score − FLOOR)/(CEILING − FLOOR). Inflated S pushes cells
toward `retained`. H_recipe predicts `consumed` for **134 of 168** cells and `retained` for only 34
— so the frozen floor biases **against** the program's registered primary hypothesis. That is the
conservative direction for the claim I would most like to make, and the uncomfortable direction for
any "the recipe explains everything" reading.

This is disclosed, not corrected away: the frozen floor stays primary for continuity with LACUNA's
banked rows. A per-unit matched floor (matched to each unit's OWN ΔW) is the more faithful reading
of the word "matched" in the estimand, and is run as a **disclosed sensitivity check** on a subset
spanning the ‖ΔW‖ range if budget allows — with the subset named, not silently chosen.

If the grid comes back with nearly every FT cell at `retained`, that is the signature of the floor
being too low rather than of universal preservation, and it will be reported as an instrument
limit — not as a finding.

## 2026-07-28 — the fix that was worse than the bug

`fc_prompt` v1 (strip the prompt's trailing newline) made the RefCOCO framing assertion pass. It
also made the readout meaningless: **`PG1 | refcoco | real = 0.2593`** against a chance floor of
**0.25**, and `gray = 0.2467`. PG1 localizes well; a ceiling at chance is not a fact about PG1, it
is a fact about the instrument. That newline is PaliGemma's prompt/answer separator, so stripping
it asks the model to continue `detect the man <loc…>` in a format it has never seen.

This is the more dangerous failure mode of the two. The crash announced itself in 226 seconds. The
"fix" would have produced a full grid of numbers, every RefCOCO cell at chance, and a tidy story —
*grounding is uniformly consumed by every fine-tune* — that was entirely an artifact. It would have
been consistent with H_fragility (grounding fragile everywhere) and would have looked like a
finding.

**What made it visible:** the CEILING row. `pg1` is in the grid precisely so that the top of the
band is measured rather than assumed, and a ceiling sitting on the floor is a signal no amount of
downstream statistics could have produced on its own. That is the argument for keeping band rows in
the map even though their S is definitional.

**The real fix** is in the continuation extraction, not the prompt. `score_item_fc` takes
`cont = full[lcp : −trailing]`, which is *exactly* what `score_item` computes whenever its `lcs`
equals `trailing` — so VQAv2 and TextVQA agree token-for-token and **P1 keeps checking the code
actually in use**. It simply never requires a shared SUFFIX, which is what the merged newlines
destroyed. Prompts stay native for all four tasks. For a newline-terminated prompt the continuation
now legitimately begins with the separator token; that token follows an identical prefix in all four
candidates, so it adds the same constant to each sum and cannot move the argmax.

A G0 data check now proves the equivalence on real processor output and asserts that BOTH regimes
actually occur — the agreement path and the newline-collision path. A check that covered only the
first would have blessed v1.

## 2026-07-28 — Arm 3: a pivot that fired for the wrong reason

The U3c feasibility gate returned `VOID / cotrain_loader_infeasible`. It was wrong. My code did
`getattr(CL.get_backbone(policy), "paligemma", None)`, but `get_backbone` returns a **3-tuple**
`(module, layers, d)` whose module is the `language_model` deep inside — so the attribute lookup
could only ever be `None`.

Worth stating plainly: this would have recorded "recipe-causality UNTESTED" as a **terminal state**
on the map, on the strength of my misreading a return type. A pre-registered pivot is supposed to
absorb a genuine infeasibility; used carelessly it is a way to mark a cell done without measuring
it, which is exactly how a "completed map" becomes dishonest. The gate now navigates to
`model.paligemma_with_expert.paligemma` explicitly and asserts that path against the house
`BACKBONE_PATH`, so a future refactor fails loud instead of silently voiding an arm.

Also corrected: `CL.load_policy` hardcodes `PI05Policy`, but U3/U3c are PI0-architecture
checkpoints; the loader now instantiates the class the checkpoint's own `config.json` names.

## 2026-07-28 — the forced-choice readout has no power on grounding (N1 fires)

With the **native** prompt restored and the framing handled in the continuation extraction, PG1's
RefCOCO forced-choice still comes back at **0.261** (n=1500) against a chance floor of **0.25**.
The first run's 0.2593 was therefore not the newline artifact alone — the construction itself does
not discriminate on this faculty.

This is a real, reportable property of the instrument, and it is what the **N1 power gate** exists
to catch (§5: "floor ≈ ceiling → power VOID"). PG1 localizes well under generation; a CEILING
sitting on its own FLOOR is a statement about the readout, not about PG1. Ranking four 4-token
`<loc>` strings by length-normalised logprob asks a different question than emitting a box, and the
answer is that it carries no signal here.

**What it costs and what it does not.** The §3.1 MDE was frozen as `{ft-vqav2, ft-refcoco-seg} ×
{VQAv2, RefCOCO}` on forced choice. Grounding's forced-choice column is now VOID, so the 2×2 cannot
run on that readout. It is *not* a dead end, for a reason that was built in rather than improvised:
the map carries `behavior/{faculty}/forced_choice` and `behavior/{faculty}/generation` as
**separate probes**, and §2.1 keeps generation as the reported-beside readout. The MDE therefore
re-runs on generation, where both faculties have range — LACUNA measured real RefCOCO IoU and real
VQAv2 soft-accuracy for PG1 — and the readout stays *uniform within the 2×2*, which is the property
the comparison actually needs.

Two things I am NOT doing, and why:
- **not** swapping in a different faculty pair to rescue the anti-diagonal. Choosing which cells to
  measure after seeing that one has no power is how a design becomes a story.
- **not** quietly reporting the grounding forced-choice cells as `consumed`. Every unit is at chance
  there, so `consumed` would be true of the CEILING too — the label would be an artifact of a dead
  readout, and it is recorded as `VOID / N1_power_gate` instead.

The forced-choice cells for VQAv2 remain the primary readout for that faculty (P1 reproduces the
banked read exactly there), so this VOID is faculty-scoped, not program-wide.

## 2026-07-28 — the grounding forced-choice floor OUTRANKS its ceiling

Completing the RefCOCO band at n=1500: `pg1 = 0.2613` (CEILING), `matched_dw = 0.2693` (FLOOR),
chance 0.25 — the floor's POINT estimate is above the ceiling's.

**Correction to a claim I made when this first landed.** I wrote that `power_gate` flags this
`inverted`. Running the gate on the real banks, it does not: `inverted` is defined as
`hi95 < 0`, and the measured gap is **−0.0080 with CI [−0.0393, +0.0240]**, which straddles zero.
The gate's actual verdict is `passes=False, inverted=False` — "under-powered: no confirmatory
weight for this task". The precise statement is therefore *the gap is indistinguishable from zero*,
not *the floor beats the ceiling*. Same consequence for the program (the faculty is VOID on this
readout), weaker and more accurate as a claim.

The readout is not merely weak on grounding, it carries no signal: a Frobenius-matched random
perturbation of PG1's LM ranks `<loc>` strings indistinguishably from PG1 itself, because neither
is ranking them on anything.

Two things this settles that a one-sided threshold would not have:
- the gate has a ceiling as well as a floor, so "the null is too weak" and "the instrument is
  inverted" are distinguishable outcomes rather than one undifferentiated failure;
- it is now impossible to report grounding as `consumed` for the fine-tunes. Whatever the FTs score
  there, PG1 scores it too.

The VQAv2 band on the same run is healthy and reproduces the banked read exactly
(`pg1 0.7747 / 0.7107`), so the VOID is faculty-scoped, not a program-wide instrument failure. That
contrast — one faculty's band alive, another's inverted, measured in the same job on the same
shell — is the argument for having built the grid as one instrument fanned out rather than as four
task-specific evaluations.

## 2026-07-28 — generation has power exactly where forced choice was inverted

The routing decision was made on a principle (the map carries both readouts as separate probes);
it is now checked against data. Same shell, same items, same job structure, both bands measured:

| readout · RefCOCO | PG1 (CEILING) | matched-ΔW (FLOOR) | gap | N1 |
|---|---|---|---|---|
| forced choice | 0.2613 | 0.2693 | **−0.008** [−0.039, +0.024] | under-powered |
| generation | 0.2600 | 0.0000 | **+0.26** | passes |

*Source: `results/plenum_mde3` and `results/plenum_mde_gen`, n=1500.*

Under generation the floor is **exactly 0.0** — a Frobenius-matched random perturbation of PG1's LM
emits nothing that decodes to a box at IoU ≥ 0.5 — and PG1's gray-image score is **0.029** against
0.26 real, so Δ_perception ≈ 0.23 and image information demonstrably flows. That is the discriminator
LACUNA could not get from a readout floored at exactly 0 for both conditions, and here it is alive
on the faculty whose forced-choice band was noise.

So the two readouts are not interchangeable and neither dominates: forced choice has the real
chance floor that generation lacks on VQA-like faculties, and generation has range on grounding
where the ranking construction has none. Routing per faculty is the honest resolution, and it is
mechanical — the aggregator picks whichever band passes N1, not whichever gives a nicer answer.

## 2026-07-28 — two API-contract errors, both caught by assertions

Both would have produced plausible numbers if the assertions had been softer.

**`lm_head` in the FT install.** My hybrid-guard demanded that every shell tensor be explicitly
overwritten by the fine-tune's own weights, and failed the whole grid on `ft-refcoco-seg` with
"1 shell tensor kept PG1 values (`lm_head.weight`)". The guard was right to look and wrong to
demand a write: PaliGemma **ties** the head to `embed_tokens`, so a tied checkpoint ships no
separate head tensor — which is exactly why `lacuna_shell.build_row_policy` already listed it in
`allow_missing`. The exception is now discharged by **proof rather than assumption**: after
`tie_weights()` the head must share storage with the embedding just written, and that embedding
must equal the fine-tune's own table. A silently-failed tie leaves PG1's values in the head, which
is precisely the hybrid the guard exists to catch — so the check got stronger, not weaker.

**`build_loader` returns a 3-tuple** `(loader, n_episodes, filtered)`, not a bare DataLoader. The
U3c gate now also asserts `filtered is False`, because the §2.3 re-scope requires the COMBINED
training population and a silently suite-filtered loader would violate it without any visible
symptom.

## 2026-07-28 — first real grid shard: two more of my own guards misfiring

`plenum_gen_a` (band rows + 6 fine-tunes, generation readout, frozen density) and `plenum_mde4`
both failed, for different reasons, neither of them a fact about the models.

**`pycocoevalcap` is not in the env AMI.** The generation readout scores COCO captions with CIDEr;
`lacuna_ladder` calls `install_pg()` at startup for precisely this reason and I omitted it. Added,
gated on the readout so the forced-choice path does not pay for an install it never uses.

**The tie proof compared in the wrong dtype.** The value-equality half of the `lm_head` guard —
added one commit earlier to make the tie exception a proof rather than an assumption — cast the
shell's **bf16** embedding back to the checkpoint's dtype and demanded bit-equality. `install_canon`
casts on write because the shell is bf16, so that round-trip loses precision and the assertion
failed on a *correct* install. Casting the fine-tune's table forward instead is exact: it is
precisely what was written.

Worth noting against a temptation: the cheap response to a guard that fires on correct input is to
delete the guard. Both times here the right response was to fix the guard's *frame* — the allowed
exception (`lm_head` is tied, so it ships no tensor) and the comparison dtype (compare where the
write happened) — and keep the check. A guard that has misfired once is not thereby shown to be
worthless; it is shown to have been stated in the wrong units.

## 2026-07-28 — U3c: the VL head IS reachable, so the pivot must not fire

Dry-run 3, with the navigation corrected, resolves the question the pivot was written for:

```
paligemma_type : PaliGemmaForConditionalGenerationWithPiGemma
accepts labels : True          backbone_layers : 18
```

The policy's PaliGemma half is reachable and its forward takes `labels`, so a VL supervision stream
has a head to attach to. **The `cotrain_loader_infeasible` pivot is therefore not available** — the
recipe-causality cell cannot be closed as VOID-feasibility, because feasibility is now measured
rather than assumed.

The run still failed, and on the OTHER leg: `KeyError: 'observation.language.tokens'` inside the
ACTION loss. lerobot's own trainer feeds batches through the checkpoint's processor pipeline
(`policy_preprocessor.json`) which tokenizes the instruction; my custom loop went straight from the
DataLoader to `policy.forward`. That is a gap in my harness, not a property of the system.

This is the second time in this program that a pre-registered pivot nearly absorbed one of my own
bugs (the first: `get_backbone` returning a 3-tuple). The pattern is worth stating because it is
the specific way a "completed map" goes wrong: a pivot exists to convert a genuine dead end into a
terminal state, and every time it fires for a fixable reason, the map gains a cell that looks
adjudicated and is not. **A pivot must be the last explanation considered, never the first.**

The next run applies the checkpoint's processor and banks which processor entry points the installed
lerobot actually exposes, so the following iteration is chosen from evidence instead of guessed.

## 2026-07-28 — the MDE: my prediction hit, and the result does not survive the second readout

The 2×2 landed on generation as a **perfect anti-diagonal**, matching the prediction I journalled
before unblinding (`anti_diagonal`, H_recipe; d1 = +1.0, d2 = −1.0):

| | VQAv2 | RefCOCO |
|---|---|---|
| `ft-vqav2` | 0.9313 retained *(exceeds ceiling)* | 0.0000 consumed |
| `ft-refcoco-seg` | 0.0000 consumed | 0.9067 retained *(exceeds ceiling)* |

Both bands healthy (N1 gaps +0.54 and +0.26). H_fragility predicted the same faculty ordering in
both units and is contradicted; H_magnitude predicted no within-unit split and is contradicted. On
this readout, three of the four hypotheses lose and mine wins.

**Which is exactly why it gets checked harder rather than banked.** The house rule is that an
elegant result is a reason for more scrutiny, not less — the rank-≈10² "storage constant" and the
"point of no return" were both elegant and both wrong. The check available here is the second
readout, and it disagrees:

| unit · faculty | generation | forced choice |
|---|---|---|
| `ft-refcoco-seg` · vqa | 0.0000 → **consumed** | 0.5600, S=0.612 → **retained** |

**The same cell gets opposite labels.** Asked a VQA question, `ft-refcoco-seg` emits `<loc>` tokens
and scores exactly 0 on string match. Asked to *rank* the same four candidate answers, it picks the
right one 56% of the time — against a 25% chance floor and PG1's 77%. The VQA capability is
substantially present; what the fine-tune changed is what the model *emits*.

So the generation anti-diagonal is, at least in large part, **output-format specialization rather
than capability destruction**, and `consumed` on that readout means "no longer produces this
format", not "no longer able". Every off-diagonal 0.0000 in the table above is a format score.

**Verdict: the MDE is NOT adjudicated, and H_recipe is not supported by it.** The readout frozen as
PRIMARY (forced choice, chosen precisely because generation's null band is zero-width) cannot
supply the grounding column at all — N1 VOIDs it — so the one 2×2 I can complete is the one whose
labels I now have direct evidence to distrust. Reporting "H_recipe supported" here would mean
quoting the readout that agrees with me while holding a measurement that contradicts it on the only
cell where both readouts have power.

This is LACUNA's own lesson landing again in a new place: *the two readouts disagree, so the
capability reading is not supported*. It also retroactively justifies keeping both readouts as
separate probes in the map instead of picking one — had the map carried a single behavioural
probe per faculty, this contradiction would have been invisible and the anti-diagonal would have
been written up.

**What would actually settle it** (not run, named so it is not quietly dropped): a forced-choice
construction for grounding with real power — candidate boxes the model must *rank* rather than
emit. The failed ranking construction here used 4 loc-strings; the reason it carries no signal is
itself unexplained and is the open instrument question.

## 2026-07-28 — census complete (24/24): the spectral band is UNFAILABLE, and is withdrawn

The weight/geometry census finished over the whole roster. Two results.

**1. N2 fires. The "low-rank ΔW" band must be withdrawn.** Over all **3024** LM matrices
(24 units × 126):

| | below the Frobenius-matched Gaussian band |
|---|---|
| ΔW (the update) | 3024 / 3024 — **100.0%** |
| **BASE matrix (PG1 itself)** | 2928 / 3024 — **96.8%** |

Nearly every *base* matrix is also below the band. So "the update is below the random band" is not
a fact about fine-tuning; it is a fact about trained matrices, which are spectrally concentrated
while a Gaussian of the same shape is not. §5 N2 pre-registered exactly this response — *"a band the
BASE matrices also fail is withdrawn, census only"* — so the band is withdrawn and no low-rank
claim is made from it.

This is the LACUNA 2c lesson reproducing at 24× the scale (there: 123/126 base matrices below the
band, on one unit). It is worth stating that this is the *pre-registered* outcome working: the
control was mandatory precisely because the band had already fooled this program once, and it
would have fooled it again — a 100% hit rate on the update is exactly the kind of clean number that
reads as a finding.

**2. Correction to a number I reported earlier.** From the partial census (9 units) I said the
‖ΔW‖ predictor spans **5.7×**. Over the complete roster it spans **77.8×** — from `ft-rsvqa-lr`
at 0.00208 to `ft-scicap` at 0.16182 (median 0.00732). The earlier figure was a partial-data
artifact and the full range is an order of magnitude wider. The predictor is therefore a genuinely
strong competitor for the law fit, which makes ΔLOO(membership | ‖ΔW‖) a harder test than the
partial number suggested — the right direction for the claim to be tested against.

Note also that the two MDE units sit far apart on this axis (`ft-refcoco-seg` 0.0745,
`ft-vqav2` 0.0351, a 2.1× gap), so the MDE's within-unit split is not confounded with equal update
magnitude — but it is also not a matched pair, and any reading of that 2×2 has to carry that.

## 2026-07-28 — first complete grid shard (gen_b, 48/48): the roster is not an anti-diagonal

Six fine-tunes × 4 tasks, generation readout, real-image condition (`results/plenum_gen_b`):

| unit | vqav2 | textvqa | refcoco | coco |
|---|---|---|---|---|
| ft-gqa | 0.6562 | 0.2829 | 0.2349 | 0.4023 |
| ft-infovqa | 0.6403 | 0.6227 | 0.2587 | 0.2573 |
| ft-nlvr2 | 0.0734 | 0.0283 | 0.2805 | 0.2483 |
| ft-ocrvqa | 0.5923 | 0.4772 | 0.2405 | 0.2033 |
| ft-okvqa | 0.6691 | 0.5613 | 0.2516 | 0.3156 |
| **ft-refcoco-seg** | **0.0000** | **0.0000** | **0.9084** | **0.0000** |

PRELIMINARY — no band rows in this shard (FLOOR and CEILING live in shard A), so these are raw
scores, not S, and no label is computed from them yet. Recorded now because the shape is already
informative and I would rather register it before the rest lands than after.

**Most of the roster keeps broad multi-faculty competence.** `ft-okvqa`, `ft-gqa`, `ft-infovqa` and
`ft-ocrvqa` all sit in the 0.59–0.67 range on VQAv2 and hold non-trivial TextVQA, while their
grounding sits at 0.23–0.26 — around PG1's own 0.2613. A strict H_recipe reading predicts each
fine-tune retains its own faculty and loses the others; that is not what five of these six units do.

**The collapse is concentrated in the format-specialists.** `ft-refcoco-seg` is 0.0000 on three of
four tasks, and `ft-nlvr2` — trained to emit true/false over image *pairs* — reads 0.073 / 0.028 on
the two string-matched VQA tasks while holding grounding and caption near the others. Both are
consistent with the readout finding already established: what changes most is the **output format**,
and generation scores it.

So the MDE's clean anti-diagonal now looks like the behaviour of an extreme pair rather than the
roster's rule — which is precisely the risk of adjudicating a law on two hand-picked units, and the
reason the spec fans the same instrument over all 26. Whether that impression survives S-scaling
against the real band, and whether forced choice narrows the gap for the specialists the way it did
for `ft-refcoco-seg` on VQA (0.0000 → 0.5600), are both open and measured, not argued.

## 2026-07-28 — shard C (48/48): an H_magnitude-shaped signal, registered before the law fit

| unit | vqav2 | textvqa | refcoco | coco | ‖ΔW‖_LM |
|---|---|---|---|---|---|
| ft-rsvqa-hr | 0.4147 | 0.0844 | 0.2663 | 0.1644 | 0.00479 |
| ft-rsvqa-lr | 0.5250 | 0.1976 | 0.2461 | 0.2346 | **0.00208** (roster min) |
| **ft-scicap** | **0.1503** | **0.0942** | **0.0000** | **0.0274** | **0.16182** (roster max) |
| ft-science-qa | 0.5836 | 0.2108 | 0.2587 | 0.2629 | 0.00509 |
| ft-screen2words | 0.5761 | 0.3060 | 0.0000 | 0.3281 | 0.01046 |
| ft-stvqa | 0.5979 | **0.6752** | 0.2739 | 0.3014 | 0.00815 |

Registering an observation that runs AGAINST my own registered hypothesis, before the fit that will
adjudicate it: **the two largest-‖ΔW‖ units on the roster are the two most broadly degraded.**
`ft-scicap` (‖ΔW‖ 0.16182, the maximum, 78× the minimum) is the worst unit seen so far on every
faculty including its own; `ft-refcoco-seg` (0.07449, the runner-up) is 0.0000 on three of four.
Meanwhile `ft-rsvqa-lr` at the roster minimum retains 0.525 VQA.

That is the shape **H_magnitude** predicts — survival monotone in update size, faculty-independent —
and it is not what H_recipe predicts. It is also exactly the confound the law fit exists to resolve,
because the two readings are entangled here: `ft-scicap` and `ft-refcoco-seg` are also the most
format-shifting recipes (figure-captioning and segmentation), so a generation readout will punish
them twice over. ΔLOO(membership | ‖ΔW‖, similarity) is the pre-registered instrument for exactly
this separation and it has not been run.

Two consistency notes in the other direction, so the anecdote is not one-sided: `ft-stvqa` posts
the highest TextVQA on the roster so far (0.6752) and scene-text VQA *is* its recipe; `ft-science-qa`
and the two `rsvqa` units hold VQA at 0.41–0.58 with small updates. Recipe-consistent and
magnitude-consistent evidence are both present in the same six units, which is why neither is
claimed here.

Recorded now rather than after the fit, so that "I expected H_recipe and the data leaned
H_magnitude" is on the record with a timestamp before the number that decides it.

## 2026-07-28 — 18 fine-tunes: the H_magnitude signal is directionally stable but extreme-driven

Three generation shards complete (b, c, d) = **18 of 24** fine-tunes with a full four-task row, each
joined to its census ‖ΔW‖_LM. Spearman of ‖ΔW‖ against mean generation score:

| set | ρ | n |
|---|---|---|
| all | **−0.461** | 18 |
| drop `ft-scicap` (max ‖ΔW‖) | −0.360 | 17 |
| **drop top-2 extremes** | **−0.250** | 16 |
| drop top-3 | −0.386 | 15 |
| leave-one-out range | [−0.613, −0.360] — **all 18 negative** | 17 each |

The **sign is stable** (no single unit flips it) but the **magnitude is substantially carried by the
two extremes**: removing `ft-scicap` and `ft-refcoco-seg` takes ρ from −0.46 to −0.25, which at
n=16 is not distinguishable from nothing. So the correct statement is *a consistently negative,
modest association whose strength depends heavily on two units* — not a demonstration of
H_magnitude, and I am explicitly not upgrading yesterday's impression into a finding on it.

**A confound that makes the whole correlation potentially spurious, worth stating plainly.** This
is the GENERATION readout, which we have already shown penalises format-shifting recipes
(`ft-refcoco-seg`: 0.0000 generation vs 0.5600 forced choice on the same VQA cell). The two units
driving ρ are the two most format-shifting recipes on the roster — figure-captioning and
segmentation. A recipe that demands a large change in *output format* plausibly requires a large
weight update **and** scores near zero under string-matched generation. That is a **common cause**
(recipe distance), not a causal path from update magnitude to capability loss — and it would produce
exactly this correlation with no magnitude effect whatsoever.

Distinguishing them needs the forced-choice grid (in flight), which reads capability without
requiring the format, and ΔLOO(membership | ‖ΔW‖, similarity), which is the pre-registered
separator. Neither has run. Recording the confound now, while the number is still uncomfortable for
both my registered hypothesis and its leading rival, rather than after one of them is resolved.

## 2026-07-28 — both readouts on the same six units: format specialization confirmed at population scale

`plenum_fcg_b` completed the forced-choice grid for the same six fine-tunes as `plenum_gen_b`. Same
units, same items, same shell — only the readout differs. Real-image condition (RefCOCO omitted: its
forced-choice band is VOID under N1):

| unit | vqav2 gen → fc | textvqa gen → fc | coco gen → fc |
|---|---|---|---|
| ft-gqa | 0.656 → 0.875 | 0.283 → 0.507 | 0.402 → 0.558 |
| ft-infovqa | 0.640 → 0.827 | 0.623 → **0.613** | 0.257 → 0.614 |
| **ft-nlvr2** | **0.073 → 0.740** | 0.028 → 0.398 | 0.248 → 0.474 |
| ft-ocrvqa | 0.592 → 0.709 | 0.477 → **0.424** | 0.203 → 0.563 |
| ft-okvqa | 0.669 → 0.834 | 0.561 → **0.551** | 0.316 → 0.553 |
| **ft-refcoco-seg** | **0.000 → 0.544** | **0.000 → 0.284** | **0.000 → 0.408** |

**The two units that looked destroyed under generation are the two that gain most.** `ft-nlvr2`
goes 0.073 → 0.740 on VQA (+0.67) and `ft-refcoco-seg` 0.000 → 0.544 (+0.54), while units that
already emit the expected format gain far less (`ft-ocrvqa` +0.12, `ft-okvqa` +0.16). The
single-cell result from the MDE was not a peculiarity of one checkpoint: it is the roster's rule.

**The internal consistency check that makes this more than "forced choice is easier."** On TextVQA,
the three units that already produce short scene-text answers move *slightly DOWN* under forced
choice — `ft-infovqa` 0.623 → 0.613, `ft-ocrvqa` 0.477 → 0.424, `ft-okvqa` 0.561 → 0.551. If the
forced-choice boost were uniform inflation from a 0.25 chance floor, those would rise too. They do
not. **The gain is specific to units whose output format is mismatched to the probe**, which is what
format specialization predicts and what generic-easier-task does not.

**Consequence for the ρ = −0.461 correlation I registered.** Its two drivers were `ft-scicap` and
`ft-refcoco-seg`, the most format-shifting recipes — and `ft-refcoco-seg`'s apparent collapse is now
shown to be ~0.5 of recoverable capability hiding behind a format mismatch. The common-cause reading
I flagged (recipe distance drives both a large ‖ΔW‖ and a near-zero string-matched score) is now the
better-supported one, and the magnitude reading is correspondingly weaker. This is the direction I
said the forced-choice grid would test, tested.

**Coverage disclosure:** 336 items across this shard were UNSCORABLE by the forced-choice
construction (candidates not sharing a trailing token — the COCO punctuation/newline merge) and were
skipped and counted, not silently dropped into the denominator.

Nothing here is S-scaled yet: the band rows live in shard A, still running. These are raw accuracies
and no label is computed from them.

## 2026-07-28 — first run of the pre-registered adjudicator: nothing predicts, including me

`fcg_a` (band rows + 6 FTs) and `fcg_b` (6 FTs) give the first S-scaled, labelled grid. **PARTIAL**:
12 of 26 fit units, forced-choice readout, and only **2 of 6 faculties** reach the fit — `grounding`
is VOID under N1, `caption` VOID under bank-misalignment (below), text faculties not yet run. So
this is 24 rows, not 156.

**ΔLOO over 12 units (leave-one-UNIT-out, forced choice):**

| predictor | ΔLOO | p_perm | LOO-R² base → aug |
|---|---|---|---|
| recipe membership *(my registered H)* | +0.0285 | 0.253 | −0.149 → −0.120 |
| ‖ΔW‖_LM | **+0.1543** | **0.038** | −0.274 → −0.120 |
| task-similarity | +0.0593 | 0.156 | −0.179 → −0.120 |

membership CI95 [−0.309, +0.453], excludes zero: **False**. **H_recipe is not supported.**

**The number that matters most is the one that is easy to skip past: every LOO-R² is NEGATIVE.**
The best model here (−0.120) predicts held-out units *worse than the grand mean does*. So
ΔLOO(‖ΔW‖) = +0.154 at p = 0.038 does not mean update magnitude predicts survival; it means adding
‖ΔW‖ makes a useless model less useless. **On this partial grid no predictor achieves
out-of-sample predictive validity at all** — the honest headline is *nothing predicts*, not
*magnitude wins*. Reporting the significant p without the negative R² would be the single most
misleading thing available in this dataset.

**The sealed prediction ledger, and why its apparent winner is an artifact:**

| hypothesis | hit | miss | rate |
|---|---|---|---|
| H_recipe / PROGRAM *(mine)* | 12 | 12 | 0.500 |
| **H_fragility** | **23** | **1** | **0.958** |
| H_similarity | 8 | 16 | 0.333 |

H_fragility scoring 0.958 is **not** evidence for an intrinsic faculty ordering. Its rule predicts
`retained` for the top-2 faculties of the frozen ordering — which are exactly `vqa` and `ocr`, the
only two faculties that survived to this fit — and on the forced-choice readout retention is the
norm because the probe does not require the output format. H_fragility won by predicting
"retained" on a set where almost everything is retained. That is a **base-rate artifact of the
restricted faculty set**, and it will be re-scored when grounding, caption and the text faculties
enter. I am flagging it now precisely because it is the result that most flatters a hypothesis I
did not register and would be easiest to present as a surprise finding.

**New defect, mine:** recording unscorable items by *dropping* them shortened the banked arrays
(1972 vs 2000), destroying positional alignment against the frozen item order — on which every
paired contrast depends. Fixed to record **NaN in place** with a joint finite mask across
{row, FLOOR, CEILING}; already-written banks are terminated as `VOID / bank_positionally_misaligned`
under a named gate rather than silently truncated past. `caption` is VOID here for that reason and
needs those two shards re-run.

## 2026-07-28 — Arm 4 is VOID: P5 fails, and the two halves of the control separate cleanly

| P5 condition | result |
|---|---|
| PG1 → PG1 self-patch moves nothing | **PASS** — 0.7964601769911505 vs 0.7964601769911505, identical to 16 digits |
| full-depth PG1 → π0.5 patch reproduces the endpoint gap | **FAIL** — π0.5 native 0.4602, patched 0.4336 (slightly *worse*) |

Arm 4 terminates **VOID** per §5, as pre-registered. The arm is not reported.

**The separation is what makes this diagnostic rather than just a failure.** The self-patch control
passing *exactly* proves the hook machinery is sound: residuals are captured, banked in fp16,
restored to device and written back with no drift at all. So the second condition failing is not
plumbing.

**Diagnosis — the readout head is not part of the residual stream.** The patch replaces the OUTPUT
of each decoder layer, but the logits come from `lm_head` applied to the last layer's output, and
`lm_head` (tied to π0.5's own embedding table) is *not* transplanted. So a fully PG1 representation
is being read by π0.5's reader. That is precisely the site confound the house already recorded
(`reference_ablation_site_confound`: interface claims adjudicate at the READER-VISIBLE interface),
arriving here from the other direction.

**Whether P5's second condition was well-posed is now an open question against my own spec.** If the
reader is outside the patched object, then "full-depth residual transplant reproduces the endpoint
gap" may be unsatisfiable *by construction* rather than a real instrument check — in which case the
control was mis-specified, not the instrument broken. I am NOT acting on that: the rule was frozen,
it fired, and rewriting a control after seeing it fail is the exact move
`feedback_no_post_unblind_rule_swap` prohibits. Arm 4 stays VOID and the map records it VOID under
gate `P5`.

What I can legitimately record is the successor question, which is sharper than what PLENUM asked:
a depth-localisation instrument on this lineage has to transplant the reader with the
representation, or measure at the reader-visible interface instead — and either choice changes what
"locus" means. That is a spec-level question for the next program, not a patch to this one.

## 2026-07-28 — `exit=0` does not mean complete: a reaped job reports success

`plenum_fcg_d` returned **STATUS `exit=0`** with **4 of 48 cells**, one of six units installed, and
`elapsed_s: None` — the job never reached the line that stamps its own completion. The instance was
reaped at its `--budget-min` deadline and the clean shutdown wrote a zero exit code.

The four cells it did produce are *correct and full-density* (`ft-tallyqa` VQAv2 0.8215 real /
0.6895 gray at n=4000, TextVQA 0.4480 / 0.3310 at n=2000, zero unscorable). Nothing is wrong with
the measurements. What is wrong is the **completion signal**.

**This invalidates my monitoring assumption across the whole program.** Every driver and monitor in
this run treats `exit=0` as "shard done", and I have been reporting shard completion on that basis.
A budget-reaped job is indistinguishable from a finished one by exit code alone. Had I aggregated on
that signal, the grid would have quietly contained partial shards — 1 unit where 6 were requested —
and `pending` would have gone to zero over a population that was never measured. That is precisely
the silent-truncation failure the program is supposed to make impossible, arriving through the
infrastructure rather than through the analysis.

**The correct completeness predicate is the CELL COUNT against the requested
units × tasks × conditions**, which the job already records, not the exit status. `elapsed_s`
being null is a second, independent tell: it is written only on the normal path.

Two consequences, both mandatory before any closeout:
1. the aggregate must refuse a shard whose banked cells fall short of its own declared
   `units × tasks × conditions`, under a named gate — the same treatment bank-misalignment gets;
2. forced-choice shards at frozen density need substantially more wall-clock than I allotted
   (~4 cells/hour observed at n=4000/2000), so the budgets are raised rather than the density cut —
   the §12 ladder cuts density only when the projection exceeds the CAP, and it does not.

## 2026-07-28 — Arm 2 complete and entirely VOID: the dictionaries do not reproduce themselves

All 16 SAEs trained (4 streams × 2 sites × 2 seeds, BatchTopK m=1, `freeze_b_dec=True`). **All 8
stream×site gates FAIL, every one on `G_identity`.** Arm 2 terminates VOID — which §1.4 E1 makes a
legitimate terminal state, not a gap: the row is *measured to be unusable*, never "blocked".

| gate | verdict |
|---|---|
| `G_dead` | **passes everywhere** — dead-latent fraction 0.000–0.013 against a 0.5 ceiling |
| `G_behavior` | **passes everywhere** — splicing the reconstruction moves the battery 0.010–0.070, inside the 0.10 tolerance |
| `G_identity` | **fails everywhere** |

Reconstruction is excellent: FVU 0.0017–0.0605, i.e. **94–99.8% of variance explained.** By any
variance criterion these are good dictionaries.

**And they do not reproduce across seeds.** Same-stream cross-seed matched cosine is
**0.137–0.260**. Worse, in **6 of 8** cases the CROSS-STREAM match is *higher* than the same-stream
one (up to 0.631 vs 0.137): a dictionary trained on PG1's text stream matches a dictionary trained
on a *different stream* better than it matches its own stream under a different seed. Under those
conditions "the same feature" has no referent, so no emergent-fraction or feature-survival number
computed from them would mean anything, and all of them are VOID with the gate named.

**This is the FLENS lesson landing exactly where it was aimed.** The house rule is *gate on
cosine/behavior, never on variance-EV*. Had this arm gated on FVU (0.008 at pg1_text@L9!) or on
dead latents, **every stream would have passed** and Arm 2 would have reported feature verdicts —
emergent fractions, survival rates, an install/consumption story — from dictionaries that are
seed-noise. The variance criterion and the identity criterion disagree completely here, and only one
of them is about features.

**The G0 amendment is what makes the failure correct rather than lucky.** The original gate was the
bare inequality `same > cross`. Two cells (`pg1_mm@L9`, `pg1_mm@L14`) have same=0.18/0.19 against
cross=0.000 — they would have **PASSED** the original rule on a margin of 0.19 while the seeds
agreed with themselves at 0.19. The amended gate requires self-consistency ≥ 0.50 as well, and
correctly reports `fails_on=seeds_disagree_with_themselves` for exactly those two, and
`no_discrimination` for the other six. A threshold I fixed before seeing data is the reason this
arm fails honestly instead of reporting two stream verdicts built on noise.

Open question for a successor, not patched here: whether seed-instability at this dictionary
width/sparsity is a property of these residual streams or of the frozen recipe. That is a spec-level
question; the frozen instrument's answer is VOID and it stands.

## 2026-07-28 — Arm 3 is GPU-bound, not logic-bound

Dry-run 6 reached the training loop with everything resolved — `PaliGemmaForConditionalGenerationWithPiGemma`
reachable, `labels` accepted, `DataProcessorPipeline` built from the checkpoint's own
`policy_preprocessor.json` — and died on `torch.OutOfMemoryError` at **batch 2**, on an
**L40S (44.39 GiB)**. The launcher had fallen through from `p5.4xlarge` for lack of capacity.

This is arithmetic, not a bug: AdamW over a ~3B policy holds an fp32 master copy plus two moments,
≈36 GB of optimizer state before a single activation. **No batch size fits that on a 44 GB card.**
Retrying on L40S would burn hours to reproduce the same failure and, worse, would eventually tempt a
scope change (freeze most of the policy, swap the optimizer) that silently redefines what the U3c
intervention *is* — §2.3 specifies U3 **+ VL co-training**, not U3 with a different training recipe.

Relaunched on **p5 only, no fallback**, retrying for capacity. The distinction being preserved:
Arm 3 is currently blocked on a machine, not on a method — and the pre-registered
`cotrain_loader_infeasible` pivot remains unavailable, because feasibility was measured and passed.

## 2026-07-28 — THE PRIMARY LAW FIT: nothing predicts faculty survival

Forced choice — the readout §2.1 froze as PRIMARY — over the **full 24 fine-tune roster**,
3 faculties (vqa, ocr, caption), **72 rows**, leave-one-UNIT-out.

| predictor | ΔLOO | p_perm |
|---|---|---|
| recipe membership *(my registered H_recipe)* | **−0.0043** | 0.535 |
| ‖ΔW‖_LM | **−0.859** | 0.951 |
| task similarity | **−0.092** | 0.915 |

`r2_aug = −0.996`. **All three ΔLOO are NEGATIVE**: every predictor makes held-out prediction
*worse*, and the fitted model's squared error is about twice the outcome variance. This is not a
weak effect or an underpowered one — it is the absence of any relationship the pre-registered
predictors can express.

**H_recipe is not supported. H_magnitude is not supported. H_similarity is not supported.**
§6 anticipated this explicitly: *"All four can lose (the grid can come back
unpredicted-by-everything — that verdict is reportable and terminal)."* That is the verdict.

**This kills the H_magnitude reading I registered two entries ago.** On the generation readout,
‖ΔW‖ correlated with mean score at ρ = −0.461 and I flagged it as leaning H_magnitude against my own
prediction. On the primary readout it is the **worst** predictor of the three (ΔLOO −0.859,
p = 0.951). The confound I named at the time — that generation penalises format-shifting recipes,
and the largest-‖ΔW‖ units are the most format-shifting, so a common cause could produce the
correlation with no magnitude effect — is now the supported reading. Registering the confound before
the deciding number is what makes this a resolution rather than a reversal.

**Sealed prediction ledger over 72 cells** (labels are 3-way, so ≈0.33 is chance):

| hypothesis | hits | rate |
|---|---|---|
| H_recipe / PROGRAM | 29/72 | 0.403 |
| H_fragility | 47/72 | 0.653 |
| H_similarity | 15/72 | 0.208 |

H_fragility leads, and its earlier **0.958** on the 2-faculty restricted set has fallen to **0.653**
on the full-width set — exactly as predicted when I called that number a base-rate artifact of the
restriction. It remains the best of a bad field, and its ΔLOO is not measured here because it is a
fixed unit-independent ordering, not a per-unit predictor; a faculty-ordering effect is the one
reading these data leave open, and it needs its own test rather than a hit rate.

**What is now the program's central result**, stated at the confidence it has earned: across 24
fine-tunes of a single base model, measured uniformly on one instrument with a real chance floor,
**which faculties survive a fine-tune is not predicted by what the fine-tune was trained on, by how
far its weights moved, or by task similarity.** The mission question — does what fine-tuning
destroys follow from what it was trained on — has a negative answer on this population, on the
primary readout, with all three pre-registered predictors pointing the wrong way.

## 2026-07-28 — the two readouts disagree about whether survival is PREDICTABLE AT ALL

Both full-roster law fits are in. Same 24 units, same shell, same items, same frozen predictors —
only the readout differs.

| | forced choice (capability) | generation (format-compliant output) |
|---|---|---|
| faculties / rows | 3 / 72 | 4 / 96 |
| ΔLOO membership | −0.0043 (p 0.535) | **+0.0356 (p 0.0070)** |
| ΔLOO ‖ΔW‖ | −0.859 (p 0.951) | **+0.1365 (p 0.0160)** |
| ΔLOO similarity | −0.092 (p 0.915) | −0.0735 (p 0.990) |
| out-of-sample LOO-R² | **−0.996** | **+0.069** |

**The honest verdict on both is NOT SUPPORTED, and the reason differs.** On forced choice every
predictor is negative — there is nothing to explain. On generation the permutation tests fire, but
the **unit-bootstrap CI for membership is [−0.030, +0.083] and includes zero**, so the frozen §6
conjunction (*ΔLOO > 0 **and** CI excluding 0 **and** the MDE anti-diagonal*) fails. The permutation
p and the bootstrap CI disagree, and the frozen rule takes the CI. Quoting p = 0.007 without the CI
would be exactly the misread I flagged on the partial fit.

**What survives as a real observation is the dissociation itself.** Generation admits weak but
genuinely positive out-of-sample prediction (R² = +0.069, and the two strongest terms are membership
and ‖ΔW‖). Forced choice admits none at all (R² = −0.996). The same population, scored for *what the
model emits*, is somewhat predictable from its recipe and its update size; scored for *what the
model can still do*, it is not predictable from anything measured here.

That is coherent with every earlier finding rather than a new surprise: a recipe determines output
format (a segmentation fine-tune emits `<loc>`, a captioner emits sentences), and a larger format
change plausibly needs a larger update — so format compliance should be predictable. Capability,
read through a probe that does not require the format, is not.

**Stated at the confidence it has earned:** across 24 fine-tunes of one base model, recipe
membership and update magnitude carry weak, CI-inconclusive information about *what a fine-tune will
emit*, and no information about *which faculties it retains*. Both hypotheses fail their frozen
support conditions. The sealed ledger agrees that nothing predicts well: on generation's 96 cells,
H_recipe 34/96 (0.354), H_fragility 45/96 (0.469), H_similarity 21/96 (0.219).

This is a **format/capability predictability dissociation**, it is the program's most substantive
finding, and it is precisely the kind of unified-sounding claim the house rules say to attack
hardest — so it goes to the critic labelled as a hypothesis-to-kill, not as a result.

## 2026-07-29 — the definitive law fit, and an honest accounting of `pending`

Full aggregation over **all 32 units, both readouts**, with each faculty routed to whichever readout
passes N1 — which is what §2.1 actually specifies, and which neither single-readout fit was.

Routing chosen mechanically: `vqa`, `ocr`, `caption` → **forced choice**; `grounding` → **generation**
(its forced-choice band fails N1 at gap 0.017).

**LAW — 24 fit units × 4 faculties = 96 rows, leave-one-UNIT-out:**

| predictor | ΔLOO | p_perm |
|---|---|---|
| recipe membership | **+0.0469** | 0.0095 |
| ‖ΔW‖_LM | **+0.0742** | 0.0155 |
| task similarity | −0.0537 | 0.972 |

`r2_aug = +0.032` (positive out-of-sample). **membership CI95 = [−0.0142, +0.1038] — includes zero.**

**H_recipe remains NOT SUPPORTED**, by the frozen §6 conjunction: ΔLOO > 0 **and** a bootstrap CI
excluding 0 **and** the MDE anti-diagonal. The permutation test fires; the unit-bootstrap CI does
not clear zero; the frozen rule takes the CI. Three fits now agree on that verdict while disagreeing
on everything else, which is the useful part: whether membership carries *any* signal depends
entirely on which readout each faculty is scored through, and the effect never survives the CI.

Sealed ledger over 108 cells: H_recipe/PROGRAM 40/108 (0.370), H_fragility 52/108 (0.481),
H_similarity 27/108 (0.250). Nothing predicts well.

**`pending` = 508 of 1054, and the composition is the honest part:**

| family | pending | why |
|---|---|---|
| `behavior/{text_recall,reading,text_ppl}` | 170 | the TEXT battery was never run — `lacuna_text` is REUSED in the ledger but no PLENUM job invoked it |
| `weights/*` + `geometry/*` | 239 | the census **ran and completed 24/24**, but its cells were never wired into the MAP records — the aggregate emits behaviour records only |
| remaining behaviour | 35 | gemma-2b text rows, and units whose forced-choice shard is short |
| mechanism / features / dynamics / control | 64 | Arms 3 and 4 (VOID or blocked) and the Arm-2 streams |

Two of those are *my* gaps rather than the program's: the census data exists and is analysed in this
journal (the N2 withdrawal, the ‖ΔW‖ predictor) but never became map cells, and the text battery was
simply never launched. Both are wiring and scheduling, not measurement problems, and neither is
excused by the arms that legitimately terminated VOID.

**The map says 203 measured, 26 VOID, 100 impossible, 217 rule-selected-out, 508 pending.** The
deliverable — `pending = 0` — is **not met**, and the closeout exits non-zero. Recording that
plainly rather than reporting the arms that did land as though they were the program.

## 2026-07-29 — CRITIC PASS (§9 step 10): findings, folded

An adversarial pass by a different model ran against the frozen bundle (spec, result, this journal,
and the code). It returned ten findings. Folding them here in writing, as §9 requires. Several are
correct and at least two change what may be claimed.

**C1 — the result doc reports fits the shipped code does not compute. CONFIRMED, my error.**
§4.1d reports a pure-forced-choice fit (72 rows, grounding dropped) and §4.1e a pure-generation fit
(96 rows). The aggregator has exactly ONE law path and it is the **per-faculty routed** fit —
vqa/ocr/caption on forced choice, grounding on generation, chosen by N1 — which is what §2.1
specifies and what §4.1's own prose describes. The routed numbers (membership ΔLOO **+0.0469**,
p 0.0095, CI **[−0.0142, +0.1038]**; dW +0.0742, p 0.0155; similarity −0.0537) appear in this
journal and in NO section of the result doc. I wrote §4.1d/e from two intermediate single-readout
runs and never rewrote them against the definitive fit. **The result doc must be rewritten against
the routed fit before any number in it is cited.**

**C2 — the "format/capability dissociation" may be one high-leverage cell. NOT YET REFUTED, and the
test is cheap.** Under generation, grounding's FLOOR is *exactly* 0.0000 (a matched-random ΔW emits
no decodable box at all) and only `ft-refcoco-seg` emits the format — so `membership` separates one
unit from twenty-three at a hard floor, near-tautologically. Grounding-under-generation is the only
cell present in the gen-based fits and absent from the FC-only fit, and swapping that single faculty
flips the sign of ALL THREE predictors. That is the signature of one influential cluster, not a
general format-vs-capability distinction. **Decisive test, unrun: the routed fit with grounding
excluded.** If the sign does not survive, the dissociation must be restated as *"grounding format
compliance is trivially predictable; nothing else is"* — or retracted.

**C6 — the fit population silently shrank 26 → 24. CONFIRMED, and undisclosed.** §1.1 fixes the fit
population at the 26 PG1-hop children (24 FTs + π0 + π0.5); `plenum_map` even asserts it. Every
reported fit used 24. Checking `law.excluded`: `pi0` and `pi05` were dropped with
*"no measured grid row / no census / no sim"* — they have grid rows, but the census I passed
(`plenum_census3`) covers only the FT roster, so their ‖ΔW‖ predictor was missing. **π0.5 is the
theoretically central positive case for H_recipe** (its recipe carries vqa and caption), and it was
silently absent from the fit that concludes "nothing predicts." The policy census now exists to fix
this; the fits must be re-run with it and the exclusion stated wherever a fit is reported.

**C4 — BH family A is under-implemented and was never surfaced. CONFIRMED.** §7 specifies m=6; the
code builds m=3 (the three ΔLOO contrasts only) because `mde_pattern` computes no p-value at all —
a design gap between §7's prose and what was built, not merely an omission. And the family's OUTPUT
never appeared in any human-readable artifact. It matters: BH at q=0.05 **rejects both
`law_membership` (p 0.0095) and `law_dw` (p 0.0155)**. So the permutation evidence survives
multiplicity correction while the bootstrap CI includes zero — the tension in C3 is not academic.

**C3 — the CI-over-permutation arbiter is asserted, not justified, at G=24. FAIR.** Cluster
bootstrap CIs are known to have poor coverage below ~40 clusters and are not reliably conservative;
the group-permutation test is exact under unit exchangeability at any G. The frozen rule takes the
CI, and I applied it — correctly, as a frozen rule — but I never argued it was the better instrument
here, and given C4 it is now the difference between "not supported" and "supported after BH". The
honest move is a coverage calibration of `boot_delta_loo` at G=24, reported either way.

**C5 — the floor-mismatch argument covers the labels, not the regression. FAIR and sharp.** I argued
the VLA-hop-matched FLOOR biases *against* H_recipe using the discrete band-membership counts. The
verdict comes from a continuous regression on S, and ∂S/∂FLOOR = (score−CEILING)/(CEILING−FLOOR)²
is **not** a uniform shift — it varies per unit, so it can move a between-unit slope either way. My
conservativeness argument does not transfer to the estimand that produced the headline, and the
per-unit-matched-floor sensitivity check I promised "if budget allows" was never run.

**C7 — `measured` mixes definitional with substantive cells. FAIR.** Band rows (CEILING S≡1,
FLOOR S≡0) are disclosed per cell but counted into the single top-line `measured` total. The
renderer should report substantive and definitional counts separately.

**C8 — P5's second condition may be unsatisfiable by construction, and that was knowable pre-freeze.
FAIR, and the sharper version of what I wrote.** I recorded that `lm_head` is not transplanted as a
post-hoc diagnosis; the critic notes it is a *structural fact about which tensors a residual patch
can touch*, which §9 step 2's weight-free surgery dry-runs should have caught before any GPU ran.
The consequence is that Arm 4's scientific question is **unanswered**, not "answered null" — a
distinction a reader seeing only "VOID under P5" could miss.

**C9/C10 — Arm 2, N1 and N2 verdicts: sound.** The critic flags that it did not independently audit
`plenum_sae.py` against the narrative; that audit is outstanding.

**Status: the result doc is NOT DONE.** C1 and C6 require re-running the fits with the policy census
and rewriting §4.1d/§4.1e; C2 requires the grounding-excluded routed fit before the dissociation may
be stated at all. Recording that here before doing it, so the gap between what was claimed and what
is supported is on the record rather than quietly repaired.

## 2026-07-29 — the policy census lands, and it makes C6 sharper than the critic argued

| unit | ‖ΔW‖_LM vs PG1 |
|---|---|
| **u3** | **0.00000** |
| pi0 | 0.43721 |
| pi05 | 0.94233 |
| u4 | 1.30176 |
| *(largest fine-tune, ft-scicap)* | *0.16182* |
| *(smallest fine-tune, ft-rsvqa-lr)* | *0.00208* |

**`u3` differencing to exactly 0.00000 is a correctness check passing, not a null.** U3 is by
construction PG1's backbone plus a fresh action expert, so its VLM half should be bit-identical to
PG1 — and it is. An independent confirmation that the banked-unit load path, the `model.`
canonicalisation and the tied-embed drop all reconstruct the intended object rather than something
adjacent.

**And C6 is worse than the critic could see from the docs.** π0 and π0.5 — the two units silently
missing from every reported fit — sit at ‖ΔW‖ **0.437** and **0.942**, i.e. **2.7× and 5.8× beyond
the largest fine-tune**. Including them widens the predictor's range from 78× to about **450×**.
Those are not two more points near the cloud; they are the extreme end of the only continuous
predictor in the model, and in a 26-cluster leave-one-out fit they are exactly the observations with
the most leverage on ΔLOO(‖ΔW‖).

So "the fit population silently shrank 26 → 24" understates it: the two dropped units are the ones
most able to move the magnitude result, in either direction. Whatever the C6 re-fit returns —
including if it changes nothing — it has to be reported as the fit §1.1 actually specified, with the
24-unit numbers marked as what they were: an undisclosed restriction to the low-‖ΔW‖ interior.

*Source: `results/plenum_census_pol2` (π0/π0.5), `results/plenum_census_pol3` (U3/U4). Both used the
documented vocab-width truncation on the embedding component (257216 → 257152 shared rows).*

## 2026-07-29 — the text battery: the MCQ axes are at chance for EVERY unit, ceiling included

First two text shards complete (40/40 cells each). Real-condition results, shard 1:

| unit | mmlu_mcq | mmlu_cloze | rfp_cloze | rfp_mcq | wikitext ppl |
|---|---|---|---|---|---|
| **pg1** (CEILING) | **24.37** | 31.34 | 67.15 | **22.65** | 24.18 |
| **matched_dw** (FLOOR) | **23.96** | 24.11 | 26.10 | **26.10** | 1.4e17 |
| ft-ai2d | 24.58 | 31.31 | 82.25 | 26.65 | 31.45 |
| ft-aokvqa-da | 25.46 | 30.37 | 79.40 | 23.80 | 30.60 |
| stitch0 | 33.75 | 29.97 | 77.65 | 27.90 | 2.2e8 |

**Both MCQ axes are dead, and dead the same way grounding-forced-choice was.** On MMLU-MCQ the
CEILING scores 24.37 against a FLOOR of 23.96 — a gap of 0.4pp on a 4-way task whose chance is 25.
On RFP-MCQ the FLOOR (26.10) is *above* the CEILING (22.65). N1 will VOID both axes for every unit,
and it should: with PG1 itself at chance, any label assigned there would describe the readout.

This independently reproduces a finding LACUNA banked on one unit — *"PG1 reads at 63.4% by cloze
while its MCQ letter axis sits at chance"* — now shown to hold across the roster and both MCQ
instruments. It is the **third** faculty×readout combination in this program where the ceiling sits
on its own floor (grounding-forced-choice, MMLU-MCQ, RFP-MCQ), and in all three the map's decision
to carry multiple readouts per faculty is what keeps the faculty measurable at all.

**The cloze axes carry real range** and will be the text faculties' usable readout: MMLU-cloze
31.34 vs 24.11 floor, RFP-cloze 67.15 vs 26.10 floor. So `text_recall` and `reading` route to cloze
exactly as `grounding` routed to generation — mechanically, by N1.

**One anomaly worth flagging rather than smoothing:** `stitch0` scores **33.75** on MMLU-MCQ,
comfortably above PG1's 24.37 and the only unit meaningfully off chance. STITCH-0 carries the base
**gemma-2b** decoder, i.e. a text model that never went through multimodal training. The natural
reading is that PG1's LM *lost* MCQ letter-following during the VLM install and gemma-2b retains it
— which, if it survives the band, is a concrete instance of the install destroying a text-format
capability. It is one cell, on an axis whose band is otherwise degenerate, so it is recorded as an
observation to test, not a finding.

## 2026-07-29 — Arm 3: the co-train loop is FEASIBLE; the intervention is capacity-blocked

`results/plenum_a3_mech`, on an L40S:

```
optimizer      : sgd            gpu : NVIDIA L40S
paligemma      : PaliGemmaForConditionalGenerationWithPiGemma   layers : 18
preprocessor   : DataProcessorPipeline    n_train_episodes : 1693
action_losses  : [1.8251, 1.4904]         vl_losses : [17.0165]
state          : FEASIBLE
```

**Every mechanical question about U3c is now answered.** The banked U3 loads; the checkpoint's own
processor pipeline builds and supplies `observation.language.tokens`; real LIBERO batches produce a
finite action loss that *decreases* across two steps (1.825 → 1.490); and a real VQA supervision
batch produces a finite loss through the policy's own PaliGemma head with `labels`. The combined
LIBERO training population is 1693 episodes — the §2.3 re-scope, since no per-episode suite tag
exists.

**What this is NOT.** It ran under **SGD**, which holds no optimizer moments and therefore fits a
44GB card. A U3c trained this way is a **different recipe** and is not a valid U3c; §2.3 specifies
U3 + VL co-training under the normal recipe, which is AdamW (~36GB of optimizer state over a ~3B
policy, hence the 80GB requirement). The artifact carries `optimizer: sgd` and an explicit
`scope_note` so the two can never be conflated downstream.

**So Arm 3's status is precise: mechanically feasible, scientifically unrun, blocked on capacity.**
AWS returned `InsufficientInstanceCapacity` on every H100/H200 family tried (p5.4xlarge, p5e/p5/p5en
48xlarge, p4d) while the account's P-family quota is 128 vCPU — so this is AWS having no cards, not
a limit of ours, and retrying cannot fix it.

The pre-registered `cotrain_loader_infeasible` pivot **remains unavailable and must not be used**:
feasibility was measured and passed. Recording that plainly matters, because the pivot is exactly the
mechanism by which a capacity failure could be laundered into a scientific terminal state — and this
program has already had three near-misses of that kind.

## 2026-07-29 — the VLA hop erases text competence, and this one is NOT a readout artifact

Policy text axes (`results/plenum_text_5`), against the band from shard 1:

| unit | MMLU-cloze | RFP-cloze | wikitext ppl |
|---|---|---|---|
| **pg1** (CEILING) | **31.34** | **67.15** | **24.18** |
| **matched_dw** (FLOOR) | 24.11 | 26.10 | 1.4e17 |
| π0 | **25.22** | **25.95** | 1.8e13 |
| π0.5 | **26.44** | **27.30** | 4145 |

**Both policies sit at the FLOOR on both cloze axes.** π0's RFP-cloze is 25.95 against a floor of
26.10 and a ceiling of 67.15 — indistinguishable from a Frobenius-matched random perturbation of
PG1's LM. π0.5 is barely above at 27.30. On MMLU-cloze the same: 25.22 / 26.44 against a 24.11 floor
and 31.34 ceiling.

**Why this one is different from everything else this program found.** The three previous
ceiling-on-floor results (grounding-forced-choice, MMLU-MCQ, RFP-MCQ) were *readout* failures — the
CEILING was at chance, so the instrument carried no signal. Here the ceiling is healthy: PG1 reads
**67.15** on RFP-cloze against a **26.10** floor, a 41-point band. The instrument works, it has
range, and **the policies are at the bottom of it.** The cloze readout also does not require any
particular output format — it scores summed log-probability of the gold continuation — so the
format-specialization explanation that dissolved the mm findings does not apply.

And the perplexities corroborate independently: PG1 24.18, π0.5 **4145**, π0 **1.8e13**. That is
language modelling destroyed, not reformatted.

So: on the VLA hop, the text faculties look genuinely **consumed**, on a working instrument, by a
readout immune to the confound that explained away the fine-tune results. This is the first cell in
the program where "consumed" survives the scrutiny that killed the others.

**Caveats, stated now rather than after someone asks.** (1) These are policy re-shells, and the RFP
shell-OOD limit (§8) applies — a policy's VLM half evaluated inside the PG1 shell may under-read for
reasons unrelated to consumption. LACUNA's Δ_perception control exists for exactly this and has not
been run on the text axes. (2) n=2 units, and both are from the same lineage family. (3) π0.5's ppl
of 4145 vs π0's 1.8e13 is a nine-order-of-magnitude difference between two units the program treats
as one hop — worth its own look, not a footnote.

## 2026-07-29 — C6 cannot be fixed by re-running the fit: π0/π0.5 were never measured on the primary readout

The 26-unit re-fit failed on `unit blocks differ in length — the grid is not uniform`. The cause is
not the census after all, or not only: **π0 and π0.5 were only ever measured on GENERATION.** The
forced-choice grid covers the 24 fine-tunes plus the band and nothing else. So in the routed fit the
two policies carry a `grounding` row (routed to generation) but no `vqa`/`ocr`/`caption` rows (routed
to forced choice), and `delta_loo_grouped`'s uniformity assert correctly refuses them.

That sharpens C6 a third time. The sequence of my own understanding was: *the population shrank
26 → 24* → *because their ‖ΔW‖ predictor was missing* → *and they sit at the extreme of that
predictor's range* → **and they were never measured on the primary readout at all.** Each step was
found only by trying to fix the previous one. The first three were bookkeeping; this one is a
missing measurement, and no amount of re-analysis substitutes for it.

Forced-choice runs launched for π0, π0.5, U3 and U4. Until they land, **every reported law fit in
this program is over 24 fine-tunes, not the 26 PG1-hop children §1.1 specifies**, and that
restriction must be stated wherever a fit is quoted — it is not a footnote, because the missing pair
are the highest-leverage observations for the magnitude predictor.

## 2026-07-29 — U3 reads as PG1 through a completely different load path

`u3` on forced choice: VQAv2 **0.7815** (n=4000), TextVQA 0.4475, RefCOCO 0.2628, COCO 0.5538.

PG1's P1-verified VQAv2 forced-choice read is **0.7747**. At n=4000 the standard error is ≈0.0066,
so the 0.0068 gap is about **one SE** — the two agree within noise.

**This is the strongest end-to-end instrument check the program has.** U3's VLM half is PG1 by
construction, and the census independently confirmed it (‖ΔW‖ = 0.00000). But the two reads reach
the battery by completely different routes:

- `pg1`: `load_pg1` → native HF checkpoint → shell
- `u3` : S3 sync of a 16GB banked checkpoint → `model.`-component canonicalisation → tied-embed
  duplicate dropped → `policy_vlm_sd` compartment split → `build_row_policy` re-shell with the
  policy's own head written into the embedding table

Every one of those steps was written or repaired under pressure in this session, and three of them
were bugs I fixed after they failed loudly (the missing canonicalisation, the 164-vs-163 key count,
the host-RAM ceiling). Identical weights arriving at an identical behavioural read through that
entire chain is the check that the chain is transparent — a weight-level ‖ΔW‖ = 0 proves the tensors
match, but only the behavioural agreement proves nothing was lost in the shelling, tying, or
truncation on the way to the forward.

RefCOCO 0.2628 also lands in the VOID band (PG1 0.2613, floor 0.2693) exactly as it must — the
grounding forced-choice readout is dead for every unit, and U3 is not an exception to that.

## 2026-07-29 — π0 does NOT recover under forced choice, and that separates the two hops

`results/plenum_fcpol_pi0`, real condition:

| task | π0 forced choice | PG1 CEILING | matched-ΔW FLOOR | chance |
|---|---|---|---|---|
| VQAv2 | **0.3085** | 0.7747 | 0.2220 | 0.25 |
| TextVQA | **0.2920** | — | — | 0.25 |
| RefCOCO | 0.2572 | 0.2613 *(band VOID)* | 0.2693 | 0.25 |
| COCO | **0.2388** | — | — | 0.25 |

**The comparison that matters.** Forced choice is precisely the probe that rescued the fine-tunes:
`ft-nlvr2` went 0.073 → 0.740 and `ft-refcoco-seg` 0.000 → 0.544 once the readout stopped requiring
the output format. π0 gets **no such rescue**: 0.3085 against a 0.2220 floor and a 0.7747 ceiling,
which on the S scale is ≈0.16 — near the bottom of a wide, healthy band.

So the same instrument gives opposite answers about different units, which is a much stronger form
of evidence than different instruments giving different answers about the same unit (the shape the
critic correctly challenged in C2):

- **fine-tune hop** — capability substantially intact, output format changed; forced choice recovers
  it, generation does not.
- **VLA hop** — capability absent under BOTH readouts and BOTH modalities: forced choice 0.31 (mm),
  cloze at floor (text), wikitext ppl 1.8e13.

That is a dissociation between **hops**, not between probes, and it does not depend on the
format/capability framing surviving C2 at all.

**Scope, stated before anyone asks.** This rests on **π0 alone** — π0.5's forced-choice rows are
queued and the claim should not be stated for "the VLA hop" until they land, especially given π0 and
π0.5 already differ by nine orders of magnitude in perplexity. The §8 shell-OOD limit still applies
to any policy re-shell, and no Δ_perception control has been run on these cells. RefCOCO is in the
dead band and carries nothing either way.

## 2026-07-29 — π0.5 refutes the generalization, and the split follows the RECIPE

π0.5 forced choice (real): VQAv2 **0.4950**, TextVQA 0.3070, RefCOCO 0.2690, COCO **0.5140**.

| | VQAv2 | S | COCO | recipe |
|---|---|---|---|---|
| PG1 (CEILING) | 0.7747 | 1.00 | — | — |
| **π0.5** | **0.4950** | **0.494** | **0.5140** | control **+ VL co-training** |
| **π0** | **0.3085** | **0.156** | **0.2388** | control only |
| matched-ΔW (FLOOR) | 0.2220 | 0.00 | — | — |

**This retracts the generalization I flagged as unlicensed one entry ago.** I wrote that π0's
non-recovery under forced choice separated "the VLA hop" from the fine-tune hop, and explicitly
scoped it to π0 pending these rows. π0.5 does **not** behave like π0: it sits at S ≈ 0.49 on VQAv2 —
roughly half the PG1 band — and at 0.514 on COCO where π0 is at 0.239. There is no single "VLA hop"
behaviour. Had I stated that claim unscoped, this measurement would have refuted it.

**And the split is not arbitrary — it tracks the recipe.** π0.5's cite-verified recipe carries
`control, vqa, caption`; π0's carries `control` alone. π0.5 retains VQA and caption; π0 does not.
That is the H_recipe pattern, appearing in the two units **excluded from every law fit in this
program** — the same pair C6 identified, whose ‖ΔW‖ sits 2.7× and 5.8× beyond any fine-tune.

I want to be careful about what that does and does not license. It is **n=2**, unregistered, found
after unblinding, and exactly the kind of pattern the sealed-prediction discipline exists to stop me
from promoting. It is **not** evidence for H_recipe: the frozen test is ΔLOO over the fit population,
and these two units have never been in it. What it does is make the C6 re-fit **decision-relevant
rather than housekeeping** — the two units that would most extend the ‖ΔW‖ range are also the two
whose recipe difference is most visible, so including them could move the law fit in either
direction, and the fit is the only thing entitled to adjudicate.

Recorded now, before that fit runs, so the observation is timestamped ahead of the number that
tests it — as with the H_magnitude flag earlier, which the primary fit then killed.

## 2026-07-29 — C2 VERDICT: the dissociation does not survive. The critic was right.

The decisive test the critic named — the routed fit with `grounding` excluded — has run.

| routed fit | membership ΔLOO | ‖ΔW‖ ΔLOO | similarity | LOO-R² |
|---|---|---|---|---|
| **with** grounding (n=24, 96 rows) | **+0.0469** (p 0.0095) | **+0.0742** (p 0.0155) | −0.0537 | **+0.032** |
| **without** grounding (n=26, 72 rows) | **−0.0043** (p 0.535) | **−0.859** (p 0.951) | −0.092 | **−0.996** |

*(the no-grounding fit also carries the C6 population fix — n=26, the pre-registered fit population,
π0 and π0.5 restored.)*

**Removing ONE faculty flips all three predictors from positive to negative and takes out-of-sample
R² from +0.032 to −0.996.** The critic's diagnosis was exactly right: the entire positive signal came
from grounding-under-generation, the cell whose FLOOR is *literally 0.0000* (a matched-random ΔW
emits nothing that decodes as a box) and where only `ft-refcoco-seg` produces the format at all. On
that cell, `membership` separates one unit from twenty-three at a hard floor — which is closer to a
definition than a discovery.

**RETRACTED: the "format/capability predictability dissociation."** I stated that recipe and update
size weakly predict what a fine-tune *emits* while nothing predicts what it *retains*. The
"predicts what it emits" half was one near-tautological cell. The correct statement is narrower and
duller:

> **Grounding format-compliance is trivially predictable — one unit in twenty-four emits `<loc>`
> tokens and recipe membership identifies it. Nothing else about faculty survival is predictable
> from recipe membership, update magnitude, or task similarity, on either readout.**

I had labelled the dissociation a hypothesis-to-kill and sent it to the critic as such. It was
killed, by the test the critic specified, and the retraction is the process working — but the honest
accounting is that I had already put a positive framing of it in the result doc, and the framing was
wrong.

**The headline null is unchanged and now stronger:** it holds at n=26 (the pre-registered
population), across 72 rows, with every predictor negative and R² far below zero. §6 pre-registered
this: *"the grid can come back unpredicted-by-everything — that verdict is reportable and terminal."*
That is the program's answer.

## 2026-07-29 — N4: two independently-built floors agree to 0.001

U4 forced choice (real): VQAv2 **0.2230**, TextVQA 0.2400, RefCOCO 0.2470, COCO 0.2450.

U4 is the §5 N4 control — a **random-init PaliGemma** plus a fresh action expert, i.e. a model that
should be able to do nothing. `matched_dw` is the FLOOR — **PG1's LM plus a Frobenius-matched
Gaussian ΔW**, a completely different construction. On VQAv2 they read **0.2230 and 0.2220**: two
independently-built "this should not work" units agreeing to **0.001**, and both sitting on the 0.25
chance line.

That is worth more than it looks. The FLOOR is the denominator of every S in the program — if it
were mis-set, every label and every ΔLOO would be shifted, and nothing else in the design would
notice. Having a structurally unrelated floor land on the same value is the check that the floor is
measuring "no capability" rather than an artifact of how it was built.

It also closes N4's own pre-registered question. §5 lists the failure mode as *"U4 ≈ U3 → the
H_generic-VLM contrast is dead, disclosed."* U4 is at 0.223 and U3 at **0.7815** — a 0.56 separation
across the full band. The contrast is alive, and backbone identity demonstrably matters: PG1's
weights in the π0 architecture read at the ceiling, a random VLM in the same architecture reads at
chance.

Four independent instrument checks have now passed on the banked units alone: `u3` ‖ΔW‖ = 0.00000
(weights), `u3` = PG1 behaviourally through the most-repaired code path, `u4` = the matched-Gaussian
floor, and `u4` ≠ `u3` by the full band width.

## 2026-07-29 — map state after full remediation: pending 737 → 141

| state | count | |
|---|---|---|
| measured | **503** | |
| VOID | **93** | all under named gates |
| impossible | 100 | structural, frozen pre-measurement |
| rule_selected_out | 217 | §3.4 |
| **pending** | **141** | |

**The 93 VOIDs are the program's most repeated empirical result**, and they are not failures to
measure: 32 MMLU-MCQ + 32 RFP-MCQ + 29 grounding-forced-choice. Three readouts, each with the
CEILING sitting on its own FLOOR, each caught by N1 rather than reported as a model property. A
design with one probe per faculty would have emitted 93 confident labels describing its own
instruments.

**The 141 pending, named precisely rather than as a total:**

| set | ~n | status |
|---|---|---|
| `gemma-2b` rows (text, weights, geometry) | 77 | **an unclosed gap of mine** — it is a different architecture from the PG1 shell, so `install_unit` cannot load it and `plenum_text`/`plenum_census` skip it. LACUNA's R1 has a text-only path; PLENUM never wired one. |
| Arms 2/3/4 residuals (features, mechanism, film, control) | 50 | Arm 2 VOID by `G_identity`, Arm 4 VOID by `P5`, Arm 3 capacity-blocked with feasibility proven |
| stitch0 + misc census | 14 | synthetic construction, no PG1-differenced census defined |

So of the 141, roughly 50 sit behind arms that terminated or are hardware-blocked, and roughly 91
are reachable work — dominated by one missing loader. `pending = 0` is **not met** and the closeout
exits non-zero.

**Honest note on how the last stretch went.** Three separate times I produced data and did not
connect it to the map — the census (240 cells), the text battery (170 cells), and the policy rows.
Each was surfaced by an external check or a downstream assertion, never by my own review. The
measurement feels like the work; the wiring is what makes it count, and I under-weighted it every
time. The gemma-2b gap above is the same shape, still open, and named here so it is not discovered
a fourth time by someone else.

## 2026-07-29 — THE DEFINITIVE FIT: n=26, the pre-registered population, all remediations applied

`results/plenum_agg_final` — every readout, three censuses, all six text shards, per-faculty routing.

**n = 26 units (§1.1's population, π0/π0.5 restored) × 4 faculties = 104 rows.**

| predictor | ΔLOO | p_perm | |
|---|---|---|---|
| recipe membership | **+0.0437** | **0.0095** | CI95 **[−0.383, +0.921]** |
| ‖ΔW‖_LM | **−0.5469** | 0.941 | |
| task similarity | +0.0505 | 0.071 | |

**`r2_aug = −0.617`. H_recipe: NOT SUPPORTED.**

Routing (mechanical, by N1): vqa/ocr/caption → forced choice; grounding → generation.
Text N1 gates: `mcq` gap **0.004** → VOID · `rfp_mcq` gap **−0.035** → VOID · `rfp_cloze` gap
**0.41** → passes. BH family A rejects `law_membership`.

**Three things this settles.**

1. **The out-of-sample R² is negative on the full population.** The earlier +0.032 came from the
   24-unit, grounding-dominated fit that C2 dismantled. With π0/π0.5 restored and the text axes in,
   the model predicts held-out units *worse than the grand mean*. Nothing predicts.
2. **‖ΔW‖ is now strongly negative (−0.547).** Every version of the magnitude story this program
   entertained — the ρ = −0.461 correlation I registered against my own hypothesis, the "dW wins"
   reading available from a bare p-value — is dead on the definitive estimand.
3. **Membership's permutation p survives BH and its CI does not come close to excluding zero**
   ([−0.383, +0.921], a range wider than the effect by an order of magnitude). That is the C3
   tension at its starkest: an exact test says "signal", a cluster bootstrap at G=26 says "we cannot
   tell". The frozen rule takes the CI, so the verdict is NOT SUPPORTED — and the critic's point
   that the arbiter was never justified stands as the sharpest open methodological question this
   program leaves behind.

**The answer to the mission question, final:** across the 26 PG1-hop children, measured uniformly
on one instrument with real floors and ceilings, **which faculties survive a fine-tune is not
predicted by what it was trained on, by how far its weights moved, or by task similarity.** §6
pre-registered this outcome as reportable and terminal. It is the program's result.

## 2026-07-29 — gemma-2b: the MCQ axes are NOT dead instruments. PG1 lost MCQ in the install.

The pre-install reference finally measured (`results/plenum_text_g2b`):

| axis | **gemma-2b** | PG1 | matched-ΔW FLOOR |
|---|---|---|---|
| MMLU-MCQ | **40.97** | 24.37 *(chance)* | 23.96 |
| MMLU-cloze | **41.80** | 31.34 | 24.11 |
| RFP-cloze | **99.55** | 67.15 | 26.10 |
| RFP-MCQ | **42.05** | 22.65 *(chance)* | 26.10 |
| wikitext ppl | **13.67** | 24.18 | 1.4e17 |

**This corrects a framing I stated three times.** I wrote that the MCQ axes were "instrument-dead"
and that "the ceiling sits on its own floor," grouping them with grounding-forced-choice as readout
failures. That was wrong in an important way: **the MCQ instruments work.** gemma-2b reads 40.97 and
42.05 on them. What is at chance is **PG1**, and every unit descended from it.

The correct statement is not *"the readout carries no signal"* but *"PG1 cannot do MCQ, so a
PG1-anchored band cannot measure MCQ in PG1's descendants."* The N1 VOIDs remain exactly right —
with the CEILING at chance no descendant label is interpretable — but the reason is a fact about the
base model, not about the probe. I had the hint and did not chase it: `stitch0` (which carries the
gemma-2b decoder) scored 33.75 where PG1 scored 24.37, and I recorded that as "an observation to
test" and moved on. The test was one job.

**And the install hop is expensive.** Across gemma-2b → PG1, on the program's own instruments:
MMLU-MCQ **40.97 → 24.37** (to chance), RFP-MCQ **42.05 → 22.65** (to chance), RFP-cloze
**99.55 → 67.15**, MMLU-cloze **41.80 → 31.34**, and perplexity **13.67 → 24.18** — language
modelling roughly halved. The VLM install did not merely add vision; it removed text competence,
and removed the letter-following format entirely.

**Why this one is not the format story.** RFP-cloze and MMLU-cloze require no output format — they
score gold-continuation logprob — and both drop substantially. So the install cost is not confined
to formatting, unlike the fine-tune hop where forced choice recovered nearly everything.

**Scope.** n=1 per row (one gemma-2b, one PG1), no CI computed here, and gemma-2b vs PG1 differ in
tokenizer vocabulary (256000 vs 257216) and in having a vision tower at all — the comparison is
between two checkpoints, not a controlled intervention. It is a strong, cheap, and previously
missing datum, not a causal claim about what the install *does*.

## 2026-07-29 — FINAL MAP: pending 737 → 100

| state | count |
|---|---|
| measured | **508** |
| VOID (named gates) | **129** |
| impossible (structural) | 100 |
| rule_selected_out (§3.4) | 217 |
| **pending** | **100** |

**The 129 VOIDs are the program's largest single class of result.** Four readout×faculty
combinations died on N1, each with the CEILING inside its own band: grounding-forced-choice (29),
MMLU-MCQ (32), RFP-MCQ (32), and — added by this run's cloze derivation — **MMLU-cloze (gap 0.072,
below the 0.15 minimum)**. Only RFP-cloze survives among the text axes, at gap 0.41.

That last one is worth stating: with gemma-2b now measured, we know MMLU-cloze *is* a working
instrument (gemma-2b 41.80 vs PG1 31.34 vs floor 24.11). It voids not because the probe is broken
but because **PG1's own headroom over a damaged model is only 7.2pp**, too narrow for the
pre-registered power threshold. The install cost most of the band before any fine-tune touched it.

**The 100 pending, exhaustively:**

| set | n | why |
|---|---|---|
| Arms 2/3/4 residuals — `features` (8), `mechanism` (9), `dynamics/film` (3), `behavior/control` (5) | 25 | Arm 2 VOID by `G_identity`; Arm 4 VOID by `P5`; Arm 3 capacity-blocked with feasibility proven |
| `weights/*` + `geometry/*` for units with no PG1-differenced census defined (gemma-2b, stitch0, synthetics) | 54 | a census against PG1 is not defined for a different architecture or a synthetic construction |
| `behavior/{vqa,ocr,grounding,caption}` for gemma-2b + shell units | 16 | gemma-2b's image faculties are already `impossible`; these are the remaining shell rows |
| residual text rows | 5 | |

**`pending = 0` is NOT met.** Roughly a quarter sits behind arms that terminated VOID or are blocked
on hardware AWS has not supplied. The remainder are cells for which the program never defined a
measurement — a census of a synthetic against PG1, or of a different architecture — which is a
**specification gap, not an execution gap**: `map_impossible.json` should arguably have enumerated
them at freeze, and did not. That is a real finding about the map's own design and it is recorded
here rather than quietly reclassified, since §1.1 forbids declaring a cell impossible after
measurement begins.

## 2026-07-29 — the synthetics census: three constructions land on their required values

| unit | ‖ΔW‖_LM vs PG1 | required value | agreement |
|---|---|---|---|
| `gemma-2b` | **0.301321** | — (the install hop's magnitude) | — |
| `stitch0` | **0.301321** | must EQUAL gemma-2b (it carries that decoder) | **exact** |
| `matched_dw` | **0.437213** | must equal π0's ‖ΔW‖ (Frobenius-matched to the PG1→π0 hop) | **exact** — π0 measured 0.437213 |
| `rand_dec` | **1.414250** | √2 = 1.414214 (independent same-variance Gaussian replacement) | 2.5e-5 |

Three independent constructions, three values fixed in advance by what the construction *is*, three
agreements. `stitch0` and `gemma-2b` agreeing to all six digits confirms the stitch really carries
the base decoder; `matched_dw` reproducing π0's norm confirms AMENDMENT-1's claim that the floor is
matched to the VLA hop rather than to some other hop; `rand_dec` hitting √2 confirms the
scale-zero construction is a genuine same-variance replacement rather than a rescaled perturbation.

**And a real datum, not just a check: the INSTALL hop moved PG1's LM by 0.301.** That is **1.9×
larger than the largest fine-tune** on the roster (`ft-scicap`, 0.162) and about 70% of the PG1→π0
VLA hop (0.437). The gemma-2b → PG1 install is, in weight terms, closer to a VLA hop than to a
fine-tune — which sits consistently beside what the text battery measured behaviourally: MCQ
destroyed to chance, cloze substantially reduced, perplexity nearly doubled.

The embedding tells a different story from the decoder: gemma-2b's embedding differs from PG1's by
only **0.055** against the decoder's 0.301. The install rewrote the decoder far more than the
embedding table — worth noting given how much of this program's mm findings turned on what the
embedding/head carries.

That is now **seven** independent instrument checks passed: `u3` ‖ΔW‖=0, `u3`≡PG1 behaviourally,
`u4`≡matched_dw floor, `u4`≠`u3` by the full band, `stitch0`≡`gemma-2b` in ‖ΔW‖, `matched_dw`≡π0
in ‖ΔW‖, and `rand_dec`≡√2.

## 2026-07-29 — the 49 pending, decomposed: 22 were wiring, not physics

Rendered the map over `plenum_agg_z` (which landed exit=0): **pending 49** — measured 542, VOID 146,
impossible 100, rule_selected_out 217. Then enumerated the 49 by unit rather than by count, which is
the step I should have taken before characterising them.

**I had said "~13 genuinely blocked". That was wrong, and wrong in the same direction as every
earlier miss this run: the comfortable reading.** The actual decomposition:

| group | cells | status |
|---|---|---|
| `u3c` (the whole row) | 25 | needs the Arm-3 co-training intervention |
| `weights/expert` + `geometry/expert` (pi0/pi05/u3/u4) | 8 | **wiring gap — measurable, launched** |
| `pg1` weights + geometry | 8 | **wiring gap — measurable, launched** |
| `behavior/control/task_native` (pi0/pi05/u3/u4) | 4 | **never blocked — launched** |
| `gemma-2b` features L9/L14 | 2 | SAE run failed a gate; fixed, requeued |
| `dynamics/film/onset` (pi0, u3) | 2 | needs the Arm-3 checkpoint grid |

### Correction 1 — the action expert was never censused, and could not have been

`weights/expert` and `geometry/expert` were pending for all four policy units. The cause is a
correct decision one layer down: `policy_vlm_sd` **asserts** that no `gemma_expert` / `action_expert`
key leaks into the VLM shell, which is right for the battery (the expert must never enter the
PaliGemma forward) and is exactly why the compartment never reached the census. The weights were in
memory each time and were dropped on the floor.

Worse, the census could not have expressed the measurement even if the keys had arrived. §2.3 defines
this cell as "action-expert srank/‖W‖/coupling stats per checkpoint (**no 'before' exists** —
census, exploratory)". `_delta_census` differences against a base; with no base every ΔW is zero,
`live` is empty, and every median returns `None` — an empty cell that would have *rendered as
measured*. Added `_absolute_census` for the contrast the spec actually names.

The aggregator had the matching defect: its verdict was a single expression,
`"moved" if rel and rel > 0 else "unmoved"`, so an absent `median_rel_frob` would have read as
`rel = None` → **`unmoved`** — asserting a comparison against a reference that does not exist. Both
now branch on `absolute`.

### Correction 2 — `behavior/control` was never blocked; I misread my own frozen spec

I had put all five control cells behind Arm-3 training on the grounds that §2.3 states the savings
contrast at budgets {B*/4, B*}. But the §2.3 instrument clause says, verbatim:

> EGL-before-CUDA; **step-0 evals double as the on-chain zero-shot cells.**

The step-0 control eval is a pre-registered cell. Four of the five needed no training run at all,
and the instrument was already built and already parameterized: `n5a_pi0_libero_eval` takes an
arbitrary `--policy`, and the n5a probe had already demonstrated LIBERO/MuJoCo/EGL rendering on the
pg AMI (non-degenerate frames, std≈50). `plenum_control` is the roster loop over it at the frozen
population (LIBERO-Spatial, 10 tasks × 5 episodes). Launched for pi0/pi05 and u3/u4.

What that number is: zero-shot pc_success under **each unit's own** normalization stats, on a suite
no unit was trained on. A near-zero reading for a fresh-expert unit is the floor the savings contrast
is measured *from*, not a failed eval — and it is never a statement about trained control ability.
The scope string travels with the cell so it cannot be quoted as one.

### Correction 3 — "AdamW needs 80 GB" was an assumption about fp32, not a fact

Arm 3 has been blocked all run on `InsufficientInstanceCapacity` across five H100/H200 families. The
80 GB requirement came from AdamW holding an fp32 master copy plus two fp32 moments (~36 GB of
state). **In bf16 the same optimizer holds params 6 + grads 6 + two moments 12 ≈ 24 GB, which fits a
44 GB L40S** — hardware that is available. That is a *precision* choice, not a recipe change: the
optimizer is still AdamW, unlike the `--optim sgd` path (labelled loop-mechanics-only precisely
because it cannot produce a valid U3c). bf16 Adam is ordinary practice. `--dtype` is recorded in the
artifact so the precision is never invisible.

I spent hours retrying instance families while the constraint was in my own formulation.

### Correction 4 — the gemma-2b SAE stream failed its row floor on borrowed stimulus

`plenum_sae_g2b` exited 1: `gemma-2b@L9: only 6101 rows` against the frozen 10k minimum. The harvest
was feeding the text stream `vqa.prompt_fn(r)` — the *mm* streams' short question strings — and ran
out of items. Reusing the mm stimulus was wrong on its own terms: §2.2 names this stream "`gemma-2b`
text". Now harvests wikitext windows (2048 rows each). Requeued behind the G-family quota.

Note the gate worked: it caught a real defect and refused to train an SAE on a tenth of the required
activations. That is the row floor doing its job.

### PG1's own census row is an instrument check, not a placeholder

`pg1|weights/*` and `pg1|geometry/*` were pending because PG1 is the reference and differencing it
against itself is trivially zero. Filling them is worth doing anyway, for a reason that is not
bookkeeping: **if any entry is nonzero, the load/canon path is not deterministic and every other
unit's ΔW has been measuring that instead.** The census now asserts the exact zero rather than
assuming it, and attaches PG1's absolute spectral profile — which is what the N2 base-matrix control
is stated relative to.

### The control cells split in two, and the split was found by measurement

`plenum_ctl_a` (π0, π0.5) exited 1 inside `lerobot-eval`:

> `ValueError: Feature mismatch between dataset/environment and policy config.`

π0_base's **published** config declares the visual features of its own training mix; the LIBERO env
provides `observation.images.{image,image2}` + `state[8]` + `action[7]`. `lerobot-eval` refuses the
pairing, and it is right to — presenting LIBERO observations to a policy wired for different camera
slots would produce a number with no interpretation. The banked U3 config, by contrast, declares
exactly the LIBERO schema (it was built for that arm), so `plenum_ctl_b` (u3, u4) is a legitimate
eval and is running.

This sharpens the §2.3 clause I leaned on. "Step-0 evals double as the on-chain zero-shot cells"
describes step 0 **of a training run** — at which point lerobot has constructed the policy against
the dataset's features, so the pairing is coherent. A published checkpoint evaluated cold is a
different thing. So:

| cell | route |
|---|---|
| `u3`, `u4` | direct zero-shot eval (banked configs are LIBERO-shaped) — running |
| `pi0`, `pi05` | the earliest checkpoint of their training runs, feature-adapted by lerobot |
| `u3c` | the U3c co-training run |

I considered hand-building a feature-adapted step-0 checkpoint for π0 instead, and rejected it: if
`make_policy` re-creates projection layers under a new feature schema, those layers arrive **freshly
initialised**, and the eval would silently measure a partially random policy. A zero from that is
indistinguishable from a zero from the real thing. Not worth the interpretation risk when the
training runs produce a coherent step-0 checkpoint as a by-product.

### Two defects in my own film aggregation, caught before it ran

Worth recording because both are house failure modes:

1. The block referenced a `film_S` dict **that never existed** — guarded by `if "film_S" in dir()`,
   so it would not crash. Every film unit would have reported `incomplete` forever: a status that
   **cannot fail**, which is the exact pattern `memory/feedback_signals_that_cannot_fail.md` is about.
2. I had excluded checkpoint rows from the S loop, which would have computed the film's S with
   *different code* than the grid's — destroying the only property that makes a film point
   comparable to a grid row. They now stay in the loop and the guard moved onto the record write.

The film's design principle, arrived at after these: a checkpoint enters the battery through
`install_unit` as `ckpt:<s3-uri>`, exactly like every roster unit. `plenum_film.py` was named in the
map as an instrument and is now never needed — writing it would have meant a second battery that
could drift from the first.

### Operational: two jobs on one S3 prefix, and why the retry loops caused it

I had three independent retry loops racing for the same 32-vCPU G quota, each burning a 3-minute
sleep on `VcpuLimitExceeded`. One of them launched `plenum_a3_adamw2` at the same moment I launched
it by hand, so **two instances ran the same job writing the same S3 prefix**, overwriting each
other's `metrics.json`. Same code and same args, so the content could not diverge — but the
diagnostic value of the artifact did: I read `policy_dtype: None` twice and could not tell whether
the run was slow or broken. Terminated the later of the two and replaced all three loops with a
single serialized queue worker that retries only the head of the line.

The general lesson for this infra: `pg run` has no interlock against two jobs claiming one
`--s3-prefix`. Until it does, one launcher at a time.

### The control eval works, and u3's floor is real

`plenum_ctl_b` exited 1, but on my extractor, not on the science: lerobot-eval **ran** (u3's banked
config pairs with the LIBERO env) and wrote `overall.pc_success = 0.0` over 50 episodes in 761 s. My
`_pc_success` looked for a top-level `aggregated` block; the real schema nests the aggregate under
`overall`. It asserted rather than defaulting to zero, which is the correct failure for this
particular number — a control cell whose success rate could not be located is not a zero.

**u3 pc_success = 0.0 / 50 episodes** is the expected and meaningful floor: a freshly initialised
action expert cannot complete a LIBERO task, and this is the floor the §2.3 savings contrast is
measured *from*. Re-launched with the real schema, now also banking the per-episode `successes` (a
CI on a mean of 50 Bernoulli episodes needs the episodes, not the mean).

### Arm 2, gemma-2b text stream: trained cleanly, VOID on two gates

`plenum_sae_g2b2` exit=0, 4 cells (2 sites × 2 seeds). The SAEs trained without incident — dead
latent fraction 0.0, FVU 0.117 (L9) / 0.169 (L14), mean block L0 ≈ 79. Then both pre-registered
gates fired:

| gate | L9 | L14 | threshold | verdict |
|---|---|---|---|---|
| `G_dead` | 0.0 | 0.0 | ≤ 0.5 | pass |
| `G_identity` self-consistency | 0.232 | 0.240 | ≥ 0.50 | **fail** |
| `G_behavior` rel. ppl change under patch | 0.288 | 0.360 | ≤ 0.10 | **fail** |

`void_gate = G_identity`, so `gemma-2b|features/L{9,14}/identity` terminate as **VOID under a named
gate** — a terminal state, not a gap.

**The two seeds of the same stream match each other at 0.23 matched cosine.** "Same feature" is not
identifiable on this stream at all, so any emergent-fraction or survival-fraction computed against
that ceiling would have been measuring seed noise. And the reconstruction patch costs 29–36% of
wikitext perplexity (13.05 → 16.81 at L9), well past the 10% behavioural tolerance.

Two things worth naming:

1. **FVU looked fine while identity and behaviour both failed.** 0.117 is a perfectly respectable
   reconstruction by variance-explained. This is REGRAIN's rule — R²/FVU never ranks or validates a
   featurizer — reproduced empirically rather than inherited.
2. **The floor that caught it is the one I added for exactly this reason.** `G_identity`'s *margin*
   test passed (0.232 > 0.15 over a cross-stream 0.0); it was `min_self ≥ 0.50` that failed. The bare
   `same > cross` form of this gate — the version this program started with — would have PASSED a
   stream whose seeds agree at 0.23. Recorded in `memory/feedback_signals_that_cannot_fail.md` terms:
   the ceiling, not the floor, is what did the work.

Caveat on the cross-stream number: this run trained only the gemma-2b stream, so
`cross_stream_cos = 0.0` is degenerate by construction and the margin test is uninformative here.
The VOID rests on the self-consistency failure, which is well defined within the run.

### The expert census landed, and it brought its own positive control

`plenum_census_exp` exit=0. 16 cells: PG1's four VLM components (self-reference) and the action
expert on all four policy units.

**PG1 self-reference — PASS.** `median_rel_frob = 0.0` exactly for lm, vision, projector and
embedding. PG1 differenced against itself is an exact structural zero, asserted rather than assumed,
so the load/canon path is deterministic and every other unit's ΔW is measuring the fine-tune rather
than load noise. The whole census rests on this and it had never been checked.

**The action expert (absolute census; §2.3 "no 'before' exists"):**

| unit | n_mat | median srank | Gaussian band | below band | total ‖W‖ |
|---|---|---|---|---|---|
| π0 | 132 | 90.17 | [349.5, 358.0] | 128/132 | 612.60 |
| π0.5 | 168 | 35.36 | [409.8, 417.3] | 165/168 | 737.78 |
| U3 | 132 | **355.48** | [349.5, 358.0] | **1/132** | 428.37 |
| U4 | 132 | **354.95** | [349.5, 358.0] | **1/132** | 428.38 |

**U3 and U4 have freshly initialised action experts, and the census puts them inside the Gaussian
band while putting both trained experts far below it.** That is a matched control I did not design
into this probe but which validates it: the instrument calls random matrices random. It also means
the trained-vs-untrained expert contrast escapes the N2 confound, because the random expert IS the
matched comparison rather than an analytic band.

The N2 caveat still governs the band claim taken alone: PG1's own LM sits at srank 82.3 against
[509.5, 518.8] with **123/126 base matrices below band** (97.6%, reproducing the 96.8% already on
record from a different matrix set). "Below the Gaussian band" remains a property of trained matrices
in general, so the geometry cells stay census-only and no low-rank verdict is drawn.

Two observations to scrutinise rather than claim:

* π0.5's expert is ~2.5× more spectrally concentrated than π0's (35.36 vs 90.17) on 168 vs 132
  matrices — different expert architectures (π0.5 uses adaRMS conditioning), so the matrix
  inventories are not comparable term-for-term and this is not yet a fact about training.
* U3 and U4's experts are near-identical (355.48 / 354.95; total ‖W‖ 428.37 / 428.38). Expected —
  both are fresh experts from the same construction — and it confirms the N4 design: U3 and U4
  differ in the VLM half only.
* PG1's embedding reads srank 1.2 against a band of [1725, 1729]. Extreme, and almost certainly the
  large shared mean component of an embedding table rather than anything about the install.

Disclosure: this run's absolute bands were drawn with `n_draws=64` while the delta census uses 32
(the unification landed after launch). Every comparison above is absolute-srank against
absolute-band from the same call, so nothing crosses the two; no absolute srank is compared to a
delta band anywhere.

**Second duplicate-launch incident, and the actual bug.** The serialized queue worker I wrote to fix
the first one caused a worse version of it: three `plenum_ctl_b2` instances, 24 vCPU, all writing one
S3 prefix. The bug is a shell idiom:

```sh
grep -vF "$line" "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"     # WRONG
```

`grep` exits **1 when it selects no lines**. Removing the last remaining queue entry produces an
empty file, so `grep` returns 1, the `&& mv` never runs, the line stays in the queue, and the worker
launches it again on the next pass — forever. The first entry was removed correctly (non-empty
result → exit 0), which is exactly why it looked like it worked.

Fixed with `|| true; mv`. The general shape: **an exit-code-gated cleanup step whose success case is
"produced nothing" will silently not clean up.** Same family as a status flag that cannot report
failure, applied to shell plumbing rather than statistics.

### An accidental replication: the forced-choice battery is deterministic across runs

`plenum_agg_ab` exited 1 on the duplicate-bank guard:

> `duplicate bank key ft-tallyqa|vqav2|real and alignment does not disambiguate
> (old_aligned=True, new_aligned=True) — refusing to guess`

The guard was right to refuse. `plenum_fcg_d` turns out to be **complete** (48 keys = 6 units × 4
tasks × 2 conditions), and the six `plenum_fcgu_*` per-unit runs — launched under the belief that
shard D had been reaped — cover exactly the same cells. Two complete, independently executed
measurements of the same 48 cells, on different instances, hours apart.

**They agree.** Key by key for ft-tallyqa:

| key | len D | len T | mean D | mean T | bit-identical |
|---|---|---|---|---|---|
| vqav2 real | 4000 | 4000 | 0.82150 | 0.82150 | yes |
| vqav2 gray | 4000 | 4000 | 0.68950 | 0.68950 | yes |
| textvqa real | 2000 | 2000 | 0.44800 | 0.44800 | yes |
| textvqa gray | 2000 | 2000 | 0.33100 | 0.33100 | yes |
| refcoco real | 1975 | 1975 | 0.24911 | 0.24911 | yes |
| refcoco gray | 1975 | 1975 | 0.24861 | 0.24861 | yes |
| coco real | 1972 | 2000 | 0.58874 | 0.58874 | finite values identical |
| coco gray | 1972 | 2000 | 0.23580 | 0.23580 | finite values identical |

**Six of eight keys are bit-identical; the other two agree on every finite value.** The forced-choice
battery is deterministic across independent runs on separate hardware — an instrument check nobody
designed, obtained free from a bookkeeping collision.

The coco difference is exactly the defect I fixed mid-run: shard D has `len=1972, nan=0` (it DROPPED
the 28 unscorable items) while the per-unit run has `len=2000, nan=28` (NaN in place). Dropping
breaks the positional pairing the paired item bootstrap requires against FLOOR and CEILING, so the
per-unit runs supersede shard D **on alignment**, which is a reason rather than a preference. Shard D
is now excluded by name with that reason in the launcher.

Worth noting what would have happened without the guard: a silent last-writer-wins merge would have
mixed 1972-long and 2000-long arrays for the same cell across units, and the bootstrap would have
paired item *i* of one unit against item *i* of another that is not the same item. The guard cost one
failed job and bought a replication.

### CORRECTION: the forced-choice battery is NOT bit-deterministic

Earlier in this session I wrote that "the forced-choice battery is deterministic across independent
runs on separate hardware," on the evidence of two units (ft-tallyqa, pi0) whose duplicate banks were
bit-identical. **That claim was too strong and it is false.** The strengthened duplicate guard — which
now fails only when two *aligned* banks disagree — caught it on the very next aggregation:

> `duplicate bank key ft-vqav2|vqav2|real: both banks are aligned (n=4000) but their per-item scores
> DIFFER — one cell cannot have two values`

Characterised across ft-vqav2's same-length keys (positional comparison is valid only where the
lengths match):

| key | n | differing | mean A | mean B |
|---|---|---|---|---|
| vqav2 real | 4000 | 2 (0.05%) | 0.95925 | 0.95975 |
| vqav2 gray | 4000 | 11 (0.28%) | 0.81875 | 0.82000 |
| textvqa real | 2000 | 10 (0.50%) | 0.65900 | 0.65600 |
| textvqa gray | 2000 | 6 (0.30%) | 0.39250 | 0.39250 |
| refcoco real | 1975 | 33 (1.67%) | 0.25873 | 0.25823 |
| refcoco gray | 1975 | 36 (1.82%) | 0.26127 | 0.25620 |

The differences are 0↔1 flips on binary forced-choice correctness: items sitting close enough to a
tie that nondeterministic GPU reduction order flips the argmax. ft-tallyqa and pi0 have zero flips,
which is exactly why generalising from two units was a mistake — I sampled the units that agreed.

**A second self-correction inside the same investigation.** The first table I computed showed
`coco_captions` with 752/769 differing items, which looked catastrophic. It is an artifact of my own
comparison: those arrays are different lengths (1972 vs 2000, the NaN-drop defect), so comparing by
index compares shifted positions from the first dropped item onward. The ft-tallyqa check that found
agreement compared *finite sequences*, which is alignment-invariant. coco carries no disagreement
evidence in either direction and must not be reported as if it did.

**What it means for the results.** A 0.05% flip rate moves a cell mean by ~0.0005, one to two orders
of magnitude inside the paired-bootstrap CIs (~0.02–0.05 wide). RefCOCO is the worst at ~1.8% and its
cells are already VOID on the N1 power gate, so no verdict in this program rests on them. **No
conclusion moves.** But that is a measured bound, not a reason to shrug: the resolution is now a
documented precedence (keep the later-listed bank — the launcher orders original shards before
per-unit repair runs, and the repair pass is canonical), the per-cell disagreement is recorded in
`duplicate_disagreements`, and the tolerance **can fail**: >5% of items differing or >0.02 mean shift
stops the run, because that would be two genuinely different measurements rather than float noise.

The sequence worth remembering: I strengthened a guard to stop rejecting benign duplicates, and the
strengthened guard immediately falsified a claim I had just made in the same session. The guard was
worth more than the claim.

## 2026-07-29 — the Arm-3 feasibility gate PASSES; bf16 AdamW runs on a 44 GB card

`plenum_a3_adamw6` exit=0:

```
U3c_feasibility: FEASIBLE
  action_losses: [1.8079770803451538, 1.4142460823059082]
  vl_losses:     [17.041339874267578]
  n_modules_hooked: 477   policy_dtype: bf16   default_dtype: bfloat16
```

The co-train loop takes real LIBERO batches **and** real VQA supervision batches through the policy's
own PaliGemma half, both losses finite, action loss decreasing across the two dry-run steps. **The
§2.3 causal recipe intervention is runnable on hardware that exists.**

The consequence that matters epistemically: the pre-registered pivot `cotrain_loader_infeasible` is
now **unavailable**. It exists precisely for the case where the loader cannot be built — and
feasibility was measured, and it passed. Terminating the U3c cells as VOID-feasibility would convert
a hardware shortage into a scientific finding, which is the move this program spent the entire run
refusing. The intervention has to run, so it is running.

### Six attempts, and what each one actually bought

| # | died at | what it established |
|---|---|---|
| 1 | `state_proj` | fp32 batch vs bf16 policy — the batch needs casting |
| 2 | `action_in_proj` | `noisy_actions` is not in the batch; it is built INSIDE `model.forward` |
| 3 | `action_in_proj` | `set_default_dtype` cannot help: lerobot samples noise with an **explicit** `dtype=float32` |
| 4 | `action_out_proj` | boundary casting works but there are N sites, on both the in and out sides |
| 5 | numpy/bfloat16 in lerobot's logging | **the forward and the loss COMPUTE correctly in bf16** |
| 6 | — | fp32 return value; FEASIBLE |

**The mistake was strategy, not diagnosis.** For four attempts I patched one call site per
45-minute run. The bug class is "an fp32 tensor produced inside library code meets a bf16 Linear",
and its instances are wherever lerobot chose to upcast — not enumerable by reading. A
`forward_pre_hook` on every `Linear`/`LayerNorm` casting to that module's own parameter dtype settled
all of them at once (477 modules). Attempt 5 should have been attempt 2.

### What was NOT done, and why each alternative was rejected

The 80 GB requirement was real for the **fp32** formulation: params 13.2 + grads 13.2 + two AdamW
moments 26.4 ≈ 53 GB against the L40S's 44 GB. Autocast does not help — the master copy and the
moments stay fp32. Freezing the vision tower saves ~5 GB, not enough. An 8-bit optimizer fits but
**changes the optimizer**, which is a recipe change and cannot produce a valid U3c, for exactly the
reason `--optim sgd` is labelled loop-mechanics-only. bf16 was the only route that leaves the
intervention itself intact.

### The disclosure that travels with every U3c number

`precision_deviation` is recorded in the artifact, not only in a comment:

> x_t is interpolated in bf16, not fp32. lerobot/openpi samples flow-matching noise with an explicit
> `dtype=float32`; a bf16 policy cannot consume it, and the fp32 formulation of AdamW needs an 80 GB
> card that has not been obtainable. Precision only — optimizer, mixing ratio and data are unchanged.

This is a genuine difference from the reference implementation. It is a precision choice rather than a
recipe change, and any U3c result must be read with it attached.

### Fleet launched

`plenum_a3_u3c` and `plenum_a3_u3` at 4096 steps (§2.3's matched-budget arm — U3 and U3c at identical
step count, which the spec pre-registers as the disclosed fallback when matched control competence is
unavailable); `plenum_a3_u1calib` queued behind the G quota for the frozen B\* procedure, which also
produces π0's film checkpoint grid and the feature-adapted step-0 policy π0's control cell needs.

### CRITICAL: the VL co-training stream was supervising a newline

Caught 1024 steps into the U3c run, from a number that looked *good*: VL loss **17.04 → 0.0045** in
~256 VL steps. A 3800× drop on a VQA answer-prediction task is not success, it is a broken target.

`vl_batch` built its label mask as

```python
n_prompt = int(prompt_only["attention_mask"].sum(dim=1).max())
labels[:, :n_prompt] = -100
```

and the PaliGemma processor **appends a trailing `\n` after the text**. So the prompt-only encoding is
`[image…][Q][\n]` while the full one is `[image…][Q][ A][\n]` — the newline is last in *both*, so
`n_prompt` overcounts `enc`'s prefix by exactly one and the mask ate the **first answer token**. Most
VQAv2 answers are a single token, so for most rows the only surviving supervised position was the
trailing newline, which the model predicts with near-certainty.

**The §2.3 causal intervention was applying essentially no VL gradient.** U3c would have been U3 plus
a rounding error, and `U3c ≈ U3` — the exact reading that kills H_recipe-causal — would have been an
artifact of this function. The whole interventional claim of Arm 3 runs through these four lines.

This is `memory/reference_paligemma_text_trailing_newline.md`, hit for the third time in this lineage.
The remedy it prescribes is the one now used: locate the answer block by **exact token match** rather
than by arithmetic on lengths, and fail loudly if the processor layout ever changes.

**Why nothing caught it earlier, which is the part worth keeping.** `py_compile` cannot see it. The
pre-registered feasibility dry-run cannot see it: that gate asserts the VL loss is **finite**, and
0.0045 is finite — the gate passed, correctly, on a degenerate target. The N1/N2-style gates all sit
downstream of the measurement. Nothing in the program checked *which positions carry the supervision*.

So the fix is two things, not one:

1. `vl_batch` now locates the answer by exact token-block match and carries a gate that **cannot pass
   on vacuous supervision** — the supervised position count must equal the total answer token count.
2. `plenum_vlcheck` (NEW, CPU-only, no policy, no forward) runs `vl_batch` against the real processor
   and real VQAv2 rows across batch sizes 1/2/4, **decodes the supervised positions back to text**,
   asserts they equal the answers, and asserts explicitly that the supervision is never
   empty-or-newline. Content, not counts.

Stopped the invalid U3c run. U3 and U1-calibration are `cotrain=False`, never touch this path, and
keep running — the confound is specific to the co-training arm.

A note on the shape of this error, since it is the second time today: the *first* sign was a metric
improving faster than it should. Both times (here, and the aligned-duplicate banks agreeing perfectly)
the anomaly was a number that looked *better* than expected, not worse. Suspicion is cheap on a bad
number and expensive on a good one, which is exactly backwards from where it is needed.

### The π0 feature-schema mismatch is structural, and it shows up twice

`plenum_a3_u1c3` (the U1 budget calibration) died with:

> `ValueError: All image features are missing from the batch.`
> batch has `observation.images.{image, image2}`; policy declares
> `observation.images.{base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb}`

This is the **same fact** that stopped `lerobot-eval` pairing π0 with the LIBERO env earlier
(`Feature mismatch between dataset/environment and policy config`), arriving now on the training
side. The published π0/π0.5 declare their own training mix's three cameras; LIBERO supplies two, under
different names. The banked U3/U4 train and eval without complaint because `lacuna_units` built their
configs LIBERO-shaped.

So it is not an incidental bug in one job — it is a property of the units. Recorded because it
explains two failures that looked unrelated, and because it is the reason π0's control cell has to come
from a training-run checkpoint rather than from the published weights.

**Resolution: remap the camera keys.** Adapting the DATA to the policy's declared inputs is what the
reference LIBERO fine-tuning recipe does (agentview → `base_0_rgb`, wrist → `left_wrist_0_rgb`), and
§2.3 defines U1 as "π0 trained on LIBERO", which is not expressible at all without it. The mapping is
derived from the policy's own declared features rather than hardcoded, asserts that the loader never
supplies MORE cameras than the policy declares (silently dropping one would change the observation),
and is recorded in the artifact as `camera_remap`. This is a data-plumbing adaptation, not a recipe
change: no policy weights, optimizer, mixing ratio or dataset content is altered.

### U3 confirms the unified loop does what it claims

`U3 step=512 act=0.8043 vl=None` — `vl=None` is the check that matters. `cotrain=False` genuinely
disables the VL interleave, so U3 and U3c now differ in **exactly one thing**, on one harness. That is
what makes U3c − U3 readable as the recipe contrast §2.3 asks for rather than a harness difference.

### Trained vs fresh action expert, at a matched step (exploratory)

At step 512 of the same loop, same data, same optimizer, same precision:

| unit | action expert | action loss @ 512 |
|---|---|---|
| U1 (π0) | trained | **0.0252** |
| U3 (PG1 + fresh expert) | randomly initialised | **0.8043** |

A ~32× gap. Exploratory (not a map cell), but it is the quantity the §2.3 savings contrast is about:
π0 begins LIBERO action prediction from a far better place than a fresh expert on the same backbone.
It also makes it plausible that B\* lands on a LOW rung of the 2^k ladder rather than at the cap.

**The grid-resolution tension that follows, named now rather than discovered later.** §2.3 films U1 at
"step 0 then every B\*/8", but B\* is not known until the calibration finishes — so the checkpoint grid
has to be chosen before the quantity that defines it is measured. This run saves every 512 steps
(giving the 2^k rungs real checkpoints, which the calibration needs). If B\* comes out at 1024, the
film would want every 128 steps and this grid is 4× too coarse.

This is already pre-registered rather than a gap: §8's threat row reads *"film checkpoint density too
coarse for onset | order statistic undefined | onset defined on the frozen grid; if undefined →
reported undefined (no interpolation)"*. So a coarse grid produces an **undefined onset, reported
undefined** — not an interpolated number. Recording it here so that if the onset does come back
undefined, it is visibly the pre-registered consequence of an ordering constraint and not a silent
failure to look.

An inefficiency worth noting against the same paragraph: this implementation trains U1 to the full
16k cap and *then* walks the eval ladder, so an early B\* saves no GPU time. Evaluating as the run
proceeds and stopping at the first rung ≥ 0.5 would be cheaper. Not changed mid-run — the frozen
procedure's *answer* is identical either way, and restarting an ~8.5 h job to save time on a job
that is already running is not a saving.

### The fixed VL loss is ALSO falling to near-zero, and that is not yet interpretable

U3c with the corrected labels: **9.14 → 0.2836 (step 512) → 0.0362 (step 1024)**.

Against the broken (newline-supervising) run at matched steps — 17.04 → 0.4087 → 0.0045 — the fixed
run sits ~8× higher at step 1024. So this is **not** the newline collapse. But "not the known
degenerate failure" is not "meaningful", and I am not going to accept a number because it beats a
baseline I already know was broken.

0.0362 nats is a perplexity of 1.037: ≈96% probability mass on the correct answer token, for rows the
model has not seen (each VL step draws a fresh random index from the 4,000-row pool, and 256 VL steps
have drawn ≈6% of it). That is implausibly good for VQAv2, where strong models sit around 80%
accuracy. Two readings are consistent with it and they have opposite consequences for Arm 3:

1. **Real, shallow learning.** PG1 is pretrained on multimodal data including VQA-style tasks, so the
   initial 9.14 may be mostly *format* miscalibration (the model knows the answer but not that a bare
   answer token is wanted). Calibrating that would drop CE fast and legitimately. The stream would
   then be teaching format + the answer marginal, which is weak but real supervision.
2. **Something degenerate I have not identified.** In which case U3c's intervention is again nominal,
   and `U3c ≈ U3` would again be an artifact.

**The discriminating measurement is a HELD-OUT VL loss** — the same loss on rows never sampled during
training. If held-out tracks the training-batch curve, reading 1 holds. If the training-batch loss
falls while held-out stays high, the stream is fitting something specific rather than the faculty.

Doing it post-hoc rather than restarting: the checkpoints are already on S3, so a separate job can
load each one and evaluate a fixed held-out split across the whole trajectory. That is strictly better
than a restart — it costs no training time and yields the curve rather than a single point.

Recorded before the answer is known, so that whichever way it lands it is a measurement and not a
rationalisation. Note also that this is the THIRD time in this run that a suspiciously good number was
the thing worth investigating (the duplicate banks agreeing exactly, the newline collapse, this).

### The SECOND VL defect: the answer was in the bidirectional prefix (label leak)

The held-out probe was built to adjudicate whether U3c's near-zero VL loss meant real learning. Before
it ran, the mechanism turned up by inspection, and it is a leak.

PaliGemma is a **prefix-LM**: the prefix (image + prompt) is attended **bidirectionally**, only the
suffix is causal, and which is which is carried by **`token_type_ids`** (0 = prefix, 1 = suffix).
`vl_batch` did this:

```python
enc = proc(text=[prompt + " " + answer], images=...)        # answer lands in the PREFIX
pali(input_ids=..., attention_mask=..., pixel_values=..., labels=labels)   # token_type_ids NOT passed
```

With the answer inside the bidirectional prefix and no `token_type_ids`, **the model attends to the
answer token while predicting it.** The loss measured copying, not answering. Trajectory: 9.14 →
0.2836 → 0.0362 → 0.0119 → 0.0177, converging on the same near-zero regime as the newline bug it
replaced.

**Two distinct defects, one symptom.** First the target was a trailing newline; then the target was
visible. Both produced "VL loss → 0", and in both cases the number that gave them away was one that
looked *good*. I had explicitly written, one entry above, that the fixed run being "~8× above the
broken run" was not evidence of anything — and that was the right instinct, because it wasn't.

**Why the repo already knew this was dangerous.** `text_eval.py` and `recovery_eval.py` both carry
comments saying PaliGemma's training-loss path is deliberately kept OFF because it needs
`token_type_ids`/`labels`. `memory/reference_paligemma_sdpa_wrong_forward` records the same family:
mishandling the prefix-LM mask silently yields a confidently wrong number (ppl 36.8 vs 22.4). The
knowledge was in the repo; the new code did not consult it.

**The fix, and the assertion that was missing.** `vl_batch` is rebuilt on the processor's documented
`suffix=` API, which emits `token_type_ids` **and** prefix-masked `labels`; `token_type_ids` is
forwarded to the model in both the training loop and the held-out probe. And the check whose absence
allowed this:

```python
assert bool((tti[labels != -100] == 1).all()), "supervised positions in the bidirectional PREFIX"
```

**Every supervised position must live in the causal suffix.** Without it, a prefix-LM will grade itself
on an answer it can see, and report success.

**Actions taken.** Killed the run. **Deleted its checkpoints from S3** — leaving them would let the film
battery or the held-out probe read weights trained against a leaked target, which is worse than having
no checkpoints. Relaunch is serialized behind the dry-run gate, and the queue script *refuses* to start
the real run unless the gate exits 0 — a direct fix for my own earlier error of launching jobs on
patches that had not landed.

Third U3c attempt. Two killed for defects that would each have manufactured the arm's headline result.
That is the cost of the frozen conjunction being worth anything: `U3c ≈ U3` is the reading that kills
H_recipe-causal, so an inert or self-answering intervention produces exactly the "finding" the
pre-registration is looking for. A weak intervention cannot be allowed to masquerade as a null.

### The answer-prior reference confirms the leak quantitatively, and sets the expectation BEFORE the rerun

`plenum_vlcheck2` exit=0. Label construction verified against the real processor on CPU: supervised
text is exactly the answer (`['down']`, `['watching']`, `['picnic table']`), `n_sup` = answer tokens +
1 EOS, and **every supervised position has `token_type_ids == 1`** (causal suffix), across batch sizes
1/2/4 — 9 checks.

**The interpretive floor: answer-prior CE = 4.5346 nats** (all-token; first-token 4.0755) over the
same 4,000-row pool the co-training samples, 698 distinct first tokens, top mass ` no` 763 / ` yes` 757
/ `` 531. So a model that simply learns the answer *marginal* and nothing else sits near **4.53**.

Now place the leaked run against it: its VL losses were **0.284 → 0.036 → 0.012 → 0.018** — between
**250× and 380× BELOW the marginal**. Nothing can beat the answer prior by two-plus orders of
magnitude on unseen VQAv2 rows; that would be near-perfect visual question answering from a policy
whose backbone had just been given a fresh action expert. **The prefix-LM leak diagnosis, made by
reading the code, is confirmed by the arithmetic** — and it would have been confirmed even if I had
not spotted the mechanism, which is the point of having a reference level at all.

**What an honest run should look like, written down before it exists** (so the next numbers are judged
against a stated expectation rather than explained after the fact):

| observation | reading |
|---|---|
| initial CE **above** ≈4.5 | expected — PG1 is uncalibrated for bare-answer format |
| falls toward ≈4.5 and plateaus | the stream taught the answer **marginal**; the intervention is weak but real |
| settles meaningfully **below** ≈4.5 (say 2–4) | the stream taught **content**; the intervention has strength |
| drops **far below** ≈1 | suspect a third leak — no VQA learner reaches that on unseen rows |
| does not fall from step 0 at all | the intervention is **nominal**; U3c ≈ U3 would be uninformative |

The held-out probe (`plenum_vlheldout`) measures exactly this curve across the checkpoint trajectory,
against both this prior and the step-0 policy. Its `verdict.generalises` field is the frozen read.

### Infrastructure caveat: `out/` artifacts can be a stale snapshot even on `exit=0`

`plenum_a3_U1_step0` reported `exit=0` with `cells: 0` and no `elapsed_s` — yet S3 holds all eight of
its checkpoints (`00000001`…`00000008`), and the code path that would leave `cells` empty is guarded by
`assert cells or a.calib_eval_only`, which would have failed the job.

The explanation is that `out/metrics.json` on S3 is an **intermediate snapshot**: the final `_w()`
writes raced the instance shutdown, so the last-synced copy predates them. The job log shows the same
truncation (its last flushed lines are the *first* checkpoint's upload).

Consequences, both worth holding onto:

* **The S3 weights listing is ground truth for checkpoints, not the job's own `cells`.** A short job
  that writes and uploads quickly is exactly the case where the artifact lags the work.
* `exit=0` means the runner recorded a clean exit. It does **not** guarantee the artifact is complete —
  which is a second, distinct way this program has been misled by `exit=0` (the first was a
  budget-reaped shard reporting success with 4 of 48 cells).

No measurement is lost here: the eight checkpoints are what this run existed to produce, and the
step-0 control eval reads them from S3.

Separately, and my own process error: I pulled a 202 KB job log into context to diagnose this, which
`memory/feedback_never_poll_big_logs.md` exists to prevent — that note was written after a log-polling
loop filled the laptop disk. Twice today. S3 listings and `metrics.json` are sufficient for every
question I have actually needed to answer.

### The rerun lands in the band I labelled "suspect" — and my threshold was the miscalibrated part

U3c with the prefix-LM fix: **10.21 (initial) → 0.5235 (step 512) → 0.2148 (step 1024)**, against the
answer-prior CE of **4.535**.

By the expectation table I wrote *before* these numbers existed, "drops far below ≈1" was the
**suspect a third leak** row. 0.2148 is far below 1. I am recording that plainly, because the whole
point of writing the table down was to be held to it.

**But the threshold, not the run, is what I got wrong, and the arithmetic says so.** CE is in nats, so
0.2148 nats ⇒ average probability e^(−0.2148) = **0.807** on the correct answer token. A VQA model that
is ~80% accurate and confident produces exactly that. When I wrote "below 1 is suspect" I was
implicitly asserting that a competent model cannot exceed e^(−1) = **37%** average probability on the
answer — which is simply false, and I set the number without doing this multiplication. PG1's own VQA
competence brackets the observed value: 0.5134 generation ceiling (LACUNA) and 0.7747 four-way
forced-choice ceiling (this program, §4.1). So ~81% after format calibration is in range, not beyond it.

**Comparison with the leaked run, at matched steps:**

| step | leaked | fixed | ratio |
|---|---|---|---|
| 512 | 0.2836 | 0.5235 | 1.8× |
| 1024 | 0.0362 | 0.2148 | 5.9× |

The gap widens with training, which is the signature to expect: a leak gets *easier* to exploit as the
model learns to copy, so the leaked curve accelerates downward while an honest one decelerates toward
the model's actual competence.

**What I am NOT doing: swapping the adjudicator.** `memory/feedback_no_post_unblind_rule_swap` forbids
reinterpreting a frozen decision rule after unblinding to flip a verdict, and that rule binds here even
though the table was an informal expectation in a journal rather than a §6 frozen conjunction. So:

* the **adjudicator remains `plenum_vlheldout`**, pre-designated and committed *before* any of these
  numbers existed — held-out CE across the trajectory against both the prior and step 0;
* the threshold correction above is a statement about *my arithmetic*, not about the run's validity;
* the held-out probe can still falsify this reading. If held-out CE sits far above the training-batch
  curve, the stream is fitting sampled rows and the "≈81% competence" account is wrong.

I am flagging the obvious risk: this is the exact shape of a rationalisation — an unwelcome number, and
an author explaining why his own threshold was too strict. The protection is that the test was fixed in
advance and has not moved, and that I have written the falsifying observation down before seeing it.

**Addendum — the fixed VL curve is NON-MONOTONIC, which the leaked one was not.** Step 1536 came in at
**0.659**, up from 0.2148 at step 1024:

| step | leaked | fixed |
|---|---|---|
| 512 | 0.2836 | 0.5235 |
| 1024 | 0.0362 | 0.2148 |
| 1536 | 0.0119 | **0.659 ↑** |

The leaked trajectory fell monotonically toward a floor — copying is uniformly easy, so it gets easier
and never harder. The fixed trajectory bounces, which is what a per-batch CE *should* do at batch size 1
where consecutive random VQA items differ enormously in difficulty (a yes/no question and an
open-ended one are not the same problem). **A leak suppresses that variance; genuine prediction
preserves it.** Supporting evidence for the honest reading, and it is evidence of a kind I did not
anticipate when writing the expectation table — the table looked only at levels, not at variance.

Still not the adjudicator. `plenum_vlheldout` remains the test.

### A trained checkpoint is not an evaluable unit: the processor has to be written too

Three consumers failed on the same missing thing, and it took all three to see it as one cause:

* `plenum_film_U3_*_ctl` — `ProcessorMigrationError: Model requires migration to processor format`
* `plenum_ctl_U1_step0` — the migration ran, **reported success, and wrote no files** (caught by
  `assert (local / "policy_preprocessor.json").exists()`)
* the U1 ladder eval would have hit it next

`policy.save_pretrained()` writes `config.json` + `model.safetensors` and **not**
`policy_preprocessor.json` / `policy_postprocessor.json`. Verified directly: the banked `lacuna_units/U3`
carries both (1218 and 565 bytes) while every checkpoint this program trained carried neither. That is
the whole reason the banked units evaluate and freshly trained ones do not — the fourth instance of
*"a unit built for this pipeline is not interchangeable with a unit this pipeline produced"* (after
LIBERO camera schemas, feature-schema pairing, and normalization format).

**Fixed at the source, not by migration.** The training loop already holds the processor objects —
`pre, post = make_pre_post_processors(policy.config, pretrained_path=src)` — and never recomputes them,
so `pre.save_pretrained(cpath)` records *the processor that was actually used*. Running lerobot's
migration script after the fact tried to reconstruct one and silently produced nothing; the assertion
is what turned that into a failure instead of a wrong evaluation.

**Existing checkpoints backfilled** rather than retrained: 8 U3 + 6 U3c from `lacuna_units/U3`, and U1's
from `lerobot/pi0_base`'s own published processor. This is the same content the fixed trainer now
writes — the processor is the source unit's, unchanged by training — so it is a completion, not a
substitution of one policy's normalization statistics for another's. That distinction is the reason I
did not simply copy some convenient processor in: a control number computed under the wrong
normalization is exactly the plausible-but-wrong value this program keeps catching.

### π0/π0.5 control: VOID under a named instrument gate, measured three ways

`behavior/control/task_native` names **`lerobot-eval`** as its instrument in the map's probe table.
That instrument refuses π0 and π0.5, and it refused them in three independent settings:

| attempt | result |
|---|---|
| cold eval of the published policy (`plenum_ctl_a`) | `Feature mismatch between dataset/environment and policy config` |
| training on LIBERO (`plenum_a3_u1c3`) | `All image features are missing from the batch` |
| eval of a feature-adapted **step-0 checkpoint** (`plenum_ctl_pi0_s0`) | same feature mismatch |

The third corrects a belief I held for several hours. §2.3's clause "step-0 evals double as the
on-chain zero-shot cells" looked like the route around the cold-eval refusal, and it is not: **the
camera remap adapts the DATA at training time — renaming LIBERO's keys to the policy's — which makes
training run, but never changes the CHECKPOINT's declared `input_features`.** The saved policy still
asks for `base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb`. U3/U4 evaluate only because
`lacuna_units` built their configs LIBERO-shaped from the start.

**Terminal state: `VOID / feature_schema_incompatible`**, with all three observations in the cell's
scope string.

Two routes to a number existed and both were rejected:

1. **Edit the checkpoint's declared features** so the eval runs. This is editing a config to make a
   measurement happen, and the resulting number would depend on lerobot mapping cameras by position
   in a way I would not have verified.
2. **Swap the instrument** — evaluate these units some other way. This is precisely what
   `memory/feedback_no_post_unblind_rule_swap` forbids: the instrument was frozen in the map's probe
   table before measurement, and changing it after it returns an inconvenient answer is how a program
   talks itself into results.

A VOID under a named gate is not a smaller result than a number here — it is the correct one. The
finding is real and about the units: **the published VLA policies cannot be presented to the LIBERO
environment at all**, which is a fact about their input schemas, and it is the fourth instance of this
run's recurring lesson that a unit built for a pipeline is not interchangeable with a unit that
pipeline produced.

### Process: a guard only guards what it is chained to

The commit implementing the above shipped an `IndentationError`. `plenum_lint.sh` **did** catch it —
but I had written `git commit` on a separate shell line rather than in the same `&&` chain, so it ran
regardless. Identical in shape to launching `agg_ag` on a patch whose assertion had already failed
in the same command block.

Both times the check existed, ran, and reported correctly; both times it was bypassed by shell
structure rather than by ignoring it. Chaining is the fix, and it is now in the repaired commit's own
message so the next reader sees why.

### B\* is VOID-instrument, and π0's film onset goes with it

`plenum_a3_u1eval3` refused at its **first rung** with the now-familiar
`ValueError: Feature mismatch between dataset/environment and policy config`. U1's checkpoints are
π0-configured, so `lerobot-eval` will not pair them with the LIBERO env — the same fact that VOIDed
π0/π0.5's control cells, now reaching the budget calibration.

**B\* cannot be calibrated**, and the distinction from the pre-registered fallback matters:

* `VOID-budget` (the frozen procedure's branch) asserts the 16k cap was reached **without** crossing
  pc_success ≥ 0.5 — i.e. a claim that π0 did not learn control at that budget.
* What happened is `VOID-instrument`: **no rung was evaluable at all.** The cap was never reached.

Reporting this as VOID-budget would convert a tooling limit into a result about π0's learning, which
is the same error class as terminating the u3c cells as VOID-feasibility would have been. Recorded as
`B_star: {state: VOID-instrument}` with the consequence stated: §2.3's savings are defined at
{B\*/4, B\*} and cannot be computed at the pre-registered budgets; U3 and U3c ran at a matched 4096
steps, which is §2.3's own disclosed matched-budget fallback.

**π0's film onset VOIDs under the same gate.** The order statistic is
`onset(faculty) − acquisition(control)`, and `acquisition` is a pc_success clock. The *faculty* half is
perfectly measurable — the mm battery re-shells the VLM into the PG1 shell and never touches
lerobot-eval — but a difference of two clocks needs both. **u3 and u3c are unaffected**: their configs
are LIBERO-shaped, so their control clocks run (U3's are executing now).

U1's faculty trajectory is still worth having as exploratory content — watching the mm faculties decay
across robot training is the film's whole idea — so its 8-point battery is appended at the *end* of the
queue. It cannot fill the cell, and the cell's VOID does not depend on whether it runs.

**Running tally of what π0's input schema has cost:** its control cell, π0.5's control cell, its film
onset, and B\* — four terminal states from one property of the published checkpoints. That is a real
finding about deployed VLA policies (they cannot be presented to a standard benchmark environment
without re-configuration), and it is worth more stated plainly than four separate "blocked" notes.

### Stated before the data: the matched-budget fallback may be far below control-acquisition scale

U3's first film acquisition point: **pc_success = 0.0000 over 50 episodes** at step 512 (all 50
per-episode outcomes banked, none successful).

Expected at 512 steps, but it prompts an arithmetic check I should have run when choosing the budget.
U3 and U3c trained **4096 steps at batch size 1 = 4096 samples**. Published LIBERO fine-tunes of π0-class
policies run on the order of tens of thousands of steps at batch ≥32 — two to three orders of magnitude
more data. §2.3's cap of 16k steps exists precisely because control acquisition is expected somewhere in
that range, not below it.

So there is a live possibility, recorded now rather than explained later: **all eight of U3's
checkpoints read 0.0**, `acquisition_step` returns `None` ("control never acquired — final pc_success is
0"), and the order statistic `onset(faculty) − acquisition(control)` is **undefined** for u3 and u3c as
well as for π0 — but for a *different reason* than π0's. π0's is an instrument refusal; this would be a
budget genuinely below the scale at which the measured quantity exists.

The frozen rule already covers it (§8 threat row: "onset defined on the frozen grid; if undefined →
reported undefined (no interpolation)"), and `plenum_core.acquisition_step` returns exactly that with
its reason attached. What I want on the record is that if the film onsets come back undefined, the
honest reading is **"4096 samples is too little training for LIBERO control to emerge"**, not "the film
found no consumption-before-acquisition ordering". Those are different claims and only the first would
be supported.

This is also a consequence of the B\* failure compounding: with B\* uncalibrated (VOID-instrument), the
matched-budget fallback had no measured anchor, so 4096 was chosen because it sits on the 2^k ladder and
fits the wall clock — not because anything showed control emerges there.

### The analysis pipeline is deterministic (two independent aggregations, 1054/1054 identical)

`plenum_agg_bk` completed (`exit=0`, stages `forced_choice, generation, census, control`), giving a
second full aggregation of the same banks — different instance, hours later, slightly different code
(the incremental-save additions). Compared cell-for-cell against `plenum_agg_ah`:

```
agg_ah: impossible 100 | VOID 148 | measured 560 | rule_selected_out 217 | pending 29
agg_bk: impossible 100 | VOID 148 | measured 560 | rule_selected_out 217 | pending 29
cells only in agg_ah: 0 | only in agg_bk: 0 | shared cells with DIFFERENT verdicts: 0
```

**Exactly identical, all 1054 cells.**

What this does NOT show: battery determinism. Both runs read the *same banked per-item scores*, so the
0.05–1.8% argmax flips measured earlier were already fixed in the banks. That non-determinism was
measured separately and is recorded in `duplicate_disagreements`.

What it DOES show: **the analysis adds no variance of its own.** Duplicate resolution (which bank wins
a collision), band construction, the label rules, readout routing per faculty, the BH families and the
law fit all resolve identically across two runs. Those are precisely the components most able to differ
silently — a collision resolved by file order rather than by alignment, or a faculty routed to whichever
readout was written last, would show up here as a changed verdict. None did.

This also converts an argument into a demonstration. I had claimed the item flips move no verdict, on
the arithmetic that a 0.05% flip rate shifts a cell mean by ≈0.0005 against CIs of 0.02–0.05. The banks
carrying those flips produce the same 1054 verdicts twice, which is the empirical version of the same
statement.

### A verdict computed from zero comparisons: policy vision cells were FALSE, not merely unsupported

u3c's census returned `vision rel_frob 0.000000 | n=0`. Checking the earlier census shard showed it is
not u3c-specific — **every policy unit** reports zero vision matrices:

| unit | lm | vision | projector | embedding |
|---|---|---|---|---|
| pg1 | 126 | **163** | 1 | 1 |
| pi0 | 126 | **0** | 1 | 1 |
| pi05 | 126 | **0** | 1 | 1 |
| u3 | 126 | **0** | 1 | 1 |
| u4 | 126 | **0** | 1 | 1 |
| u3c | 126 | **0** | 1 | 1 |

`_delta_census` matches keys **exactly** (`k in base`), but a policy checkpoint and the PG1 shell
differ in internal nesting for the same tensors: `vision_tower.vision_model.encoder.layers.0.…` versus
`vision_tower.encoder.layers.0.…`. This is documented on `lacuna_shell.resolve_keys`, which the
install path uses for precisely this reason — the census simply did not use it.

The consequence is worse than a missing measurement. `median_rel_frob` came back `0.0`, and the
aggregator's rule is `"moved" if rel and rel > 0 else "unmoved"` — so **10 cells (5 units × 2 probes)
asserted that the policy vision towers are UNCHANGED, from zero comparisons.** LACUNA measured those
towers as *not* byte-frozen (max|Δ| **0.94** and **1.90**), so the emitted verdict contradicts a known
result of this very lineage.

Fixed two ways: resolve the unit's keys onto the shell's canonical names with the same
compartment-restricted longest-suffix match the install uses (its numeric-address guard is what stops
a short suffix mapping layer 9 onto layer 0), and **assert that a component comparing zero matrices
cannot emit a verdict at all**. The second is the general fix — the first only repairs this instance.

Re-running the census for all five policy units, at the head of the queue.

**Second observation, flagged not claimed.** u3c's action expert reads srank **355.48**, total ‖W‖
**428.38** — versus U3's fresh, untrained expert at **355.48** / **428.37**. Identical to the precision
shown. That is *consistent with* the expert barely moving in 4096 steps, but srank and Frobenius norm
are both dominated by initialisation scale and are poor detectors of a small functional update. The
measurement that would settle it is the relative delta ‖ΔW‖/‖W‖ of U3c's expert against U3's — a
"before" that exists for U3c even though §2.3 correctly says none exists for the expert census in
general. Not run yet; recorded so it is not lost.

### u3c's behaviour lands — and the weight census explains why the contrast will be small

`plenum_gen_u3c` exit=0, P2 anchor passing at rel_diff **6.2e-8**, weights identified by sha
`17536854ffcb75c0`:

| task | real | gray | Δ_perception |
|---|---|---|---|
| vqav2 | 0.7402 | 0.3589 | +0.381 |
| textvqa | 0.5540 | 0.0889 | +0.465 |
| refcoco | 0.2491 | 0.0314 | +0.218 |
| coco_captions | 0.3781 | 0.0120 | +0.366 |

The image path is plainly live — large real−gray gaps on every task, against π0's `consumed` (S=0.000,
Δ_perception=0). But the census says exactly why that is unsurprising, and it sharpens the
budget-scale caveat I recorded before these numbers existed:

* **U3's LM is byte-identical to PG1's** — `rel_frob = 0.000000`. U3 is PG1 plus a fresh expert; its
  VLM half was never touched.
* **U3c's LM has moved 0.35%** — `rel_frob = 0.003502` after 4096 co-training steps.

So the frozen §6 contrast `U3c − U3` is, at this budget, a comparison between *PG1* and *PG1 shifted by
a third of a percent*. Both should retain the mm faculties, because neither has been changed enough to
lose them. If H_recipe-causal comes back unsupported, the supported reading is **"neither arm consumed
anything at 4096 samples"**, not "co-training does not spare faculties" — the latter requires an arm
that actually lost faculties for co-training to have spared.

That is the same limitation reached from the weight side that the acquisition clock reached from the
behaviour side (U3 at 0.0/50 episodes), and both trace to B\* being `VOID-instrument`: with no
calibrated budget, 4096 was chosen because it sits on the 2^k ladder and fits the wall clock. LACUNA's
own π0 comparison had the policy consuming faculties after a full robot-training run — orders of
magnitude more data than this.

**What the u3c row still buys, even so**: it fills 25 map cells with real measurements, it gives the
§6 conjunction a computed value rather than a blank, and the U3c−U3 difference is measurable even if
small. What it will not buy is a verdict on whether VL co-training *rescues* a faculty that robot
training would otherwise destroy — that needs a budget at which destruction happens.

### CONFOUND (mine): the VL co-training stream drew from the battery's own evaluation items

u3c's forced-choice battery:

| task | real | gray | chance |
|---|---|---|---|
| vqav2 | **0.8618** | 0.7570 | 0.25 |
| textvqa | 0.5525 | 0.3540 | 0.25 |
| refcoco | 0.2481 | 0.2613 | 0.25 |
| coco_captions | 0.5892 | 0.2404 | 0.25 |

**0.8618 is above PG1's 0.7747 forced-choice ceiling**, from a unit whose LM has moved 0.35% from
PG1. That is not a plausible gain from a third of a percent of weight change, and the explanation is
a confound I built:

```python
plenum_a3:  vqa_rows, _h = IP.load_items(tasks["vqav2"], 4000)   # VL supervision
plenum_fc:  N_DEFAULT = {"vqav2": 4000, ...}                     # battery evaluation
```

The same call, the same frozen sample. At `cotrain_ratio=4` over 4096 steps the loop draws ~1024 VL
samples — so **u3c was trained on roughly a quarter of the exact items its VQA cell is scored on.**

Consequences, stated rather than buried:

* u3c's `behavior/vqa/{forced_choice,generation}` cells stay **measured** (the measurement is real and
  reproducible) but are flagged `contaminated` with the reason in their scope string.
* **The §6 `U3c − U3` contrast must not be read on the VQA faculty.** U3 never saw those items; the
  comparison is not between two recipes but between a model that trained on the test set and one that
  did not.
* The other three faculties are clean — the co-training stream was VQAv2 only, so textvqa, refcoco and
  coco_captions carry no overlap.

Fixed at source: the supervision now draws a **disjoint slice above** the battery's sample — same
distribution, same size, overlap removed — which is exactly the construction the held-out VL probe
already used to make its own measurement honest. That the probe got this right while the training loop
did not is the useful detail: I reasoned carefully about contamination when *designing a test for
contamination*, and not at all when choosing the supervision stream months of context earlier.

Worth noting what caught it: not a gate, but a number being **better than the ceiling**. Fourth time
this run that a suspiciously good number was the thing worth investigating.

### The vision fix is validated, and the corrected number is not small

First cell out of `plenum_census_fix`:

| π0 vision | before | after |
|---|---|---|
| matrices compared | **0** | **163** |
| keys resolved | — | **437/437** |
| median rel. Frobenius | 0.000000 → verdict `unmoved` | **0.521283** |

**π0's vision tower has moved ~52%** in median relative Frobenius norm from PG1's. The false verdict
said `unmoved`. This is the difference between a cell that lacks support and a cell that asserts the
opposite of the truth — and it lines up with LACUNA's independent measurement that neither policy's
tower is byte-frozen (max|Δ| 0.94 / 1.90).

Worth being precise about how bad the original was. `_delta_census` computed `median_rel_frob` over an
empty key intersection, which returns 0.0, and the aggregator's rule
`"moved" if rel and rel > 0 else "unmoved"` cannot distinguish "measured zero change" from "measured
nothing". Two different states collapsed into the more reassuring one. The general fix — a component
comparing zero matrices cannot emit a verdict — matters more than the key resolution, because the key
resolution only repairs the instance I happened to notice.

The remaining four policy units are measuring now. Their vision cells will replace false `unmoved`
verdicts with real numbers, and `weights/vision` for the policies becomes a genuine census row rather
than an artefact of exact-string matching.

### The corrected vision census, and why a right-looking verdict can still be worthless

| unit | before (0 matrices compared) | after (163 compared) |
|---|---|---|
| π0 | `unmoved` | **0.521283** |
| π0.5 | `unmoved` | **1.064417** |
| U3 | `unmoved` | **0.000000** |

The two trained policies' vision towers moved substantially — π0.5's by **more than its own norm** —
and U3's is exactly zero, which is right: U3 is PG1 plus a fresh action expert and its VLM half was
never touched. The set is internally coherent and agrees with LACUNA's independent max|Δ| 0.94 / 1.90.

**U3's cell is the instructive one.** It read `unmoved` before the fix and reads `unmoved` after. The
verdict did not change — but before, it was *unmoved-from-nothing*, and now it is
*unmoved-from-163-comparisons*. Same string, entirely different epistemic status. Two of the three
false verdicts happened to be wrong and one happened to be right, and nothing in the artifact
distinguished them.

That is the argument for the general guard rather than the key-resolution fix. Resolving the keys
repaired the instance I noticed. The assertion that **a component comparing zero matrices cannot emit a
verdict** is what makes the accidentally-correct case impossible too — and the accidentally-correct
case is the dangerous one, because it never looks wrong.

### The clean run's first VL loss lands in the pre-stated honest band

`plenum_a3_u3run3`, step 512: **vl = 3.893**, against the answer-prior CE of **4.535**.

| run | fix state | step-512 VL loss | vs prior |
|---|---|---|---|
| u3run | newline target | 0.2836 | 16× below |
| u3run2 | prefix-LM leak | 0.5235 | 8.7× below |
| **u3run3** | suffix API + `token_type_ids` + disjoint stream | **3.893** | **0.86× — just below** |

The expectation table I wrote **before any of these numbers existed** read: *initial above ≈4.5 is
expected; plateau near ≈4.5 means the stream taught the answer marginal; ≈2–4 means content; far below
≈1 means suspect a third leak; no fall at all means the intervention is nominal.*

**3.893 sits in the honest band and nowhere near the leak band.** The two broken runs were 7–14× lower
than this at the identical step, which is the quantitative signature of a target that was trivially
available — first a newline, then an answer the model could attend to.

Three things this validates at once:

1. **The answer-prior reference works as an instrument.** It was built to adjudicate a suspicious
   number, and it now certifies a good one. Without it, 3.893 would be an uninterpretable number and
   0.2836 would have looked like success.
2. **The pre-registration held.** I wrote the bands down while the leaked run was still producing 0.012,
   explicitly to stop myself rationalising afterwards, and the clean number landed inside them without
   any adjustment to the bands.
3. **Both defects were real, and both mattered.** A single fix would not have produced this: the
   newline fix alone still left the answer in the bidirectional prefix, and the prefix fix alone still
   left the model training on its own eval items.

This is one checkpoint, not a verdict. The trajectory has seven more points and the pre-committed
adjudicator (`plenum_vlheldout2`, on rows 8000–8256, disjoint from both the battery and the new
supervision slice) has not run. But the first honest reading of this intervention is a number that
looks like supervision rather than like copying.

### Two U3c runs, different VL rows, identical census to six decimals

The clean u3c census (`plenum_census_u3c2`, reading the re-trained unit) returned values **identical**
to the contaminated run's (`plenum_census_fix`, which read the previous publish):

```
lm 0.003502 | vision 0.004487 | projector 0.018955 | embedding 0.001681   — both runs
```

Ninth suspiciously-identical number this session, so it was checked rather than accepted. **The publish
is verified correct by ETag:**

| object | ETag | time |
|---|---|---|
| `lacuna_units/U3c/model.safetensors` | `3da37d7a…-961` | 09:05:16 |
| u3run3 step-4096 checkpoint | **`3da37d7a…-961`** | 08:56:27 |
| u3c step-512 checkpoint (contrast) | `ec744e6a…-961` | 08:24:52 |

Byte-identical to u3run3's final checkpoint and distinct from its own earlier checkpoints, so the unit
holds the clean weights and the two censuses genuinely read different objects.

**Most likely explanation, and it is itself informative.** Both runs used the same LIBERO data, the same
seed and the same order, so their *action* gradients are identical; they differ only in which 4000 VQA
rows supervised the VL interleave. If the VL stream's contribution to the PaliGemma half is small
relative to the action training's, the per-component median relative Frobenius norms would be
insensitive to which rows were used — which is what six-decimal agreement says.

That is consistent with, and independent evidence for, what §6 already records: **at 4096 steps the
co-training is a weak intervention.** It moved the VLM half by 0.35% (LM) and 0.45% (vision) in total,
and swapping the entire supervision set does not perceptibly change even that.

**What cannot now be checked:** u3run2's weights are gone. u3run3 wrote the same step numbers to the
same film prefix, and the archive-before-overwrite fix landed *after* u3run3 launched (`superseded
archive: null` in its artifact). A direct weight-space diff between the two runs is therefore
unavailable — the fix exists for the next occurrence, not this one.

### RETRACTION: the "VL stream barely moves the PaliGemma half" reading was a rationalisation

The entry above explained the identical u3c census as *"the VL stream's contribution to the PaliGemma
half is small, so swapping the supervision set does not perceptibly change it"* — and called that
"independent evidence" that the co-training is a weak intervention. **That is withdrawn. The real cause
is that the battery measured the old weights.**

Timeline, from S3 object timestamps and the drainer log:

| time | event |
|---|---|
| 08:56 | `u3run3` writes its final checkpoint and reaches terminal STATUS — its **in-job publish had failed** |
| 08:59 | the dependency gate sees that STATUS and launches `fc_u3c2`, which syncs `lacuna_units/U3c` |
| 09:05 | I publish the clean weights manually from the control plane |

So the battery read u3run2's contaminated weights. Every cell being bit-identical was not a fact about
the intervention; it was the same model measured twice. The ETag check confirmed the *publish* was
correct, which is exactly why the identity looked mysterious rather than trivial — I verified the wrong
link in the chain and treated the remaining puzzle as a result.

**Two errors, and the second is worse than the first.**

1. The gate depended on the producing job's STATUS rather than on the artifact its consumers read.
   A job being "done" does not mean the artifact was updated — least of all when the publish step is
   the thing that failed. Fixed: the gate now also requires the unit's `model.safetensors` to be newer
   than the job's STATUS.
2. **I explained an anomaly instead of checking it, and wrote the explanation down as a finding.** The
   explanation was even plausible and consistent with §6. What killed it was comparing the launch
   timestamp to the publish timestamp — two numbers I had not looked at because the story already
   hung together.

`§6`'s claim that the co-training is weak at this budget still stands, but on its *original* evidence
(u3c's LM moved 0.35%, U3's is byte-identical to PG1) — **not** on the identical-census argument, which
is now known to be an artifact.

Battery requeued as `*_u3c3` against the ETag-verified unit. Tally: five of ten defects this session
presented as numbers that looked better or more interesting than they were, and this one presented as a
*finding about the intervention* that I had already begun building on.

### The retraction is confirmed, and the stale window was worse than uniformly stale

`plenum_text_u3c2` returned values that **differ** from the earlier u3c text row:

| axis | u3c2 | u3c (old) | Δ |
|---|---|---|---|
| rfp_cloze | **70.50** | 67.45 | +3.05 |
| mmlu_cloze | 30.54 | 31.58 | −1.04 |
| wikitext ppl | 26.1792 | 25.9377 | +0.24 |
| mmlu_mcq | 24.68 | 24.63 | ≈0 |

So the two U3c runs **do** differ measurably. That is positive confirmation of the retraction above: the
identical forced-choice and census numbers were stale-weight artifacts, not evidence that the VL stream
barely moves the model. Swapping the supervision set changes RFP-cloze by 3 points.

**And the window was worse than uniformly stale.** Launch times against the 09:05:14 publish:

| job | launched | weights it synced |
|---|---|---|
| `fc_u3c2` | 08:59:07 | old (u3run2) |
| `gen_u3c2` | 09:00:53 | old |
| `text_u3c2` | 09:03:27 | **new** (its sync ran after dependency install) |
| `ctl_u3c2` | 09:05:14 | **new** |

The battery **straddled** the publish, so the u3c row would have mixed cells from two different models —
worse than a uniformly stale row and far harder to detect, because no two cells would obviously
contradict each other. Nothing in the artifacts would have flagged it: each job records the unit URI it
read, and all four read the same URI.

All four are discarded and requeued as `*_u3c3` behind the artifact-freshness gate. The general lesson is
narrow and worth keeping: **when a consumer syncs a mutable artifact, the launch time is not the read
time** — install and download latency put the actual read minutes later, so a "wait for the producer"
gate has to compare artifact timestamps, not job events.

### CORRECTION: "above the ceiling ⇒ contamination" was too strong

With the disjoint supervision stream and the freshness gate both in place, u3c's clean forced-choice
row:

| task | clean (u3c3) | contaminated | PG1 ceiling |
|---|---|---|---|
| **vqav2** | **0.8460** | 0.8618 | **0.7747** |
| textvqa | 0.5470 | 0.5525 | — |
| refcoco | 0.2491 | 0.2481 | — |
| coco_captions | 0.5832 | 0.5892 | — |

**Removing the overlap cost 1.8 points and VQAv2 is still 0.071 above PG1's ceiling.** So the inference
I drew from 0.8618 — *"above the ceiling, therefore contaminated"* — was too strong.

What is true: the overlap was **real** and verified by code inspection, not by the number.
`plenum_a3` called `load_items(vqav2, 4000)` and `plenum_fc`'s frozen count for vqav2 is 4000 — the same
call, the same items, ~1024 of them drawn during training. Fixing it was right, and it moved the
measurement.

What is not true: that the overlap explained the ceiling exceedance. **Most of it is legitimate.** U3c
received VQA supervision — on rows 4000–8000, disjoint from everything evaluated — so it *should* beat
un-fine-tuned PG1 at VQA. Exceeding a ceiling that represents "the base model's ability" is the expected
outcome of task-specific fine-tuning, and the label rules already carry an `exceeds_ceiling` disclosure
for exactly this case.

So the corrected accounting of that 0.087 exceedance: **≈0.016 was contamination, ≈0.071 is transfer
from co-training on disjoint VQA data.**

The methodological point is the one I keep relearning today: **the anomaly was real and my explanation of
it was wrong.** A number above a ceiling is a signal that something needs explaining, not evidence for
the first mechanism that would explain it. I acted on the first mechanism (correctly — the overlap
existed and had to go) while also *believing* it was the whole story, and only the post-fix number
showed the split.

### The adjudicator died on a missing import

`plenum_vlheldout3` exit=1: `ModuleNotFoundError: No module named 'lerobot'`, raised inside
`load_policy_for` — after syncing an 8GB checkpoint. The probe instantiates the policy class the
checkpoint names, so it needs the same stack the trainer does, and lerobot is not on the AMI. Installs
`lerobot[pi]` now (no LIBERO/EGL: this job runs a text+image forward, never an env rollout).

Arm 3's pre-committed adjudicator failing on one line of setup is the cheapest possible failure and the
most irritating — nothing to do with the science. Requeued at the head as `vlheldout4`.

### THE ADJUDICATOR REPORTS: the co-training teaches something that generalises

`plenum_vlheldout5`, held-out VQA CE on rows **8000–8256** — disjoint from the battery's 0–4000 and the
supervision's 4000–8000, so leakage is impossible by construction, not by threshold:

| step | held-out CE (256-row mean) | × prior (4.6485) |
|---|---|---|
| **0** (U3, pre-co-training) | **1.7050** | 0.367 |
| 512 | 0.9307 | 0.200 |
| 1024 | 0.7872 | 0.169 |
| 1536 | 0.7392 | 0.159 |

**Held-out CE falls monotonically, 1.705 → 0.739: a 57% drop on rows the model never saw.** The VL
stream is not inert. Whatever it teaches transfers off the training slice.

Precision about what this does and does not establish:

* It **does** establish that the §2.3 intervention has strength — the thing two earlier runs failed to
  do for two different reasons (a newline target, then an answer in the bidirectional prefix).
* It does **not** establish `H_recipe-causal`. That hypothesis is about whether co-training spares
  faculties U3 loses, and at this budget U3 loses none (its LM is byte-identical to PG1). A live VL
  stream and a live *sparing effect* are different claims.
* Unlike the training-loss trajectory, this is a **256-row average**, which is the estimator the prior
  was built to be compared against. My earlier readings of single-item losses — both the alarm at 0.036
  and the reassurance at 3.893 — were over-interpretations of individual draws.

**A band of mine is corrected.** The pre-recorded table said *"far below ≈1 ⇒ suspect a third leak"*, and
the held-out CE reaches 0.739. But step 0 is already **1.705** — PG1 has real VQA ability before any
co-training, so the trajectory never started near the marginal. The band was calibrated on an absolute
level when the discriminator that actually works is the held-out *design*: rows the model cannot have
seen. Second miscalibrated level-threshold today (the first assumed a competent model cannot exceed
`e^(−1)` = 37% average probability), and both times **the structural test held while the heuristic did
not.**

The lesson I want kept: build the test that cannot be fooled, not the threshold that flags suspicion.
The threshold was wrong twice and cost two rounds of doubt; the disjoint-rows construction has been
right every time it was consulted.

---

## 2026-07-31 — a 25.6-hour stall in which nothing ran, and what it was made of

The user asked what I had been waiting for. The answer, from the artifacts: **nothing.**

| time (CST) | event |
|---|---|
| 07-30 11:14:41 | `plenum_agg_close2` finishes — `pending = 8` |
| 07-30 18:58 | commit `b78cb93`, the launcher fix that takes those 8 cells to 0 |
| 07-30 18:58 → 07-31 12:52 | **nothing** |
| 07-31 12:52 | first write since — the probe launched after the user asked |

Objects written under `results/` in that window: **4**, all four from the job started after the
question. Zero instances, zero GPU-h, zero CPU-h. The fix that closes the map was written, committed,
and never launched, while `plenum_close_watch.sh` sat on an S3 prefix nobody was going to write and I
read its silence as "still running." I reported "going well" twice inside that window.

**This is the defect class this program had already named twice, applied to myself.** `§4.5`'s
stale-STATUS entry and `memory/feedback_signals_that_cannot_fail.md` both say the same thing: name the
observation that would make the signal report FAILURE. A watcher on an unwritten prefix has none —
*nothing happening* and *working fine* produce the identical observation. I wrote that lesson into the
code and then committed the error at the process level.

It recurred within the hour. The relaunch went into `plenum_agg_final2`, a prefix that already held a
**two-day-old** `STATUS`; the waiter read that stale `exit=0` seconds after launch and reported success
for a job that had just started. Caught only because the instance was cross-checked against the STATUS
— the same cross-check `plenum_finish.sh` documents in its own header comment, which is where the
warning I ignored was written.

**Repair, committed:** `infra/aws_pg/pg_alive.sh` makes idleness loud. It exits **1** with
`VERDICT: IDLE` when no pg instance is running, so "no news" cannot be reported as "fine"; it prints
artifact age per prefix; and it flags a `STATUS` older than its own `job.log`. It would have printed
IDLE for all 25.6 hours.

### The cost was recomputation, not compute

The aggregation ran **11 times** (`agg_aa` … `agg_close3`), each ~2–3 h, because its expensive stage is
corpus CIDEr at 200 bootstrap resamples — *a deterministic function of banks that had stopped changing.*
Every defect found in those 11 runs lived in code that executes **after** CIDEr, so each one paid the
full recomputation to reach a downstream line. A forced-choice-only run (no CIDEr) reproduced the same
verification in **10 minutes**. The rule that follows: iterate on the cheap path, run the expensive path
once. Of the ~48 hours, roughly 25 h were measurement and ~20 h were identical arithmetic.

### The stall's one dividend: a defect that would have suppressed the Arm-3 contrast

The 10-minute probe immediately surfaced something the eleven slow runs had carried the whole time.
The contamination stamp keyed on the **cell id**, not the weights:

```python
for _ro in ("forced_choice", "generation"):
    _cid = PM.cell_id("u3c", f"behavior/vqa/{_ro}")
    if _cid in records: records[_cid]["contaminated"] = True
```

But the contamination had been *fixed at source*. The re-trained U3c supervises rows [4000,8000) while
the battery evaluates [0,4000) — disjoint by construction — and `plenum_fc_u3c3` / `plenum_gen_u3c3`
both resolve to that clean shard (`6b930e59ce8ca3c2`), and are the **only** u3c source in the pool (no
u3c row appears in either duplicate list). So the stamp was asserting a disclosure written for a
superseded run over the run that replaced it, and its scope text — *"U3c−U3 must not be read on this
faculty"* — would have suppressed the §6 contrast on **the one faculty Arm 3 intervenes on**.

The numbers make the near-miss concrete: contaminated **0.8618**, clean **0.8460**. The overlap was
worth **0.0158**. The remaining **+0.0645 over PG1's 0.7815 ceiling** is not an artifact — it is the
thing that needs explaining, and the unconditional stamp would have thrown it away as known-bad.

Fixed by resolving each shard's U3c weights from its sibling `metrics.json`, with unknown provenance
failing loud rather than defaulting either way: guessing "clean" would hide a real leak, guessing
"contaminated" would discard a real result. Same shape as the census guard that refuses to call a cell
`unmoved` from zero compared matrices — **a verdict must not be emitted from absent evidence.**

### Retraction of a process claim

Two status reports of mine inside the stall window ("it's going good") were not supported by any
observation and are withdrawn. The measurement record is unaffected — no number in this journal or the
result doc came from that window, because nothing ran in it.
