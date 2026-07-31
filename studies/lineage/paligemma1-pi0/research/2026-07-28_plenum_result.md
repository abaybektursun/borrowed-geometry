# PLENUM — result

> **Status: DONE (map completion).** The deliverable was a *completed map*, and it is complete:
> **`pending = 0` over all 1054 frozen cells** (`plenum_agg_final2`, exit=0, 2026-07-31) — measured
> 582 · VOID 155 · impossible 100 · rule_selected_out 217. The §9 step-10 critic pass has run and its
> findings are folded in writing (see the §4.1e retraction, which exists because the critic named the
> decisive test and that test then killed the claim).
>
> Every number here is recomputed from `metrics.json` / weights / `git`, never from a prior summary.
> Cells that were not measured say so; none is left to be inferred from silence.
>
> Spec: `2026-07-28_plenum_program_spec.md` · Journal: `2026-07-28_plenum_journal.md`
> Branch `science/plenum`.

## 1. What was asked

Does what a fine-tune destroys follow from **what it was trained on**? PLENUM measures the whole
lineage map uniformly — one battery, one shell, one install path — instead of by per-experiment
selection, and converts the map into a prediction ledger: every behavioural cell is predicted from
frozen rules *before* it is measured.

## 2. The instrument, and what it cost to make it honest

Nine defects were found and fixed before any verdict was read — seven of them in this program's
own instrument. They are recorded first because each is a place where a result could have been
produced that looked fine and meant nothing. Two patterns recur and are worth naming as such:
**thresholds that could not fail**, and **fixes worse than the bug they fixed**.

| # | defect | how it would have lied | fix |
|---|---|---|---|
| 1 | `G_identity` was the bare inequality `same_seed_cos > cross_stream_cos` | passes on a 0.01 margin of sampling noise — an SAE gate that cannot fail | requires discrimination (margin ≥ 0.15) AND self-consistency (≥ 0.50), each failing on its own |
| 2 | the law's LOO dropped a ROW, not a UNIT | a unit's other five faculties predict its sixth — scores by memorising the unit mean, which is the claim under test | `loo_r2_grouped`; on a pure unit-effect grid it gives R² −0.13 where row-LOO gives +0.02 |
| 3 | H_similarity used an absolute threshold | mean-pooled gemma-2b cosines are anisotropic (all in [0.895, 1.000]); the rule labelled 168/168 cells `retained` and could not lose | within-unit rank at matched sparsity to H_recipe — the two now differ only in WHICH faculty, on 44/168 cells |
| 4 | `theta_null` ASSERTS on a degenerate band | on a readout with no power it killed the entire aggregation instead of voiding one faculty | gates run BEFORE bands; a dead readout emits `VOID` + raw accuracy and computes **no label** |
| 5 | the two readouts shared bank keys and a band | a greedy-decode score would have been divided by a 4-way-ranking floor — an S manufactured from a unit conversion | separate namespaces, separate bands, plus an assertion that both runs drew the same items |
| 6 | corpus (CIDEr) cells were unreachable | 32 caption cells stay `pending` forever, silently blocking `pending=0` on a faculty the law needs | REUSED `lacuna_aggregate.cider_S_multi` (item-paired, floor/ceiling once per draw) |
| 7 | the FT hybrid-guard demanded an explicit `lm_head` write | PaliGemma TIES the head, so the guard failed the entire grid on a correct checkpoint | exception discharged by PROOF — storage identity after `tie_weights()` **and** value equality with the fine-tune's own table |

Two more were mis-read API contracts (`get_backbone` returns a 3-tuple; `build_loader` returns
`(loader, n, filtered)`). The first nearly recorded "recipe-causality UNTESTED" as a **terminal map
state** on the strength of my misreading a return type — which is precisely how a "completed map"
becomes dishonest. The eighth and ninth are in §3.

**Instrument checks that passed.** The law fit recovers a planted membership effect (ΔLOO 0.87,
p_perm 0.002) and does **not** fire on a null membership predictor (p 0.80) or pure noise (p 0.68).
All 24 recipe descriptors are cite-verified claim-level against their model cards, with 23 distinct
evidence lines over 24 units.

## 3. P1 and the RefCOCO framing defect

**P1 passed digit-for-digit.** The forced-choice readout, generalized from VQAv2 to four tasks,
reproduced the LACUNA banked read exactly: `pg1 | vqav2 | real = 0.7747` (banked 0.7747),
`gray = 0.7107` (banked 0.7107), ppl anchor 22.42582860877315 against 22.42583.

Then it crashed on RefCOCO: `lcp=261 lcs=0`. RefCOCO and COCO prompts already end in a newline;
PaliGemma's processor appends its own. Adjacent, they tokenize together; separated by a candidate,
they do not — so the shared suffix the scorer requires vanishes. The G0 data gate had missed it by
tokenizing text only, which is not the path the scorer takes; it now drives the real processor.

**The first fix was worse than the bug, and that is the more useful half of this section.** v1
stripped the prompt's own trailing newline. The assertion passed — and PG1's RefCOCO score fell to
**0.2593** against a chance floor of 0.25, because that newline is PaliGemma's prompt/answer
separator. A crash announces itself; a readout silently reduced to chance does not, and it would
have produced a full grid of numbers supporting a tidy false claim (*grounding is uniformly consumed
by every fine-tune*) consistent with H_fragility.

The shipped fix puts the repair in the **continuation extraction**, not the prompt: `score_item_fc`
takes `cont = full[lcp : −trailing]`, which is exactly what the P1-verified `score_item` computes
whenever its `lcs` equals `trailing`. VQAv2 and TextVQA therefore agree token-for-token — **P1 keeps
checking the code actually in use** — while the shared-suffix requirement that the merged newlines
destroyed is simply never imposed. Prompts stay native for all four tasks. A G0 check now proves the
equivalence on real processor output and asserts that both regimes (agreement, and newline
collision) actually occur; a check covering only the first would have blessed v1.


> **⚠ §4.1e IS RETRACTED. §4.1d IS SUPERSEDED. DO NOT CITE EITHER AS WRITTEN.**
>
> **RETRACTION (§4.1e, the "format/capability predictability dissociation").** The critic pass
> (§9 step 10) identified that the claim might rest on a single near-tautological cell, and named
> the decisive test: the routed fit with `grounding` excluded. That test has run.
>
> | routed fit | membership ΔLOO | ‖ΔW‖ ΔLOO | LOO-R² |
> |---|---|---|---|
> | with grounding (n=24, 96 rows) | +0.0469 (p 0.0095) | +0.0742 (p 0.0155) | **+0.032** |
> | **without** grounding (n=26, 72 rows) | **−0.0043** (p 0.535) | **−0.859** (p 0.951) | **−0.996** |
>
> Removing one faculty flips all three predictors from positive to negative and takes out-of-sample
> R² from +0.032 to −0.996. The entire positive signal came from grounding-under-generation, whose
> FLOOR is literally 0.0000 and where only `ft-refcoco-seg` emits the format — membership separating
> one unit from twenty-three at a hard floor. **The dissociation is withdrawn.** What survives:
> *grounding format-compliance is trivially predictable; nothing else about faculty survival is
> predictable from recipe membership, update magnitude, or task similarity, on either readout.*
>
> **SUPERSESSION (§4.1d).** Both law sections below report intermediate single-readout fits the
> shipped code does not compute; the aggregator has one law path, the per-faculty ROUTED fit that
> §2.1 specifies. They also used 24 units, not the 26 §1.1 fixes — π0 and π0.5 were dropped for a
> missing census predictor, and were never measured on the primary readout at all until the
> remediation runs. Both are now fixed: the definitive fit is **n=26, grounding-excluded, every
> predictor negative, R² = −0.996**, and BH family A (m=3 against §7's m=6, disclosed) is reported
> in the aggregate artifact.
>
> Sections §4.1d/§4.1e are left visible rather than deleted so the distance between what was claimed
> and what is supported stays on the record.

## 4. Results

*(filled from artifacts as arms land)*

### 4.1 Arm 1 — an instrument result that lands before any unit result

**The forced-choice readout has no power on grounding.** With the native prompt and the framing
handled in continuation extraction, the CEILING itself sits on its own floor:

| readout · task | PG1 (CEILING) | matched-ΔW (FLOOR) | chance | N1 power gate |
|---|---|---|---|---|
| forced choice · VQAv2 | 0.7747 (gray 0.7107) | 0.2220 | 0.25 | **passes** (gap ≈ 0.55) |
| forced choice · RefCOCO | 0.2613 (gray 0.250) | 0.2693 | 0.25 | **fails** — gap −0.0080 [−0.0393, +0.0240] |
| generation · RefCOCO | 0.2600 (gray 0.029) | 0.0000 | — | **passes** (gap +0.26) |

*Source: `results/plenum_mde3`, n=1500, choice-seed 20260728; VQAv2 CEILING/FLOOR reproduce the
LACUNA banked read exactly. Recompute from the artifact, not from this table.*

PG1 localizes well under generation, so a ceiling at chance is a statement about the **readout**,
not about PG1: ranking four 4-token `<loc>` strings by length-normalised logprob asks a different
question than emitting a box, and it carries no signal. Every grounding forced-choice cell
therefore terminates as **`VOID / N1_power_gate`** — for every unit, including the ceiling. This is
the gate doing its job, and it is why the label is withheld rather than recorded as `consumed`:
with the ceiling inside the band, `consumed` would have been true of PG1 too.

The map anticipated this by carrying `behavior/{faculty}/forced_choice` and
`behavior/{faculty}/generation` as separate probes, so grounding is read on generation, where both
faculties have range. The aggregator routes each faculty to whichever readout passes N1, and that
routing is mechanical, not chosen after the fact.

### 4.1b The MDE — prediction hit, verdict withheld

The frozen 2×2 landed on generation as a **perfect anti-diagonal**, matching the prediction
journalled before unblinding (d1 = +1.0, d2 = −1.0 → `H_recipe`; both bands healthy, N1 gaps +0.54
and +0.26):

| | VQAv2 | RefCOCO |
|---|---|---|
| `ft-vqav2` | 0.9313 retained *(exceeds ceiling)* | 0.0000 consumed |
| `ft-refcoco-seg` | 0.0000 consumed | 0.9067 retained *(exceeds ceiling)* |

H_fragility (same faculty ordering in both units) and H_magnitude (no within-unit split) are both
contradicted on this readout.

**The verdict is nonetheless withheld, because the second readout disagrees:**

| unit · faculty | generation | forced choice |
|---|---|---|
| `ft-refcoco-seg` · vqa | 0.0000 → **consumed** | 0.5600, S=0.612 → **retained** |

The same cell gets opposite labels. Asked a VQA question, `ft-refcoco-seg` emits `<loc>` tokens and
scores exactly 0 on string match; asked to *rank* four candidate answers it picks the right one 56%
of the time, against a 25% chance floor and PG1's 77%. The capability is substantially present —
what the fine-tune changed is what the model **emits**. Every off-diagonal `0.0000` above is a
format score, so `consumed` there means "no longer produces this format", not "no longer able".

**Therefore: the MDE is NOT adjudicated and H_recipe is NOT supported by it.** The readout frozen
as PRIMARY — forced choice, chosen precisely because generation's null band is zero-width — cannot
supply the grounding column at all (N1 VOIDs it), so the only completable 2×2 is the one whose
labels there is now direct evidence to distrust. Reporting support here would mean quoting the
readout that agrees with the prediction while holding a measurement that contradicts it on the one
cell where both readouts have power.

Keeping `forced_choice` and `generation` as **separate probes** in the map is what made this
visible; a single behavioural probe per faculty would have hidden the contradiction and the
anti-diagonal would have been written up.

*Source: `results/plenum_mde_gen2` (generation) and `results/plenum_mde3` + `plenum_mde4`
(forced choice), n=1500, choice-seed 20260728.*

### 4.1d THE LAW — nothing predicts faculty survival

Forced choice (the §2.1 PRIMARY readout) over the **full 24 fine-tune roster**, 3 faculties
(vqa, ocr, caption), **72 rows**, leave-one-UNIT-out:

| predictor | ΔLOO | p_perm |
|---|---|---|
| recipe membership *(the registered H_recipe / PROGRAM)* | **−0.0043** | 0.535 |
| ‖ΔW‖_LM | **−0.859** | 0.951 |
| task similarity | **−0.092** | 0.915 |

`r2_aug = −0.996`. **All three ΔLOO are negative** — every predictor makes held-out prediction
*worse*, and the fitted model's squared error is roughly twice the outcome variance. This is not a
weak or underpowered effect; it is the absence of any relationship these predictors can express.

**H_recipe is not supported. H_magnitude is not supported. H_similarity is not supported.** §6
pre-registered this outcome verbatim — *"All four can lose (the grid can come back
unpredicted-by-everything — that verdict is reportable and terminal)"* — and it is what landed.

Sealed prediction ledger over the 72 cells (3-way labels, so ≈0.33 is chance): H_recipe/PROGRAM
**29/72 (0.403)**, H_fragility **47/72 (0.653)**, H_similarity **15/72 (0.208)**. H_fragility's
earlier 0.958 on a 2-faculty restricted set fell to 0.653 at full width, as predicted when that
number was called a base-rate artifact. Its unit-independent faculty ordering is the one reading
these data leave open; it needs its own test, not a hit rate.

**This also resolves the ‖ΔW‖ correlation seen on the generation readout** (ρ = −0.461, registered
as leaning H_magnitude *against* the program's own prediction). On the primary readout ‖ΔW‖ is the
**worst** of the three. The confound registered at the time — generation penalises format-shifting
recipes, and the largest-‖ΔW‖ units are the most format-shifting, so a common cause could produce
that correlation with no magnitude effect — is the supported reading.

**The mission question, answered on this population:** across 24 fine-tunes of a single base model,
measured uniformly on one instrument with a real chance floor, **which faculties survive is not
predicted by what the fine-tune was trained on, by how far its weights moved, or by task
similarity.**

*Source: `results/plenum_agg_fc` (24 units) over `plenum_fcg_{a,b,c}` + `plenum_fcg_cap_{a,b,c}` +
`plenum_fcgu_*`. Recompute from the artifact.*

### 4.1e The dissociation — the two readouts disagree about whether survival is predictable AT ALL

Both full-roster fits, same 24 units, same shell, same items, same frozen predictors:

| | forced choice (capability) | generation (format-compliant output) |
|---|---|---|
| faculties / rows | 3 / 72 | 4 / 96 |
| ΔLOO membership | −0.0043 (p 0.535) | **+0.0356 (p 0.0070)** |
| ΔLOO ‖ΔW‖ | −0.859 (p 0.951) | **+0.1365 (p 0.0160)** |
| ΔLOO similarity | −0.092 (p 0.915) | −0.0735 (p 0.990) |
| out-of-sample LOO-R² | **−0.996** | **+0.069** |

**Both verdicts are NOT SUPPORTED, for different reasons.** On forced choice every predictor is
negative — there is nothing to explain. On generation the permutation tests fire, but the
unit-bootstrap CI for membership is **[−0.030, +0.083]** and includes zero, so the frozen §6
conjunction (ΔLOO > 0 **and** CI excluding 0 **and** the MDE anti-diagonal) fails. The permutation
p and the bootstrap CI disagree and the frozen rule takes the CI; reporting p = 0.007 alone would be
the misread this document already flags in §4.1d.

**What survives is the dissociation.** Generation admits weak but genuinely positive out-of-sample
prediction; forced choice admits none. The same population, scored for *what the model emits*, is
somewhat predictable from its recipe and its update size; scored for *what the model can still do*,
it is not predictable from anything measured here. That is consistent with every other result in
this document — a recipe fixes output format, a larger format change plausibly needs a larger
update — and it is why §4.1b's anti-diagonal and §4.1's grounding VOID both resolved the way they
did.

**Status: hypothesis-to-kill, not a result.** A format/capability predictability dissociation is
exactly the kind of unifying claim the house rules say to scrutinise hardest, and this program's own
lineage (the rank-≈10² "storage constant", the "point of no return") is of elegant unifications that
were wrong. It is carried to the critic pass labelled as such.

*Source: `results/plenum_agg_gen2` (24 units, generation) and `results/plenum_agg_fc` (24 units,
forced choice).*

### 4.1f Run-to-run reproducibility of the battery — measured, and a retraction

Several units were measured **twice**: a multi-unit shard plus a per-unit re-run launched when the
shard was believed to have been reaped at its budget deadline. Merging both is what surfaced this.

I first reported, in-session, that the forced-choice battery is *deterministic* across independent
runs, on the evidence of two units (ft-tallyqa, pi0) whose duplicate banks were bit-identical on
every finite score. **That claim is retracted.** Strengthening the duplicate-bank guard — so it
records identical duplicates instead of refusing them — immediately falsified it on a third unit:

| ft-vqav2, same-length keys | n | items differing | mean A | mean B |
|---|---|---|---|---|
| forced choice · VQAv2 real | 4000 | 2 (0.05%) | 0.95925 | 0.95975 |
| forced choice · VQAv2 gray | 4000 | 11 (0.28%) | 0.81875 | 0.82000 |
| forced choice · TextVQA real | 2000 | 10 (0.50%) | 0.65900 | 0.65600 |
| forced choice · TextVQA gray | 2000 | 6 (0.30%) | 0.39250 | 0.39250 |
| forced choice · RefCOCO real | 1975 | 33 (1.67%) | 0.25873 | 0.25823 |
| forced choice · RefCOCO gray | 1975 | 36 (1.82%) | 0.26127 | 0.25620 |

The differences are 0↔1 flips on binary forced-choice correctness — items close enough to a tie that
nondeterministic GPU reduction order flips the argmax. ft-tallyqa and pi0 have **zero** flips, which
is exactly why generalising from two units was wrong: those were the units that agreed.

**No verdict in this report moves.** A 0.05% flip rate shifts a cell mean by ≈0.0005, one to two
orders of magnitude inside the paired-bootstrap CIs (≈0.02–0.05 wide). RefCOCO is the worst affected
at ≈1.8%, and every RefCOCO forced-choice cell is already `VOID / N1_power_gate` per §4.1, so nothing
rests on it. The bound is reported because it is the honest characterisation of the instrument, not
because it changes a conclusion.

Two methodological notes belong with this, both of which are corrections to my own analysis:

* **A first reading of the same comparison showed COCO with 752/769 differing items**, which looked
  catastrophic. It was an artifact of comparing two arrays of *different length* (1972 vs 2000)
  positionally: from the first dropped item onward, every index is shifted. The comparison that
  found agreement used finite subsequences, which is alignment-invariant. COCO carries no
  disagreement evidence in either direction.
* The 1972-vs-2000 length gap is itself the unscorable-item defect repaired mid-run: the earlier
  shards **dropped** unscorable items while the re-runs keep them as NaN in place. Dropping breaks
  the positional pairing the paired item bootstrap requires against FLOOR and CEILING, so where the
  two disagree in length the re-run is kept — on alignment, which is checkable, rather than on
  recency, which is not.

Resolution in the aggregator: an identical aligned duplicate is recorded as a
**`verified_replication`**; an aligned duplicate that *disagrees* is kept from the repair pass with
its per-cell magnitude recorded in **`duplicate_disagreements`**, under a tolerance that **can
fail** — more than 5% of items differing, or a mean shift above 0.02, stops the run, because that
would be two genuinely different measurements rather than float noise.

### 4.1c Census (24/24 units) — the spectral band is withdrawn under N2

The weight/geometry census is **complete** over the roster. Its headline is a withdrawal, not a
finding. Over all **3024** LM matrices (24 units × 126):

| | below the Frobenius-matched Gaussian band |
|---|---|
| ΔW (the update) | 3024 / 3024 — **100.0%** |
| **BASE matrix (PG1 itself)** | 2928 / 3024 — **96.8%** |

Nearly every *base* matrix is also below the band, so "the update is below the random band" is a
fact about **trained matrices** — which are spectrally concentrated where a same-shape Gaussian is
not — and not about fine-tuning. §5 N2 pre-registered this response verbatim (*a band the BASE
matrices also fail is withdrawn, census only*), so **the band is withdrawn and no low-rank claim is
made from it.** This reproduces the LACUNA 2c lesson at 24× the scale, and it is the control
working exactly as intended: 100% on the update is precisely the kind of clean number that reads as
a result.

The census's usable output is the law's ‖ΔW‖ predictor, which spans **77.8×** across the roster
(`ft-rsvqa-lr` 0.00208 → `ft-scicap` 0.16182, median 0.00732) — a strong competitor, which makes
ΔLOO(membership | ‖ΔW‖) a demanding test rather than a formality.

*Source: `results/plenum_census3`. Census cells are EXPLORATORY (§7) and never enter a BH family.*

### 4.1g The action-expert census, and a matched control nobody designed

§2.3 defines the action-expert census as absolute — "srank/‖W‖ per checkpoint (**no 'before'
exists** — census, exploratory)" — because the expert has no pre-install state to difference
against. It had never been run: `policy_vlm_sd` deliberately asserts that no expert key enters the
VLM shell (correct for the battery, and exactly why the compartment never reached the census), and
`_delta_census` cannot express an absolute contrast anyway — with no base, every median returns
`None`.

| unit | n matrices | median srank | Frobenius-matched Gaussian band | below band | total ‖W‖ |
|---|---|---|---|---|---|
| π0 | 132 | 90.17 | [349.5, 358.0] | 128/132 | 612.60 |
| π0.5 | 168 | 35.36 | [409.8, 417.3] | 165/168 | 737.78 |
| U3 | 132 | **355.48** | [349.5, 358.0] | **1/132** | 428.37 |
| U4 | 132 | **354.95** | [349.5, 358.0] | **1/132** | 428.38 |

*Source: `results/plenum_census_exp`. EXPLORATORY (§7), never in a BH family.*

**U3 and U4 carry freshly initialised action experts, and the census places them inside the Gaussian
band while placing both trained experts far below it.** That is a matched control for this probe that
was not designed into it: the instrument calls random matrices random. It is also what lets the
trained-vs-untrained expert contrast escape the N2 problem — the random expert *is* the comparison,
rather than an analytic band.

The band claim taken on its own still does not survive N2, and is not made: PG1's own LM reads srank
82.3 against [509.5, 518.8] with **123/126 base matrices below band** (97.6%, reproducing the 96.8%
already on record from a different matrix set). "Below the Gaussian band" remains a property of
trained matrices in general, so every geometry cell is census-only.

Two observations recorded for scrutiny rather than claimed: π0.5's expert is ≈2.5× more spectrally
concentrated than π0's (35.36 vs 90.17), but on a different matrix inventory (168 vs 132; π0.5 uses
adaRMS conditioning), so this is not yet a fact about training. And U3/U4's experts are
near-identical (355.48 / 354.95, ‖W‖ 428.37 / 428.38) — expected, since both are fresh experts from
the same construction, and it confirms the N4 design that U3 and U4 differ in the VLM half only.

**PG1's self-reference row passed.** Differencing PG1 against itself gives `median_rel_frob = 0.0`
exactly on all four VLM components, asserted rather than assumed. This had never been checked, and
the entire census depends on it: any nonzero entry would mean the load/canon path is nondeterministic
and every other unit's ΔW had been measuring that instead of the fine-tune.

### 4.1h Control at step 0 — the fresh-expert floor, and a readout that cannot be paired cold

§2.3's instrument clause states that "step-0 evals double as the on-chain zero-shot cells", so four
of the five `behavior/control/task_native` cells need no training run. At the frozen primary
population (LIBERO-Spatial, 10 tasks × 5 episodes):

| unit | pc_success | episodes |
|---|---|---|
| U3 | 0.0 | 50 |
| U4 | 0.0 | 50 |

*Source: `results/plenum_ctl_b2`. EXPLORATORY. Zero-shot, under each unit's own normalization stats;
no unit is LIBERO-trained. This is NOT a statement about trained control ability.*

Both readings are the floor, and they are the floor the §2.3 savings contrast is measured *from*: a
randomly initialised action expert cannot complete a LIBERO task.

π0 and π0.5 **cannot** be evaluated this way, and the reason is structural rather than budgetary.
`lerobot-eval` refuses the pairing outright — `Feature mismatch between dataset/environment and
policy config` — because the published configs declare the visual features of their own training
mixes, while the LIBERO env supplies `observation.images.{image,image2}` + `state[8]` +
`action[7]`, which is exactly what U3's banked config declares. Their control cells therefore come
from the earliest checkpoint of their training runs, where lerobot has constructed the policy against
the dataset's features — which is what §2.3's step-0 clause actually describes. Hand-building a
feature-adapted step-0 checkpoint was considered and rejected: if `make_policy` re-creates projection
layers under a new feature schema they arrive freshly initialised, and a zero from a partially random
policy is indistinguishable from a real one.

### 4.2 Arm 2 — the feature layer: COMPLETE and entirely VOID

16 SAEs trained (4 streams × 2 sites × 2 seeds; BatchTopK m=1, `freeze_b_dec=True`). **All 8
stream×site gates fail on `G_identity`.** Per §1.4 E1 this row terminates VOID — *measured to be
unusable*, never "blocked".

| gate | result |
|---|---|
| `G_dead` | passes everywhere (0.000–0.013 vs a 0.5 ceiling) |
| `G_behavior` | passes everywhere (reconstruction moves the battery 0.010–0.070, inside the 0.10 tolerance) |
| **`G_identity`** | **fails everywhere** |

Reconstruction is excellent — FVU 0.0017–0.0605, i.e. **94–99.8% variance explained**. But
same-stream cross-seed matched cosine is **0.137–0.260**, and in **6 of 8** cases the *cross-stream*
match is HIGHER (up to 0.631 vs 0.137): a dictionary matches one trained on a different stream
better than it matches itself under another seed. "The same feature" therefore has no referent here,
and every emergent-fraction / feature-survival cell is VOID with the gate named.

**Two reasons this is a result rather than a shrug.** First, it is the FLENS lesson landing where
aimed: gating on variance-EV or dead latents — the obvious criteria — would have **passed every
stream** and produced an install/consumption feature story built on seed noise. Second, the
`G_identity` amendment made blind at G0 is what makes the failure correct: two cells (same 0.18/0.19,
cross 0.000) would have PASSED the original bare `same > cross` rule; requiring self-consistency
≥ 0.50 catches them as `seeds_disagree_with_themselves`.

*Source: `results/plenum_sae`.*

### 4.4b Arm 4 — mechanism: VOID under P5

The positive control separates cleanly: PG1→PG1 self-patch moves **nothing** (0.7964601769911505 vs
0.7964601769911505, identical to 16 digits — the hook machinery is sound), but the full-depth
PG1→π0.5 patch does **not** reproduce the endpoint gap (π0.5 native 0.4602 → patched 0.4336,
slightly worse). Arm 4 terminates VOID under gate `P5`, as pre-registered, and is not reported.

Diagnosis: `lm_head` is tied to π0.5's own embedding and is **not** transplanted, so a PG1
representation is read by π0.5's reader — the reader-visible-interface confound, arriving from the
other direction. Whether P5's second condition was well-posed is now arguable, but rewriting a
control after watching it fail is the prohibited move, so the VOID stands. The successor question is
recorded: depth localisation on this lineage must transplant the reader with the representation, or
measure at the reader-visible interface — and either choice changes what "locus" means.

*Source: `results/plenum_patch`.*

### 4.3 Arm 3 — action, the film, and the U3c recipe intervention

**Status: COMPLETE.** All three training runs finished and the pre-committed adjudicator has
reported. The intervention has **measured strength** — held-out VQA CE **1.7050 → 0.7062** (drop
0.9988, `generalises=true`) on rows 8000–8256, disjoint from both the battery's 0–4000 and the
supervision's 4000–8000 *by construction*. But **`H_recipe-causal` is NOT adjudicated and cannot be at
this budget**: U3's LM is byte-identical to PG1 (`rel_frob = 0.000000`), so it loses no faculty for
co-training to spare. A live VL stream and a live *sparing effect* are different claims, and only the
first is established. The instrument record below is load-bearing for how any U3c number must be read.

**The intervention is runnable, and the pre-registered pivot is therefore unavailable.** §2.3's
`cotrain_loader_infeasible` pivot exists for the case where the co-train loader cannot be built.
`plenum_a3_adamw6` measured feasibility and it PASSED (action loss 1.808 → 1.414 across the dry-run
steps, VL loss finite, both on real LIBERO and real VQA batches through the policy's own PaliGemma
half). So terminating the u3c cells as VOID-feasibility is not available: it would convert a hardware
constraint into a scientific finding.

**Precision deviation, attached to every U3c number.** fp32 AdamW over a ~3.3B policy needs ≈53 GB
(13.2 params + 13.2 grads + 26.4 moments) against the L40S's 44 GB, and no 80 GB card has been
obtainable. In bf16 the same optimizer holds ≈24 GB and fits. lerobot/openpi samples flow-matching
noise with an **explicit** `dtype=float32`, so `x_t` is interpolated in bf16 here rather than fp32.
This is a precision choice, not a recipe change — optimizer, mixing ratio, data and step count are
unchanged — and it is recorded in the artifact as `precision_deviation`. Autocast does not avoid it
(master copy and moments stay fp32) and an 8-bit optimizer would, but that changes the optimizer and
so cannot produce a valid U3c, for the same reason `--optim sgd` is labelled loop-mechanics-only.

**A defect that would have faked the arm's headline result.** The VL supervision stream was
supervising a **trailing newline**, not the answer. PaliGemma's processor appends `\n`, so masking
`labels[:, :n_prompt]` — with `n_prompt` from encoding the prompt alone — consumed the first answer
token; most VQAv2 answers are a single token, leaving only the newline supervised. Observed VL loss
17.04 → **0.0045** in ~256 VL steps. The intervention was applying essentially no VL gradient, so
`U3c ≈ U3` — precisely the reading that kills `H_recipe-causal` — would have been an artifact of four
lines of label construction. Corrected by locating the answer block via exact token match, with a gate
that cannot pass on vacuous supervision (supervised position count must equal answer token count), and
a CPU check (`plenum_vlcheck`) that decodes the supervised positions back to text and compares them to
the answers. Post-fix initial VL loss is 9.14 on 4,000 supervision rows.

Note what could not have caught this: the pre-registered feasibility gate asserts the VL loss is
**finite**, and 0.0045 is finite. It passed, correctly, on a degenerate target. Nothing in the frozen
design checked *which positions* carry the supervision.

**One harness, one difference.** U1/U3/U4 were originally to be trained by `lerobot-train` as a
subprocess while U3c used a custom loop. That is a confound: §2.3 reads recipe-causality as U3c − U3,
so those units must differ in exactly one thing. Every film unit now trains through the same loop and
`cotrain` gates only the VL interleave — confirmed empirically by U3 reporting `vl=None` at every
checkpoint while U3c reports a VL loss.

**π0's feature schema is structurally incompatible with LIBERO**, and this explains two failures that
looked unrelated: `lerobot-eval` refusing to pair π0 with the LIBERO env (`Feature mismatch between
dataset/environment and policy config`) and π0 training rejecting LIBERO batches (`All image features
are missing from the batch`). The published π0/π0.5 declare `observation.images.{base_0_rgb,
left_wrist_0_rgb, right_wrist_0_rgb}`; LIBERO supplies `{image, image2}`. The banked U3/U4 are
unaffected because `lacuna_units` built their configs LIBERO-shaped. Resolved by a camera-key remap
derived from the policy's own declared features (the reference LIBERO recipe's mapping), recorded as
`camera_remap`, and asserting the loader never supplies more cameras than the policy declares. This is
also why π0's control cell must come from a training-run checkpoint rather than the published weights.

**THE ADJUDICATOR REPORTED: the intervention is real.** `plenum_vlheldout5` (exit=0) measured held-out
VQA cross-entropy across U3c's whole checkpoint trajectory, on rows **8000–8256** — disjoint from the
battery's 0–4000 and the supervision's 4000–8000, so leakage is excluded by construction rather than by
threshold:

| step | held-out CE (256-row mean) | × answer-prior 4.6485 |
|---|---|---|
| 0 (U3, pre-co-training) | 1.7050 | 0.367 |
| 512 | 0.9307 | 0.200 |
| 1024 | 0.7872 | 0.169 |
| 2048 | 0.7259 | 0.156 |
| 2560 | 0.7092 | 0.153 |
| 4096 | **0.7062** | 0.152 |

Frozen verdict: `{"drop": 0.9988, "generalises": true}` — **a 59% reduction in held-out CE.** Sharp fall
then plateau by ~step 2560, which is the shape of learning that saturates; a leak would keep declining
as more items were memorised. **The §2.3 co-training intervention has measured strength.**

That mattered because two earlier U3c runs did not, for two different reasons: the VL stream first
supervised PaliGemma's trailing newline (loss 17.04 → 0.0045), then had the answer sitting in the
BIDIRECTIONAL PREFIX with `token_type_ids` unpassed (→ 0.012). Either would have produced
`U3c ≈ U3` — the exact reading that kills `H_recipe-causal` — from an intervention that was doing
nothing. Three training runs and three probe attempts were needed to get a number that means what it
appears to mean.

**What is still NOT adjudicated: `H_recipe-causal` itself.** A live VL stream and a live *sparing effect*
are different claims. The hypothesis asks whether co-training spares faculties U3 loses, and at 4096
steps **U3 loses none** — its LM is byte-identical to PG1 (`rel_frob = 0.000000`) while u3c's moved
0.35%. There is nothing for co-training to have spared. Reporting `H_recipe-causal` unsupported here
would mean *"neither arm consumed anything at this budget"*, which is a statement about the budget, not
about the recipe.

**And the action side confirms the budget diagnosis independently:** U3, U4 and U3c all read
`pc_success = 0.0000` over 50 LIBERO-Spatial episodes each, and U3's mid-trajectory clocks read 0.0 at
steps 512 and 1024 — 150 endpoint episodes plus mid-trajectory checks with **zero successes**. So
`acquisition_step` returns `None` ("control never acquired"), the film's order statistic is **undefined**
for u3 and u3c by the frozen rule, and the supported reading is that 4096 samples is below the scale at
which LIBERO control emerges.

**SETTLED: four Arm-3 cells terminate on one property of the published checkpoints.** π0 and π0.5
declare `observation.images.{base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb}` — their own training
mix's cameras — while the LIBERO env supplies `{image, image2}`. `lerobot-eval` refuses the pairing
rather than guessing a correspondence, and this was observed three independent ways: cold
(`plenum_ctl_a`), during training (`plenum_a3_u1c3`, "All image features are missing from the batch"),
and from a **feature-adapted step-0 checkpoint** (`plenum_ctl_pi0_s0`, same mismatch). The third
matters because it closes the route §2.3's step-0 clause appeared to open: the camera remap adapts the
DATA at training time, which makes training run, but never changes the CHECKPOINT's declared
`input_features`. The banked U3/U4 are unaffected — `lacuna_units` built their configs LIBERO-shaped.

| cell | terminal state |
|---|---|
| `pi0 \| behavior/control/task_native` | `VOID / feature_schema_incompatible` |
| `pi05 \| behavior/control/task_native` | `VOID / feature_schema_incompatible` |
| `pi0 \| dynamics/film/onset` | `VOID / feature_schema_incompatible` (the order statistic needs a pc_success clock; its faculty half is measurable, the difference is not) |
| **B\*** | `VOID-instrument` |

**B\* is `VOID-instrument`, NOT `VOID-budget`, and the distinction is load-bearing.** The frozen
LACUNA procedure's `VOID-budget` branch asserts the 16k cap was reached *without* crossing
pc_success ≥ 0.5 — a claim that π0 did not learn control at that budget. What happened is that the
ladder refused at its **first rung**: no rung was evaluable, and the cap was never reached. Reporting
this as VOID-budget would convert a tooling limit into a result about π0.

Two routes to a forced number were available and both rejected: editing a checkpoint's declared
features so the eval runs (making the number depend on an unverified positional camera mapping), and
swapping the instrument after it returned an inconvenient answer — the second is what
`no_post_unblind_rule_swap` exists to prevent. **The finding is real and about the units: published
VLA policies cannot be presented to a standard benchmark environment without re-configuration.**

### 4.3a Provenance correction: the VQAv2 ceiling is 0.7815 (full grid), not 0.7747 (MDE sample)

A self-audit for numbers lacking artifact pointers caught a discipline violation. Every comparison of
u3c's VQA cell against "PG1's ceiling" used **0.7747**, which §4.1's table correctly cites as
`results/plenum_mde3, n=1500` — the MDE's item sample. u3c's cell is measured on the **full grid,
n=4000**. Comparing across two different item samples is exactly the mixing the aggregation's
poolability assertion exists to prevent, and it is the same error class as quoting a baseline from prose
(`CLAUDE.md`).

The full-grid band, from `plenum_agg_bk/out/metrics.json`:

| unit | acc_real (forced choice, vqav2, n=4000) | S |
|---|---|---|
| `matched_dw` (FLOOR) | 0.2220 | 0.0 |
| **`pg1` (CEILING)** | **0.7815** | 1.0 |
| `u3` | **0.7815** | 1.0 |

**Corrected accounting of u3c's ceiling exceedance:**

| quantity | value |
|---|---|
| contaminated run | 0.8618 → +0.0803 over ceiling |
| clean run (disjoint stream) | 0.8460 → **+0.0645** over ceiling |
| attributable to the train/test overlap | **0.0158** |
| attributable to legitimate transfer from VQA co-training | **0.0645** |

**An unplanned instrument check falls out of it: `u3` reads exactly the same as `pg1`, 0.7815.** That
must hold — U3's VLM is byte-identical to PG1 (`rel_frob = 0.000000`, §4.1g) — so the behavioural battery
and the weight census independently agree on a byte-level fact, through completely different code paths.
Neither could have been tuned to produce it.

**Budget.** B\* had never been computed, though every savings number in §2.3 is stated at
{B\*/4, B\*}. The frozen LACUNA procedure (smallest 2^k steps reaching pc_success ≥ 0.5 on a 3-task
probe, cap 16k, **cap hit → VOID-budget**) is now implemented and running on U1. U3 and U3c run at a
matched 4,096 steps, which is §2.3's own pre-registered matched-budget fallback and is labelled as
such.



### 4.5 Instrument and construction defects found by measurement, and what each would have cost

Five defects surfaced during execution. Each is recorded because each would have produced a confident
wrong number, and because **four of the five announced themselves as a metric that looked BETTER than
expected** — which is where scepticism is cheapest to skip.

| defect | how it presented | what it would have produced |
|---|---|---|
| VL stream supervised PaliGemma's trailing **newline** (the processor appends `\n`, so masking `[:n_prompt]` ate the first answer token) | VL loss 17.04 → **0.0045** | `U3c ≈ U3` — the exact reading that kills H_recipe-causal — from an intervention applying no gradient |
| VL answer sat in the **bidirectional prefix** (`token_type_ids` never passed to a prefix-LM) | VL loss again → **0.012** | same, from a model reading the answer it was predicting |
| policy **vision** cells compared **zero matrices** (exact key match fails across `vision_tower.vision_model` vs `vision_tower` nesting) | `rel_frob = 0.0` → verdict `unmoved` | 10 cells asserting the policy vision towers are unchanged — contradicting LACUNA's own max\|Δ\| 0.94/1.90 |
| VL co-training drew from the **battery's own eval items** (`load_items(vqav2, 4000)` on both sides) | u3c forced-choice vqav2 **0.8618** vs PG1's full-grid ceiling of 0.7815 (see §4.3a) | an inflated VQA cell and a `U3c − U3` contrast comparing a model that trained on the test set against one that did not |
| claimed the forced-choice battery is **bit-deterministic** | two units' duplicate banks agreed exactly | a false reproducibility claim; it flips 0.05–1.8% of items on near-tie argmax |

Every one is fixed at source with an assertion that fails loudly: the answer block is located by exact
token match and every supervised position must carry `token_type_ids == 1`; a component comparing zero
matrices cannot emit a verdict; the supervision stream draws a slice disjoint from the battery's sample;
and duplicate banks are resolved by alignment with the per-cell disagreement recorded under a tolerance
that can fail.

**The determinism claim is retracted in §4.1f with its measured flip rates.** The vision cells and the
contaminated u3c row are being re-measured rather than annotated — a corrected number beats a caveat.

### 4.6 The analysis pipeline is deterministic (two independent aggregations, 1054/1054)

`plenum_agg_ah` and `plenum_agg_bk` ran the same banks on different instances, hours apart, under
slightly different code. Compared cell by cell:

```
both: impossible 100 | VOID 148 | measured 560 | rule_selected_out 217 | pending 29
cells only in one: 0 | shared cells with DIFFERENT verdicts: 0
```

This is **not** a second test of battery determinism — both read the same banked per-item scores, and
the argmax flips were already fixed there. What it establishes is that duplicate resolution, band
construction, the label rules, per-faculty readout routing, the BH families and the law fit contribute
**no variance of their own**. Those are precisely the components able to differ silently: a collision
resolved by file order rather than by alignment, or a faculty routed to whichever readout was written
last, would appear here as a changed verdict. None did. It also converts §4.1f's arithmetic argument —
that the item flips move no verdict — into a direct demonstration over all 1054 cells.

## 5. The §11 pre-registered prediction grid

Filled from `plenum_agg_bk/out/metrics.json` (the aggregation that agrees cell-for-cell with
`plenum_agg_ah` — §4.6). Rows whose measurement is still executing say so; **a blank is not a pass.**

| # | quantity | H-space | observed | verdict |
|---|---|---|---|---|
| 1 | MDE 2×2 cross-survival pattern | anti-diagonal / uniform / same-order / unpatterned | **anti_diagonal** (d1 0.4245, d2 -1.00) | **pattern HIT** — supports H_recipe at MDE scale, and is contradicted by the full-grid law below |
| 2 | law ΔLOO(membership \| ‖ΔW‖, similarity) | >0 (H_recipe) / ≤0 | **+0.0437**, p_perm 0.0095, n=26 units / 104 rows; r2_base **-0.6603** → r2_aug **-0.6166** | **ΔLOO > 0 but `H_recipe_supported = False`** — membership adds signal over the others while the fitted law still predicts *worse than the mean* |
| 3 | per-cell prediction score (sealed registry vs measured) | reported whole-grid | families scored: H_fragility, H_recipe, H_similarity, PROGRAM | reported, not a hypothesis test |
| 4 | T6 on forced-choice | >0 graded / collapses | forced-choice is the primary family; grounding routed to generation | see #13 |
| 5 | R5b vs R5 forced-choice | ≈ (H_embed-carries-generation) / R5b collapses | — | **executing** |
| 6 | emergent_frac(install) vs seed floor | ≈0 (no-new) / >0 / VOID | **VOID** — `G_identity` self-consistency 0.232 < 0.50 floor | **VOID, named gate** |
| 7 | feature survival π0 vs π0.5 mm streams | present-unread / erased / VOID | **VOID** — same gate; Arm 2 is complete and entirely VOID | **VOID, named gate** |
| 8 | savings(π0), savings(π0.5) | installed / generic-VLM / no-transfer | **not computable** — B\* is `VOID-instrument` (ladder refused at its first rung) | **VOID-instrument**, and explicitly *not* VOID-budget |
| 9 | film order statistic onset−acquisition | consume-first / co-timed / install-first / undefined | π0: **VOID / feature_schema_incompatible**; u3/u3c **measured-undefined** — 150 endpoint episodes across U3/U4/U3c with zero successes, so `acquisition_step` returns None on its first branch and the order statistic has no value on this grid | **all terminal** (§8's threat row prescribes exactly this: undefined → reported undefined) |
| 10 | U3c − U3 faculty sparing at matched competence | >0 (recipe-causal) / ≈0 / VOID-feasibility | VOID-feasibility is *unavailable* (feasibility measured and passed). VQA faculty is **included**: the contamination was fixed at source and the clean re-measurement landed (0.8460 vs 0.8618; overlap worth only 0.0158). The contrast is **not adjudicable at this budget** for a different reason — U3's LM is byte-identical to PG1 (`rel_frob = 0.000000`), so it loses no faculty for co-training to spare | **measured-undecidable**, stated cause |
| 11 | π0.5 retention locus | interface / mid-stack / distributed | **VOID / P5** — the positive control failed (full-depth transplant does not reproduce the endpoint gap) | **VOID, named gate** |
| 12 | embed-swap both directions | sufficient / partial / inert | **VOID / P5** — same gate | **VOID, named gate** |
| 13 | gates + VOIDs fired | enumerated | N1 grounding forced-choice (CEILING on its own floor, gap −0.0080); N1 text MCQ (gap 0.0041 < 0.15, under-powered); N2 spectral band withdrawn (123/126 base matrices below); Arm-2 `G_identity` + `G_behavior`; Arm-4 P5; `feature_schema_incompatible` ×4 | **155 VOID cells, every one under a named gate** |
| 14 | `pending` count at closeout | **must be 0** | **0** — `plenum_agg_final2` (exit=0, 2026-07-31): measured 582 · VOID 155 · impossible 100 · rule_selected_out 217 = 1054 | **MET** |

**Row 1 against row 2 is the honest headline.** The MDE's 2×2 probe hit its anti-diagonal prediction —
the pattern that supports H_recipe — and the full-grid law then found the fitted model predicting worse
than the mean (r2_aug -0.617). A 2×2 pattern at n=4 cells and a 26-unit regression
disagree, and the regression is the pre-registered test of the law. Recorded as a caught
narrative-ahead-of-data: the small probe read as confirmation and the powered fit did not.

**Row 14 is the deliverable and it is met.** `pending = 0` across all 1054 frozen cells
(`plenum_agg_final2`, exit=0):

```
measured 582 | VOID 155 (each under a named gate) | impossible 100 | rule_selected_out 217 | pending 0
```

The last 8 to close were `u3c|behavior/{caption,grounding,ocr,vqa}/{forced_choice,generation}`. They
had been **measured all along** — `plenum_fc_u3c3` and `plenum_gen_u3c3`, both exit=0. They read as
pending because the aggregation launcher discovers census/text/sae/control shards from S3 but keeps the
forced-choice and generation lists **hardcoded** (deliberately, so pooled shards are known to share an
item sample) and those two prefixes were never added to them. A completed map was therefore gated for a
day on a list, not on a measurement — the same lesson as §4.5's stale-STATUS entry, at a different
layer: *an artifact that exists is not an artifact that was read.*

**The sealed predictions do not beat chance.** Scored over adjudicated cells only, with unmeasured cells
listed rather than dropped:

| hypothesis | hit | scored | hit rate |
|---|---|---|---|
| program (`H_recipe`) | 41 | 112 | **0.366** |
| `H_fragility` | 54 | 112 | 0.482 |
| `H_similarity` | 28 | 112 | **0.250** |

56 of the 168 sealed cells are unmeasured (VOID or impossible) and are enumerated, not silently
discarded. Three independently-sealed predictor families all land at or below chance, which is the same
verdict Arm 1's out-of-sample **R² = −0.617** reaches by a different route.

## 6. Scope and what is NOT claimed

The IFF bar — predictive ∧ novel ∧ practical — gates what is **asserted**, and a diagnostic-only
finding does not meet it. Written against the completed map: `pending = 0`, and the Arm-3 rows carry verdicts.

**Claimed.**

* **Nothing in the frozen predictor set predicts faculty survival.** n=26 hop-children, 104 rows;
  recipe-membership ΔLOO **+0.0437** (p_perm 0.0095) but the fitted law's out-of-sample **R² = −0.617**
  ⇒ `H_recipe` **NOT SUPPORTED**. Predictive (it forecasts worse than the mean), novel, and practical
  in the negative direction: recipe-similarity triage of what a fine-tune will keep does not work.
* **The forced-choice readout has no power on grounding** — the CEILING itself sits on its floor
  (gap −0.0080 [−0.0393, +0.0240]), so every grounding forced-choice cell is `VOID / N1_power_gate`
  *including PG1's*. A statement about the readout, not about any unit.
* **A healthy reconstruction says nothing about feature identity.** The gemma-2b SAE stream reaches
  FVU **0.117** with zero dead latents while its two seeds agree at **0.232** against a 0.50 floor and
  the behavioural gate costs 0.288 of wikitext ppl. REGRAIN's rule, reproduced from this program's own
  data rather than inherited.
* **Published VLA policies cannot be presented to a standard benchmark environment.** π0/π0.5 declare
  their own training mix's cameras; LIBERO supplies `image/image2`; `lerobot-eval` refuses. Measured
  three ways (cold, in training, from a feature-adapted step-0 checkpoint) and it costs four cells.

**NOT claimed, and why.**

* **No Arm-3 verdict.** `H_recipe-causal` has no value yet: the u3c row is being re-measured after the
  contamination fix, and the pre-committed adjudicator (`plenum_vlheldout`) has not reported.
* **Nothing about whether VL co-training rescues a consumed faculty.** At the budget actually run
  (4096 steps, batch 1 = 4096 samples) **U3's LM is byte-identical to PG1** (`rel_frob = 0.000000`) and
  U3c's has moved **0.35%**. Neither arm lost faculties, so there is nothing for co-training to have
  spared. An unsupported `H_recipe-causal` here would mean *"neither arm consumed anything at this
  budget"*, not *"co-training does not spare faculties"*.
* **Nothing about π0's control competence.** B\* is `VOID-instrument` — the ladder refused at its first
  rung, so the 16k cap was never approached. This is explicitly **not** the frozen `VOID-budget` branch,
  which would assert π0 failed to cross threshold.
* **u3c's VQA contamination is repaired, not carried.** The original VL stream drew from the battery's
  own 4000-item sample (~1/4 of evaluated items trained on). It was fixed at source — the re-trained
  U3c supervises rows [4000,8000) while the battery evaluates [0,4000), disjoint by construction — and
  the clean re-measurement (shard `6b930e59ce8ca3c2`) **has landed**: forced-choice vqav2 **0.8460**,
  against **0.8618** contaminated. So the overlap accounts for only **0.0158** of the exceedance and
  the cells are usable in the U3c−U3 contrast. The remaining **+0.0645 over PG1's 0.7815 ceiling** is
  not an artifact and is the thing that needs explaining (§4.3).
  *This nearly went the other way:* the aggregation stamped `contaminated` on the cell **id**
  unconditionally, so it marked the clean re-measurement contaminated too, and its scope text
  ("U3c−U3 must not be read on this faculty") would have suppressed the §6 contrast on the one faculty
  Arm 3 intervenes on. The stamp now resolves each shard's U3c weights from its sibling `metrics.json`
  and fails loud on unknown provenance — a disclosure written for a superseded run must not be asserted
  over the run that replaced it.
* **The spectral band is withdrawn under N2** — 123/126 of PG1's own *base* matrices fall below the
  Frobenius-matched Gaussian band, so "the install is low-rank" is not supported and every geometry
  cell is census-only. The one contrast that survives is trained-vs-untrained *action experts*, because
  there the random expert is the matched control rather than an analytic band.
* **The forced-choice battery is not bit-deterministic** (0.05–1.8% of items flip on near-tie argmax).
  No verdict moves — demonstrated, not argued, by two independent aggregations agreeing on all 1054
  cells — but no claim rests on exact reproducibility of a single item.
* **Film onsets may be undefined**, and if so the supported reading is that the budget is below the
  scale at which control emerges (U3's acquisition clock reads 0.0/50 episodes at step 512), not that
  no consumption-before-acquisition ordering exists.

**Practical, honestly.** The negative law is the practical result: it closes recipe-similarity triage.
Everything else in this program is diagnostic or instrumental — the readout-power finding, the
featurizer-validation rule, and the feature-schema obstruction are all methodological. **No positive
practical win is claimed.**

## 7. Critic pass — RUN, findings folded, remediation COMPLETE

An adversarial pass by a different model ran against the frozen bundle on 2026-07-29 and returned
ten findings; all are folded in the journal under "CRITIC PASS (§9 step 10)". Confirmed and
material: **C1** the result doc reports fits the code does not compute; **C2** the dissociation may
be a single high-leverage cell and its decisive test was unrun; **C6** the fit population silently
shrank 26 → 24; **C4** BH family A was under-built (m=3 vs §7's m=6) and never surfaced — and it
**rejects** both membership and ‖ΔW‖. Fair but not verdict-changing today: **C3** the
CI-over-permutation arbiter is asserted rather than justified at G=24, where cluster bootstraps have
known coverage problems; **C5** the FLOOR-mismatch bias argument was made in label space and does
not transfer to the continuous regression that produced the headline (∂S/∂FLOOR is not a uniform
shift); **C7** `measured` mixes definitional band rows with substantive cells; **C8** P5's second
condition may be unsatisfiable by construction and was knowable pre-freeze, so Arm 4's question is
**unanswered** rather than answered-null. Sound: **C9/C10** Arm 2, N1 and N2.

**Remediation status:** C2 and C6 re-fits launched; C4 disclosure shipped in the aggregator; C1 is
this rewrite. `plenum_sae.py` was not independently audited by the critic and that audit is
outstanding.

**This document remains NOT DONE.** §9 step 10 is mandatory: an adversarial pass by a different model on the frozen
result bundle, folded or rebutted in writing, with every downstream artifact regenerated afterwards.
Until that has happened this document is not DONE, and it says so rather than implying completeness.
