# RE-EXPRESS — lab journal (live; append at every milestone)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Companion to the pre-registration `2026-06-17_reexpress_prereg.md`. Dispositional
journal, always-on (per `memory/feedback_dispositional_journals.md`): append at
every milestone, never batch, predictions logged **before** unblind.

- **Worktree:** `ntm-frozen-gemma-reexpress` (branch `ntm-frozen-gemma-reexpress` off `main@3ba3998`).
- **PORT source:** `../ntm-frozen-gemma-reprice @ a00382a` ("REPRICE: re-pricing the head, not the knowledge").
- **Status:** PRE-FREEZE / G0 in progress. No GPU has run. No discovery numbers set. Nothing frozen.

---

## 2026-06-17 — Session open: substrate audit + G0 port prep

### Framing tension surfaced (carried, not silently accepted)

The prereg header frames RE-EXPRESS as "**gate G1 of the REUSE program**" citing
`2026-06-17_reuse_program_charter.md`. That charter is marked **SUPERSEDED / RETRACTED**
(same day) and points to `RESEARCH_INDEX.md` §4/§5 as the single source of truth. The
charter's own closing demotes this prereg:

> "The RE-EXPRESS prereg … is a real, hardened production-"use"-instrument design. Its honest
> value: a **methods rehearsal on the PG-2 LM** for §5.1's own-embed readout … It is **not**
> the program headline."

`RESEARCH_INDEX.md` §5 does not list the PG-2 LM readout-vs-knowledge question among the
live open questions; its ordered #1 is the mission-central **VLAT own-embed readout**.

**Disposition.** The G0 work below — the file:line audit, the PORTs, the NEW instruments,
the weight-free dry-run — is **framing-independent**: it validates the production "use"
instrument regardless of whether RE-EXPRESS is billed as a confirmatory gate or a methods
rehearsal. So freeze-prep proceeds. The *role label* (confirmatory gate vs rehearsal) is an
open item to resolve **before** stamping the freeze tag; it changes §0/§5 prose and the
header, not the substrate. Logged here so the choice is not made by default.

### Milestone 1 — G0 §9.1 file:line audit (scripted, not by hand). **PASS.**

The #13 BLOCKER mitigation ("reuse-ledger doesn't resolve in the freeze worktree / wrong
line numbers"). Every symbol in the §12 ledger re-grepped against both worktrees at their
current SHAs (reexpress @ `3ba3998`, reprice @ `a00382a`).

**REUSED — must exist in reexpress (23/23 resolve at cited line):**

| symbol | file | cited L | verdict |
|---|---|---|---|
| build_before_after / build_random_after | infra/pg/diff_harvest.py | 73 / 237 | OK |
| mmlu_blankimg / mmlu_choice_logits / mmlu_accuracy | infra/pg/text_eval.py | 156 / 248 / 65 | OK |
| qa_item_hash / dedup_against_eval / ladder_subset / shuffle_labels | infra/pg/relearn.py | 33 / 55 / 64 / 76 | OK |
| train_adapter_qa / make_adapter / attach_adapters | infra/pg/relearn.py | 169 / 102 / 281 | OK |
| is_discovery / is_confirmation / is_grid_subset | infra/pg/w16_probes.py | 186 / 190 / 194 | OK |
| bh_fdr / classify_latents | infra/pg/lm_feature_drift.py | 268 / 283 | OK |
| select_latent_sets / SteeringHook | infra/pg/lm_steering.py | 57 / 167 | OK |
| fvu | infra/pg/gemma_scope.py | 209 | OK |
| verify_entities | infra/pg/entities.py | 92 | OK |
| _boot_ci | infra/aws_pg/jobs/e4_capability.py | 140 | OK |
| random_rotation_graft | infra/pg/w15_carrier.py | 155 | OK |
| c5_measure | infra/modal_pg_c5.py | 122 | OK* |

\* The C5 measure function is named `measure` (not `c5_measure`) at `modal_pg_c5.py:122`;
the ledger uses `c5_measure` as a qualifier. Line correct, name is shorthand — noted so the
ARM-C port (if it ever runs) imports `measure`, not `c5_measure`.

**PORT — must be absent in reexpress, present in reprice (9/9 confirmed):**

| symbol | reexpress | reprice @ a00382a | cited L |
|---|---|---|---|
| mmlu_cloze | absent | text_eval.py:517 | (no line cited) |
| _q_block_cloze | absent | text_eval.py:472 | — |
| _score_cloze_window | absent | text_eval.py:496 | — |
| reinit_lm_layer_ | absent | w16_probes.py:128 | 128 |
| recovery_fraction | absent | reprice_stats.py:80 | 80 |
| recovery_cost | absent | reprice_stats.py:116 | 116 |
| bootstrap_cost_ratio | absent | reprice_stats.py:176 | 176 |
| concordance | absent | reprice_stats.py:135 | 135 |
| degenerate_cloze_filter | absent | reprice_stats.py:24 | 24 |

reprice also adds `infra/pg/reprice_figures.py` and `infra/pg/tests/test_reprice.py`
(not in reexpress).

**Verdict:** the §12 ledger line numbers are accurate as of these SHAs. The #13 "wrong line
numbers" worry is cleared. Both worktrees sit at the same base (`3ba3998`); reprice's only
divergence is the REPRICE commit `a00382a` adding the content-axis + cost machinery — exactly
the PORT set. Proceeding to land the PORTs.

### Plan for this session (G0 freeze-prep, all framing-independent, no GPU)

1. ✅ file:line audit (this milestone).
2. PORT `reprice_stats.py` (pure numpy, wholesale).
3. PORT cloze content-axis (`mmlu_cloze` + helpers) into `text_eval.py`.
4. PORT `reinit_lm_layer_` (partial-damage control) into `w16_probes.py`.
5. NEW keystone/secondary generation instruments in `text_eval.py`:
   pure graders `_normalize_answer` / `_match_to_option` / `_free_gen_em` / `mmlu_freegen`,
   plus the blank-image greedy decode core + `mmlu_gen2opt`.
6. Weight-free dry-run tests under `infra/pg/tests/`; run locally (homebrew python3 has
   numpy+torch+pytest — laptop-runnable per §9.2, no model-forward).

**Design note (kept simple).** Axes (P) gen-into-4-options and (S) open-vocab-EM share ONE
blank-image greedy generation, differing only in grader; (P) is the production twin of (Z)
cloze (identical cloze-style prompt prefix, produced vs ranked). One decode pass banks both
P and S per item → guaranteed paired. The pure graders are the weight-free-testable core;
`_match_to_option` thresholds are tuned on discovery only (§2), so G0 ships a clean
deterministic default + a CONTRACT test (bare-letter→unmatched, tie→incorrect), not a
finalized heuristic.

**Still outstanding at G0 (by design, runtime):** entity+torch SHA pins; discovery numbers
(`τ_G, δ_LC*, G_min, U_max, ε_chim, m, …`); chimera + power gates; second harness-critic;
resolve the framing label. None blocks the port/dry-run work.

### Milestone 2 — PORTs landed + NEW instruments written + weight-free dry-run. **PASS.**

All §9.1 PORTs landed into the reexpress worktree, each verified byte-identical to source
(`../ntm-frozen-gemma-reprice @ a00382a`) by anchored diff:

| PORT | landed at (reexpress) | verify |
|---|---|---|
| `reprice_stats.py` (whole module, pure numpy) | `infra/pg/reprice_stats.py` | body identical from first `def` |
| cloze axis (`_q_block_cloze`, `_common_{prefix,suffix}_len`, `_score_cloze_window`, `mmlu_cloze`) | `infra/pg/text_eval.py:474–649` | cloze block identical |
| `reinit_lm_layer_` (partial-damage control) | `infra/pg/w16_probes.py:134` | body identical |

NEW production readout (prereg §2), `infra/pg/text_eval.py`:

| NEW | line | role |
|---|---|---|
| `_normalize_answer` | 674 | SQuAD-style shared normalizer (P & S construct-comparable) |
| `_match_to_option` | 687 | keystone matcher; directional whole-word containment; no-match/tie → incorrect (§2) |
| `_free_gen_em` | 721 | open-vocab strict EM (axis S) |
| `mmlu_freegen` | 727 | pure secondary re-grade over banked decodes |
| `_blank_image_generate` | 740 | NEW blank-image greedy decode loop (only `_boot_ci` shared; e4 `_generate` not reused) |
| `mmlu_gen2opt` | 776 | KEYSTONE (axis P); same cloze prefix as `mmlu_cloze`; one decode banks P **and** S paired per item, `unmatched_rate`/`tie_rate`, `decoded_sample`, `per_item_hash`, `item_filter` |

**Design realized (simplicity).** Axes P and S come from ONE generation (differ only in
grader); P is the production twin of Z (identical cloze prompt, produced vs ranked). The four
ARM-G axes share the `(sorted-subject, row)` order + `sha1(question[:64])[:12]` hash recipe →
position-paired. `_match_to_option` ships a clean deterministic default + a frozen no-match/tie
CONTRACT; its threshold is discovery-tuned (§2), so nothing data-dependent is baked in.

**Weight-free dry-run** (`infra/pg/tests/test_reexpress_g0.py`, laptop python3 numpy 2.4.3 /
torch 2.11.0): **23 passed**. Covers the §9.2 list this freeze owns —
`_match_to_option` (bare-letter→unmatched, tie, nested-longest-wins, directional-not-recognition),
`_normalize_answer`, `_free_gen_em`/`mmlu_freegen`, `_q_block_cloze`, `_score_cloze_window`
(mixed/overlong/trailing), `degenerate_cloze_filter`, `recovery_cost`/`recovery_fraction`/
`concordance`, paired-bootstrap determinism+pairing, `bootstrap_cost_ratio` (lockstep=1 /
cloze-plateau-undefined), `reinit_lm_layer_` (scope/determinism/missing-layer/in-place), and the
positional-alignment / hash-tripwire / split-partition / ladder-nesting invariants.

**Regression:** existing `test_w16_probes.py` still 30/30; full `infra/pg/tests/` collects
171 tests with no import/collection errors.

**Line-number caveat (for the freeze re-grep, not a defect).** Landing the ports shifted line
numbers below the insertion points: e.g. `w16_probes.is_discovery` 186→216 / `is_confirmation`
190→220 / `is_grid_subset` 194→224 (reinit added 30 lines above them); `text_eval` symbols after
line 457 shifted by the appended blocks. The §12 ledger REUSED lines were verified at the clean
`3ba3998` and are now stale-by-construction. This is exactly why §9.1 mandates a SCRIPTED re-grep
at freeze — it will refresh the ledger from the worktree. Current authoritative homes for the
PORT/NEW symbols are tabled above; REUSED symbols are unmoved except those below the two
insertion points.

**Not done in this session (by design — exploratory / GPU / runtime, not freeze-blocking for ARM G):**
the ARM-C steering text-path driver + feature-space matched null (ARM C is NOT-RUNNABLE by
default, §2); the ARM-R ladder/0-shot-bypass runners (exploratory); the actual GPU eval job that
calls these instruments; entity/torch SHA pins; discovery-set numbers; chimera + power gates.

### Milestone 3 — §9.1 GPU preflight on real weights (AWS `pg`). LAUNCHED.

Wrote `infra/aws_pg/jobs/reexpress_preflight.py` — validates THIS freeze's NEW/PORT machinery on
real `google/gemma-2-2b` + `google/paligemma2-3b-pt-224`, fail-loud, in §9.1 order:

- **Stage 0 — offline gate (no model):** loads the gemma-2-2b tokenizer + PG2 processor + real MMLU
  items, builds the four ARM-G axis prompts, runs the pure graders on PLANTED decodes, asserts the
  per_item_hash recipe aligns the axes BY POSITION. Runs FIRST so a data/tokenizer bug dies before
  any model load (local offline gate impossible — Mac lacks transformers + HF token; so it runs
  in-job pre-model, the cheapest place available).
- **Gate A — base ceiling:** standalone gemma-2-2b text MMLU (`mmlu_accuracy`) vs published 51.3
  (the §9-step-1a REUSED-harness validity control).
- **Gate B — keystone decode (NEW):** `mmlu_gen2opt` on `pg_after` (blank-image greedy gen) →
  well-formed four-axis dict + NON-DEGENERATE decode (`unmatched_rate<1`, non-empty completions).
  The on-GPU validation of the NEW decode loop (§9.1 "fail loud if degenerate").
- **Gate C — cloze (PORT):** `mmlu_cloze` blank-image on `pg_after` → finite logprobs, well-formed.
- **Gate D — chimera-ceiling parity:** standalone gemma-2-2b vs the `pg_before` chimera
  (`build_before_after`, with its own fail-loud leak gates) on the same 4-option MCQ → reports
  chimera/standalone ratio (informs `ε_chim` at discovery; not a hard gate here).

Pre-launch checks passed: job parses; all `TE.*` symbols resolve; `ENTITIES` keys valid;
`build_before_after` 6-tuple unpack correct. `.pgvenv` (boto3) created for the launcher; `pg ps`
clean ($0). fuelos creds live; both models present in `s3://pg-lineage-.../weights/hf/`.

**SMOKE launch** (n_per_subject=2 everywhere — cheap end-to-end on real GPU before the full run):
- `pg run infra.aws_pg.jobs.reexpress_preflight --args=--smoke --type p5.4xlarge,g6e.8xlarge`
- instance `i-0f016beceaed122b5`, type **g6e.8xlarge (L40S)** — p5/H100 pool dry → correct L40S
  fallback (never wait on a dry pool). prefix `results/reexpress_preflight_smoke`. Watching.
- **SMOKE-1 result (L40S, exit=0, 698s, `PREFLIGHT_OK=True`):** plumbing all green — offline gate
  ok; base gemma-2-2b MMLU **56.14%** (n=114, |Δ51.3|=4.84, expected at small n); cloze PORT finite
  **35.96%**; chimera build leak-gates pass (decoder Δ=0.164); chimera MCQ **48.25%** vs standalone
  **56.14%** → ratio **0.859** (an ε_chim data point — ~14% interface depression). NEW decode loop
  runs, well-formed, non-empty 64/64.

#### ⚠️ Anomaly caught (the win) — keystone needs its grader-validity arm BEFORE the full run

`gen2opt` on **pg_after** floored: **acc 2.63%, unmatched_rate 0.96**, decodes are *question-like
continuations, not answers* ("Find the degree for the given field extension Q(sqrt(2), sqrt(",
"How many stars are in the universe?"). pt-224's LM is not instruction-tuned → it may not produce
answers to a cloze prompt at all.

This is **indistinguishable**, from pg_after alone, between: (a) the real H_readout/H_softaxis
signal — production collapsed while cloze-recognition (36%) retained; and (b) the keystone
construct is **INVALID** — cloze-prompt generation elicits no answers from these models, so gen2opt
silently degenerates (§2 `U_max` hazard, §6 grader-validity). **Not interpretable without the base
arm.** SMOKE-1 ran gen2opt only on pg_after — the gap.

**Action (not the full run):** added **Gate B′ grader-validity** — run the SAME `gen2opt` on the
chimera `pg_before` (base gemma-2-2b decoder, already loaded). If the base also floors → keystone
VOID-as-built, re-scope the prompt/matcher before freeze; if the base recovers (≥ G_min·MCQ) →
pg_after's floor is a real production-collapse signal and the experiment is alive. Re-running the
cheap smoke; the full-split run is **held** until the keystone is shown viable. *(This is exactly
what preflight is for — a floored keystone that looks like a finding is the house failure mode.)*

### Milestone 4 — SMOKE-2 grader-validity verdict: **KEYSTONE VOID-AS-BUILT.** (decisive)

`i-04bd47d03032a7660` (L40S, exit=0, 667s). The discriminator landed unambiguously:

| readout | base (chimera) | pg_after |
|---|---|---|
| MCQ-letter (ranking) | **48.25%** | — |
| cloze (ranking) | — | 35.96% |
| **gen2opt (production)** | **0.00%** | 2.63% |
| gen2opt unmatched | 0.974 | 0.956 |
| freegen strict-EM | 0.00% | 2.63% |

`valid_ratio = base_gen2opt / chimera_MCQ = 0.0` vs `G_min` default 0.80 → **VOID** (§6
grader-validity, symmetric, all hypotheses). The base LM **has the knowledge** (48% MCQ, 36% cloze
recognition) and produces **0%** answer content through gen-into-4-options. Base decoded samples are
document-continuation, not answers: `'1. 1. 1. 1. 1. 1'`, `'A. A "dished face" profile is often
associated with'`, `'The following are multiple choice questions (with answers) about the
universe.'` — the model regurgitates the MMLU scaffold / continues the question.

**Interpretation (held to the bar).** `pg_after`'s 2.6% gen2opt floor is **NOT** the
H_readout/H_softaxis signal — it is an **instrument artifact**. "Generate freely, then match to 4
options" via greedy decoding does not elicit answers from non-instruction-tuned Gemma (base OR pt),
so it cannot detect production even where production-capability is present (proven: base = 48% MCQ,
0% gen2opt). Reading `pg_after ≈ floor` as "production collapsed" would have been the elegant-but-
wrong house failure mode. **The preflight averted it before the full run / freeze.**

**Root cause (diagnosis, not yet a fix).** The cloze RANKING prompt is fine (`mmlu_cloze` ranks 36%
on the SAME `_q_block_cloze` prompt). The failure is specific to free GENERATION: base/pt Gemma in
few-shot cloze continues the *document* rather than emitting the *answer*. This is a known weakness
of non-instruction-tuned base LMs at free short-answer generation — it is plausibly intrinsic to
this model class, not a trivial prompt bug.

**This is BLOCKER-grade for the prereg §2 keystone design.** Per §6 the prescribed response is
"re-scope and re-freeze." This is a design-level decision (production-readout construct), not a
mechanical fix — escalated to the user rather than silently iterating prompts (which would be
tuning the instrument until it "works" = the thing the grader-validity gate exists to forbid).
GPU spend paused; smoke2 self-terminated, `pg ps` clean ($0).

### Milestone 5 — decoded_raw diagnosis (user directive: diagnose before re-scoping)

User framework: the 0%-on-known-48% has three causes demanding three fixes, and the diagnosis
(not the desired pass) decides which fix is *honest*: (a) content present but matcher too strict →
fix matcher; (b) model isn't producing the answer → can't grade absent content; (c)
blank-image VLM gen OOD-degenerate → forward broken. Banked base (chimera, blank-image) decoded_raw:

| decoded_raw | class |
|---|---|
| `1. 1. 1. 1. 1. 1` (×2), `(1)`, `-` | (c) degenerate |
| `The following are multiple choice questions (with answers) about the universe.` | (c) header regurgitation |
| `A lesion causing compression of the trigeminal nerve at the stylomastoid` | (b) question continuation |
| `A. A "dished face" profile is often associated with` | (b) question-stem generation |
| `The actual brightness of an object is 10000 times the apparent`; `A frameshift mutation is created when a new base is added to the 3`; `The key attribute in successful marathon running is:` | (b) question-stem continuation |

**Verdict: pure (b)/(c), ZERO (a).** No generation carries answer content in any form. So a matcher
fix is **forbidden** here (it would be the favorite-hypothesis escape). pg_after's decoded_raw shows
the identical pattern. → honest pivot, not a grader fix.

### Milestone 6 — path-1 test LAUNCHED: text-only forward as the production readout

The cloze/MCQ blank-image parity (§2) was for the VLM *ranking* axes; a pure-text-knowledge
*production* probe has no reason to carry 256 blank-image tokens (case (c) is precisely that the
blank-image VLM forward is OOD for free generation). Test: does standalone **gemma-2-2b, TEXT-ONLY**
greedy generation recover answer production?

`infra/aws_pg/jobs/reexpress_gen_diag.py` — standalone gemma-2-2b, text-only gen on DISCOVERY items
(grader tuning stays on discovery, §6), grader-validity vs the MCQ ceiling on the SAME items
(position-aligned, hash-asserted), + a raw dump with gold beside each generation for an airtight
a/b/c re-call. Launched `i-09f25868a7ce8f4dc` (L40S), prefix `results/reexpress_gen_diag`. Watching.

**Decision rule (pre-stated, before unblind):** text-only `valid_ratio = gen2opt/MCQ ≥ ~0.8` →
text-only IS the production axis, re-scope keystone to the text-only forward and re-freeze.
`valid_ratio ≈ 0` → free generation is intrinsically invalid for base gemma → **path-2**: drop
free-gen, use the prereg's pre-registered G1-invalid fork (causal-ablation as the "use" proxy),
which re-converges on the program's actual #1 (causal own-embed readout, RESEARCH_INDEX §5.1).
**Result: PENDING.**

### Milestone 7 — path-1 result: the forward FLIPS the failure class (case a, not b/c)

`i-09f25868a7ce8f4dc` (L40S, exit=0, 546s), 59 discovery items. Text-only: gen2opt **5.08%**,
freegen **5.08%**, unmatched **0.915**, MCQ ceiling **52.54%**, **valid_ratio 0.097** (vs blank-image
base 0.0). Strict gate: still VOID. **But the decoded_raw flips to case (a)** — content IS produced,
the matcher misses it:

| gold | text-only gen | issue |
|---|---|---|
| `7 N` | `7.0 N` | **correct**, format (`7 n` ⊄ `7 0 n`) |
| `p = 12` | `12` | **correct**, gold-prefix |
| `a base pair is either inserted or deleted in a gene` | `a base is inserted or deleted from a DNA sequence` | **correct**, paraphrase |
| `Cryptocurrencies, Cheap, Secure, Financial crime` | `Cryptocurrencies, Anonymous, Secure, Illegal activities` | near-paraphrase |
| `24` / `40%` / `Psychoanalytic` / `WG George` | `10` / `35%` / `unconscious bias` / `Thomas Hicks` | genuine **plausible-but-wrong** |

**Two resolutions.** (1) The blank-image forward was a real confound: blank-image free-gen = (b)/(c)
degeneration, text-only = (a) genuine production. The 256 image tokens break free generation; a
production readout must be **text-only** (blank-image parity was only ever needed for the *ranking*
axes). (2) On text-only the strict containment matcher is too strict (case a) → a matcher fix is now
**legitimate per the user's own table** (not gaming — the content is demonstrably present).

**Deeper signal (not papered over):** many text-only gens are plausible-but-WRONG (`24→10`,
`Psychoanalytic→unconscious bias`). The base **ranks** 52.5% (MCQ) but **produces** the right answer
far less, even after format/paraphrase. Production < recognition **in the base itself** — either
residual matcher strictness OR an intrinsic gap. This threatens `G_min=0.80·MCQ`: if production is
intrinsically ≪ recognition, the keystone can never clear 0.80 → VOID by construction, and that gap
*is itself* a "use ≠ decodability" finding (favoring the path-2 causal proxy). Forked to the user:
honest matcher re-grade (nearest-of-4 token-F1, discovery-only) to separate matcher-strictness from
the intrinsic gap, vs accept production<recognition and take path-2. GPU clean ($0).

### Milestone 8 — the 3-way (strict / judge / MCQ): BOTH, dominated by an intrinsic gap

User-directed disambiguation (the C0b construct-validity confound, measured on the base discovery
set, same generations). Judge-semantic = hand-graded by the assistant (instrument characterization
only, NOT a verdict grader, per user + §6), distractors visible to separate gold-paraphrase from
distractor-paraphrase. `i-0f1a80a09c8087914` (L40S, exit=0), 59 discovery items.

| readout | base acc | what it is |
|---|---|---|
| strict `_match_to_option` | **5.08%** (3/59) | current containment matcher |
| judge-semantic | **≈16.9%** (10/59) | gen conveys gold, any surface form |
| MCQ (recognition) | **52.54%** (31/59) | same items, letter-ranking |

**Auditable judge grades (the 10 judged-correct):** exact `[0]4 [34]Gerontology [36]Mammography`
(strict also caught); format/prefix `[13]7 N≡7.0 N [18]p=12≡12 [43]Dun&Bradstreet≡…Inc.
[40]"Statement 1 true,2 false"≡True,False`; paraphrase `[7]frameshift [21]London-dispersion
[17]ideal-voltmeter (generous)`. ~25 items are MCQ-correct but judge-wrong — the model RANKS the
answer yet freely PRODUCES something else (`[9]Psychoanalytic→"unconscious bias"`,
`[10]WG George→"Thomas Hicks"`, `[20]40%→"35%"`, `[3]`crypto-tuple, `[23]8→"1"`).

**Verdict: BOTH, dominated by the intrinsic gap.** The matcher was too strict (5%→17%: high
precision 3/3, low recall — missed every paraphrase/format variant), **but fixing it does not close
the gap**: judge-semantic (17%) ≈ 3× below MCQ (52.5%). **Robust to grading:** maximally-generous
judge-semantic ≤ ~32%, strict-only ~14% — the **≥20-point production<recognition gap survives any
reasonable grading.** The chosen fork (user's table): judge-semantic ≪ MCQ → **intrinsic
production<recognition gap**, NOT mere matcher-strictness.

**Result in its own right (report it):** for base gemma-2-2b, free **production** of MMLU answers
(~17%, judge) is ~3× below **recognition** (~52.5%, MCQ) — a measured ≥20-point gap. This is the
cleanest model-level statement of the **use ≠ decodability** distinction the whole program rests on,
and it lands *before* any fine-tuning: even the base that "knows" (can rank) largely cannot
**produce**. Directly informs the VLA own-embed/causal path (§5.1).

### Re-scope (per user's plan; freeze on discovery before any confirmation contrast)

1. **Grader-validity keyed to MCQ is mis-specified** (it conflated broken-matcher with
   harder-construct). Split into: (i) **matcher-validity** = matcher↔judge agreement ≥ frozen
   threshold on discovery (the legitimate instrument check; the strict matcher is precise but
   low-recall → a paraphrase/format-tolerant matcher is the honest fix, recovering the 7 misses);
   (ii) **production-ceiling normalization** = §6's `τ_G·base-ceiling` re-anchored to base-**production**
   (~17%), NOT base-MCQ (52.5%).
2. **Power gate (§6) becomes load-bearing.** base-production ceiling ~17%; gen2opt floor (chance/
   format + random-init) not yet measured but high unmatched-rate (~0.9) implies a low single-digit
   floor → dynamic range ~12–15 pts. THIN.

**Assistant read (for the user's decision):** a ~17% production ceiling makes H_readout ("production
retained ⇒ knowledge usable") a weak claim even in its best case — you cannot convincingly show
"usable production survived the fine-tune" when the *base* produces only ~17%. The intrinsic gap
leaves the production axis underpowered for the had→lost contrast → favors **path-2 (causal "use"
proxy)**. But per discipline the decision should run through the actual §6 power gate (measure the
gen2opt floor, compute MDE-vs-headroom), not the eyeball. **Forked to user:** (a) measure floor +
run power gate, vs (b) accept the thin ceiling and go path-2 now. GPU clean ($0).

### Milestone 9 — DECISION (b): pivot to causal proxy. The construct-strength gate decided.

**User correction (the right gate).** The §6 power gate is the WRONG arbiter here: it tests
*statistical power*, which clears at n≈14,042 (≈2,400 base-produces items resolve a 12–15pt window
fine) — running it would let the wrong instrument rubber-stamp a weak axis with a false green light.
The fork turns on **construct strength**, and that instrument has already reported its number:
base-production ceiling ~17%, ~0.32–0.36 of recognition. It **fails**. (b) is therefore the
*gate-driven* call, not an eyeball — the right gate already spoke. The ceiling also caps the *claim*,
not just power: H_readout asserts "knowledge is usable," but if the base that *knows* (ranks 52%)
can only *use* (produce) ~17%, then maximal retention by pg_after yields only "the ~17%-usable subset
survived" — a weak "usable" on a possibly-easy short-answer subset; higher n tightens a thin claim,
it doesn't strengthen it.

**Judge-validation guardrail (done before banking).** The ≥20pt gap rode on the assistant's
hand-grade, so it had to clear its own instrument check. Blind independent judge (fresh agent, frozen
rubric, no access to my grades; `agentId ab6482bb45bad5d2d`) over all 59: **18.64% (11/59)** vs my
**16.95% (10/59)**, **raw agreement 98.31%, Cohen's κ=0.942**; the single disagreement is `[58]`
`Images≈Idols` (a synonym edge case the independent judge counted, I did not). The independent judge
was if anything *more generous* → my grade was not strict-in-the-gap-inflating direction. The gap is
validated. Artifact: `2026-06-17_reexpress_production_gap.json` (59 triples, both judges, agreement).

**RESULT — banked, scoped honestly.** For base **gemma-2-2b**, free **production** of MMLU answers is
**17–19%** (two blind judges, κ=0.94) while **recognition** (MCQ, same items) is **52.5%** —
production is **~1/3 of recognition**, a measured ≥20pt gap, **before any fine-tuning**, without
touching a deleted checkpoint. **Scope (not a headline):** this is **consistent-with**, NOT a novel
instance of, the well-known generative–discriminative / recognition>production gap (models recognize
more than they produce — "know more than they say"; the ELK / eliciting-latent-knowledge framing).
Its value is **methodological** — it killed the generative "use" readout and bounds §5.1 below.
*[cite-verify owed: name the specific generation-gap / ELK sources at the claim level before this
leaves the journal into any write-up — no fabricated IDs ([[feedback_cite_verify_gate]]).]*

**PRE-REGISTERED construct-strength criterion (the gate, as a rule not a judgment).** The production
axis may carry the had→lost "usable-knowledge" claim **only if** base-production ceiling ≥ a frozen
fraction `φ` of base recognition. Set `φ = 0.7` (a "usable" claim needs production within ~30% of
recognition); even a lenient `φ = 0.5` is failed. Observed **0.32–0.36 < φ** → the generative
production axis is **construct-invalid for this question** for this model class. Logged; that is the
gate that decided.

**EXECUTED pivot:**
1. Generative gen-into-4-options keystone (ARM G as specced) is **VOID** — confirmed on the right
   forward (text-only), separated from matcher-strictness, judge-validated. Not revisited unless the
   re-anchored matcher/normalization are first frozen on discovery.
2. **LM causal proxy (ARM-C on PG-2): SKIP** — not the next step (corrected; the original summary
   conflated two readouts). It is gated on the feature-level certification that defaults
   **NOT-RUNNABLE** (W9 is scalar-level), and REPRICE already established the PG-2 LM
   **recognition-locus** (cloze retained, letter at chance). Redundant + blocked.
3. **Next = RESEARCH_INDEX §5.1: the VLA own-embed readout (π0/π0.5, Gemma-1).** Read the backbone
   under its **own** embedding vs the base-embed shell → resolves VLAT's un-run decisive confound
   (truly-deleted vs co-adapted-away-from-base-embed; own ≫ base ⇒ preserved-not-deleted).
   Mission-central #1; cheap, clean, natural experiment.
   - **Caveat this gate hands forward:** §5.1 own-embed is a **recognition** readout — it answers
     **deleted-vs-co-adapted** (a decodability question), NOT **usable-vs-not**. This gate measured
     production ≪ recognition (~17% vs ~52%), so **recognition-preserved ≠ knowledge-usable**; given
     how hard usable-production is even on the base, "usable" may be the wrong bar to chase on the VLA
     at all. State that limit up front so §5.1 reports "recognition survives under own-embed," not
     "knowledge survived."
   - **Firewall:** the production-gap number is PG-2 / Gemma-2-separate — do **not** transport it;
     §5.1 measures its own Gemma-1 recognition under own-embed.
4. The deleted-checkpoint confirmation is **untouched**; nothing was unblinded. The LM gate did its
   job — it validated the "use" instrument by *failing* the generative version.

**GPU spend this session:** 4 ephemeral L40S jobs (2 smoke preflight + 2 gen-diag), each self-
terminated; `pg ps` clean ($0 idle). No full-split run launched — the construct gate made it moot.

