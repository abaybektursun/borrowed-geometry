# read-from-passage control — live research journal

Lab-notebook (judgment trace), distinct from the machine logs. Append at every milestone; never backfill
in batch. Prereg: `2026-06-20_read_from_passage_control_prereg.md`. Worktree `../ntm-frozen-gemma-rfp`,
branch `science/read-from-passage-control`.

---

**2026-06-20 · spec authored.** Question: is PCR's deployed-policy "deletion" an erased FACT or a dead
READER? Every PCR readout presupposes the backbone reads text; PCR's own matched-random-ΔW null floors
both axes, so "floors everything" is what generic damage looks like and PCR cannot yet separate its
"erasure" from a dead reader. MDE: the IDENTICAL cloze/MCQ readout on a no-stored-fact task (answer in
the prompt). Hypotheses H_reader-intact / H_reader-dead / H_partial-reader make opposite predictions on
one readout. Decision rule (reader_verdict) frozen in code before any data.

**2026-06-20 · implementation.** NEW science: `infra/pg/read_from_passage.py` — a seeded, content-hashed
fictional-entity 4-way in-context-recall generator (2-entity attribute binding; the 4 choices carry BOTH
entities' values so answering requires resolving the subject to the right sentence — reading, not keyword
spotting) + the `passage_cloze`/`passage_choice_logits` readout pair (verified text_eval scoring core +
forward reused verbatim; identical return shape). NEW orchestration:
`infra/aws_pg/jobs/read_from_passage_control.py` (PCR arm-builders + own-embed shell + matched-random-ΔW
null + paired bootstrap + split + own-vs-base-embed reused verbatim; adds the MMLU-recall co-arm, the
no-passage leakage arm, and `reader_verdict`). Figures `rfp_figures.py` (F1 reader ladder, F2 the
knowing-vs-reading dissociation).

**2026-06-20 · §13.3 weight-free dry-run GREEN.** `infra/aws_pg/jobs/rfp_dryrun.py` passes: generator is
deterministic (4-distinct choices, gold stated in passage, exemplar∩item entity-disjoint), item_hash
gives a clean discovery/confirmation partition, prompt blocks end exactly at "Answer:" and drop_passage
removes only the passage, and all four reader_verdict scenarios (intact/dead/partial/indeterminate)
resolve from planted summaries. Offline prompt eyeball confirms the binding construct + uniform gold
position + balanced attributes; no-passage version is genuinely unanswerable (fictional entity).

**2026-06-20 · smoke launched (AWS pg, `--no-weights`, HF-online).** `results/rfp_control_smoke`,
instance i-0b7d96db0d235f45a, arms {base, floor, pi0, matched_dw}, n=150 RFP + MMLU n_per_subject=1 +
no-passage base. Purpose: validate on real weights the one thing the dry-run can't — the real-tokenizer
[shared|sep] cloze split — plus the §13.1 dynamic-range gate (base ≫ floor on the synthetic task) and the
§13.4 leakage gate (base floors without the passage), and that the own-embed π0 shell + matched-ΔW null
build. This is calibration/discovery; the confirmation-half headline comes only from the full run after
freeze. *(awaiting smoke STATUS — append gate outcomes + the pre-unblind prediction next)*

**2026-06-20 · smoke STATUS=0 (i-0b7d96db0d235f45a, g6e.8xlarge L40S, torch 2.12.0+cu130, 667s). ALL
FOUR PRE-FREEZE GATES PASS.** Recomputed in-run (discovery/calibration, NOT the headline):
- §13.2 vocab-parity: max choice token id 235251 < 256000. OK.
- §13.1 **dynamic range**: base CEILING RFP cloze = **1.000**, FLOOR (random-decoder) = 0.160, span 0.84
  (boot CI 0.78–0.89). adequate=True. Base reads the task near-perfectly → the instrument has full power
  to detect a live reader.
- §13.4 **leakage**: base with passages REMOVED = 0.227 ≈ FLOOR (≪ midpoint 0.58). leaks=False → the
  answer needs the passage, not priors. The construct ("needs only reading") holds.
- label-shuffle on the CEILING = 0.287 ≈ chance → cloze axis tracks content (valid). own-embed π0 shell
  built (vocab 257152, 163 decoder keys swapped); matched-random-ΔW built (‖ΔW‖_F=630.6, 126 matrices);
  the real-tokenizer [shared|sep] cloze split held (no assertion).

**Discovery-scale signal (n=150, wide CIs — informs the prediction, is NOT the verdict):** base RFP
cloze 100% / MMLU 54.4%; floor RFP 16% / MMLU 33%; **π0 (own-embed) RFP cloze 29.3% (confirmation-half
30.3%, CI 0.197–0.408), MMLU 17.5% at floor (mmlu_at_floor=True — replicates PCR's π0 deletion)**;
matched-random-ΔW RFP cloze 25.3%. So π0's in-context reading sits ≈ the generic-damage null, far below
base's 100%.

**PRE-UNBLIND PREDICTION (logged before the full confirmatory contrast; honest, calibrated).** Going in
I expected H_reader-intact (in-context reading is more robust than parametric recall). The smoke moved me
off that. My prediction for the full-run **confirmation half**:
- π0 (own-embed) RFP cloze point estimate ≈ 27–31%. Verdict: **H_reader-dead ~0.45 / INDETERMINATE ~0.25
  / H_partial ~0.20 / H_reader-intact ~0.10.** The decider is π0 vs the matched-random-ΔW null (≈25%): I
  lean that π0 does NOT clearly beat generic damage at n=2000.
- π0.5 (lighter 27% embed overwrite): may read better — H_partial/intact ~0.40, dead/indeterminate ~0.60.
- own-vs-base-embed control (the key uncertainty): I predict π0 under base-embed reads only modestly
  better than under own-embed — NOT a clean interface-artifact recovery (~0.7). If it DOES fully recover,
  the verdict flips toward intact/interface-artifact.
- **Headline:** I predict PCR's "deployed-policy deletion = specifically-erased knowledge" gets
  **QUALIFIED / partially RETRACTED** — the deployed π0 backbone appears to have lost in-context text
  reading too (near generic damage), so the honest reading trends toward "little text ability of any kind
  survives," not "the knowledge specifically was erased." Stated in advance; the confirmation half decides.

**2026-06-20 · FREEZE.** Four pre-freeze gates green → prereg frozen at tag `rfp-freeze-2026-06-20`
(commit c178f23). Launching the full confirmatory run next (all 7 arms, n=2000, full MMLU-recall
dissociation, n_boot=1000).

**2026-06-20 · infra note.** First two full-run launches failed (`InsufficientInstanceCapacity` across
g6e.8xlarge + p5.4xlarge, all AZs; 0 stuck instances, G quota free — genuine transient capacity). An
autonomous retry-launch loop (8-type fallback, --detach + separate watch so a mid-run failure never
relaunches) caught capacity on the first retry → g6e.8xlarge i-0fbd9982b04daaf9c.

**2026-06-20 · UNBLIND (once).** Full run STATUS=0 (5551s). §11 grid filled in the result doc.
- Controls all valid: base CEILING rfp_cloze 99.55% / MMLU 41.80%; FLOOR (random-dec) 26.90%/24.60%;
  matched-random-ΔW null 23.45%; no-passage base 24.85% ≈ FLOOR (leaks=False); label-shuffle 24.50% ≈
  chance; own-vs-base-embed NOT an artifact for either policy; MMLU π0 24.16% replicates PCR exactly.
- **π0: H_reader-dead, robust on all 3 splits.** rfp_cloze 25.1% (conf 26.0%); rfp−null CI straddles 0
  on every split → indistinguishable from generic damage. MMLU 24.16% at floor.
- **π0.5: frozen-confirmation H_reader-dead but FRAGILE → honest H_partial-reader (weak).** rfp_cloze
  stable ~31% across splits, beats the generic-damage null on all 3 (full rfp−null CI [0.048,0.106]); the
  confirmation "dead" label is a noisy-floor artifact (per-split FLOOR swings 29.8/24.0/26.9). ~69 pp
  below base either way.
- **Reading and recall co-vary (die together); H_reader-intact FALSIFIED.** No knowledge-specific
  dissociation. PCR's "deletion = specifically-erased knowledge" RETRACTED/QUALIFIED *within PCR's own
  instrument* to "no free-standing text ability (recall or reading) survives in the backbone-as-text-model."

**2026-06-20 · prediction outcome.** Logged pre-unblind: H_reader-dead/indeterminate ~0.70 for π0,
QUALIFIED/RETRACTED headline. Both landed (I'd entered expecting H_reader-intact). 

**2026-06-20 · critic fold.** Independent adversarial audit: SUPPORTED-WITH-QUALIFICATION. Recomputed the
verdict by hand (consistent), confirmed controls, mandated the π0.5-fragility caveat (folded into the
result). Figures regenerated post-critic (honest F1 title, corrected F2 caption, new F3 split-sensitivity
panel). Scope limit recorded: the text-shell readout cannot separate "faculty gone" from "shell is OOD
for a policy backbone" — but the same limit binds PCR, so the retraction holds within the instrument.
Mission: a guardrail/diagnostic result (does NOT clear predictive∧novel∧practical); it protects the
lineage's loudest claim from a confound and sharpens the next question (probe the policy's NATIVE forward,
not a text-shell extraction).
