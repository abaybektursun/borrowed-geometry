# DRAFT — Neel Nanda MATS form answers (matrix version, 2026-09-02)
> ## ✅ 2026-09-03 — instrument alarm raised and resolved the same day; no number in this document changed.
> A control found that the blank-image MMLU letter readout scores an off-format token surface (the image
> processor appends a newline, so the model answers with the no-space letter). Re-measured on both surfaces,
> same items, same forward: the accuracies are identical (healthy 0.421 vs 0.421; fine-tuned 0.333 vs 0.316;
> confirmation half 0.193 vs 0.193) because the four-way ranking is surface-invariant, and the pipeline
> reproduces the banked per-item vectors exactly. The claims stand.
> One real caveat survives and belongs in any write-up: the blank-image shell itself costs the healthy model
> 0.158 accuracy (0.579 text-only → 0.421 in the shell, on both surfaces), so the shell baseline is not the
> model's unconstrained ability and install claims should carry the text-only number beside them.
> A separate, older defect is unaffected and still stands: the crosscoder behind "the features are preserved"
> had FVU 8.6 and is VOID (C6). Detail: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.



**Status: post-CARREL draft.** Numbers are cited by ID from `studies/lineage/CLAIMS_LEDGER.md`
(C1–C13), every one read at its artifact on 2026-09-02. Before submitting: the user re-verifies
C1, C4, C5 at the artifacts personally. Deadline Fri Sept 4, 11:59pm PT.

---

## 1. What question did you try to answer?
As a pretrained language model is fine-tuned into a production model (a vision-language model,
then a robot policy), does it keep the *skill* and the *knowledge* behind a capability — say MMLU?
Is the knowledge deleted, or does one step of *using* it break? Where in the network does the
change that matters sit? And how much fine-tuning on MMLU does it take to get the skill, and the
knowledge, back? I measured this on public lineages where every stage is released (gemma-1 →
PaliGemma-1 → π0/π0.5; gemma-2 → PaliGemma-2), with two readouts on the same items, a causal
grafting sweep, and recovery curves. The last question is the safety one: a "forgotten" dangerous
capability whose dose-to-recover is small was never forgotten.

## 2. Why is it interesting / why did you choose it?
(1) "Fine-tuning destroyed X" is almost always measured by one readout. If the knowledge is intact
and only an answer-production step died, capability-loss claims, unlearning evaluations and
model-diffing audits are all measuring the wrong object. (2) Real production fine-tunes are rare
substrate: PaliGemma-2 is a Google-scale install whose text MMLU is destroyed, and both ends are
public — no lesion I could train for $44 comes close (I tried; C11). (3) The question is
answerable causally: graft the healthy model's activations into the broken one and see where the
capability comes back.

## 3. What conclusions have you reached about this research problem?
1. **The split replicates across two generations [C1, C2].** The letter readout loses most of its
   above-chance margin (0.86 on gemma-2 → PaliGemma-2; 0.85 on gemma-1 → PaliGemma-1) while the
   content readout is dented (0.38; 0.45) and read-from-passage survives (0.63 vs 0.995 base).
   The robot-policy hop is a different kind of loss: π0 loses letter, content and reading together
   [C3].
2. **Causally, the knowledge is there and a late stage died [C4].** Grafting the healthy model's
   residual activations into the broken PaliGemma-2 decoder restores nothing at layers 0–14 and
   all of MMLU (47.0 %) from layer 22 on, with a five-layer transition; the content readout after
   the graft (0.467) is above the healthy model's own (0.442).
3. **But it is not a band of broken weights [C5].** Copying the healthy weights for those layers
   back restores nothing (R = 0.02 for layers 16–22; 0.00 for 16–25; no single layer carries it)
   and removes the fine-tune's vision skill (RefCOCO 0.31 → 0.00). The converse graft shows the
   broken model's own mid-stack state already destroys a healthy suffix from layer 10: the install
   re-coded the middle and co-adapted the late layers. Activation-level locality without
   weight-level locality.
4. **A change detector agrees; my dictionary diff was voided [C6, C7, C8, C9].** CKA at layer 12
   reads 0.59 and passes its planted-change control. The crosscoder I trained on the pair's text
   activations said "preserved" — with a reconstruction error 8.6× worse than predicting the mean,
   so that reading is void. A well-fit crosscoder on the same pair (from earlier in the program)
   finds no new features, but on image-dominated activations; whether a well-fit dictionary is
   blind on the MMLU-text forward is untested and stated as such.
5. **Recovery is cheap for the skill; the robot hop erases re-learnability [C14, C15, C16].**
   Fine-tuning PaliGemma-2 on MMLU returns 81 % of the letter margin by 16k items while the content
   readout does not move; a fair scratch init recovers nothing (0.02 vs 0.66). PaliGemma-1
   re-learns MMLU far faster than scratch, and π0 no better than random — the second hop destroyed
   not just the content but the ability to get it back, and no component of the network carries
   that ability.

## 4. Technical setup — what I quantify and how.
**Pairs.** gemma-2-2b vs PaliGemma-2-3b: the released VLM is the "after"; swapping its decoder
back to base gives the matched "before" (no training; vision parts bit-identical; fail-loud
gates). gemma-1-2b, PaliGemma-1, π0, π0.5 with a reattached language head (own tied head and base
head both measured).
**Readouts on the same items, paired by hash:** letter accuracy (5-shot, next-token probability
on A–D); content score (choices hidden, log-likelihood of the answer text); read-from-passage;
linear CKA on paired layer-12 residuals (validated: identical 1.0, independent 0.11, planted 0.73).
**Grafts.** Donor forward on identical inputs; capture the layer-L residual; replace the
recipient's layer-L output; R(L) = recovered fraction of the lost margin; both directions; 26
layers. Weight transplant: copy healthy parameters for a set of layers into the broken model and
run it alone; `none`/`all` sanity configs reproduce the baselines per item; restore-and-recheck
after every config.
**Controls.** Self-graft must equal unpatched accuracy exactly; mismatched-item grafts give the
null band (T = max(2 × band, 0.10)); pass-2 layers by a frozen bracketing rule; predictions logged
before unblinding; unblind once; item bootstrap CIs on every number.

## 5. What is the strongest evidence you found against these hypotheses?
- Against "only the readout broke": content margins did drop (0.38 and 0.45), and on the
  robot-policy hop everything drops — the split is a property of the install hop, not of
  fine-tuning in general.
- Against "the lesion is a late band": the weight transplant of that band restores nothing [C5],
  so BROCA's "late reader" is a statement about activations, not weights. I say so.
- Against my own instrument: the crosscoder's headline was voided by its own FVU [C6], and it
  had travelled in my summaries for days without the qualifier. The ledger and validity gates in
  the repo exist because of this.
- Against the gemma-3 replication: my own lesions never reached the pre-registered damage bar
  [C11]; reported as the negative it is.

## 6. What are the biggest limitations to your results? Could you have addressed them?
- Two lineages, one family (Gemma), 2–3B, one hop kind (vision install) — and scale, the axis my
  question needs most, is the one I have least of. The matrix in the doc adds a 2025 chain of the
  same shape (Qwen3-4B → Molmo2 → MolmoAct2), a frontier-scale open vision install (DeepSeek
  V4-Flash → Vision-Exp, 284B), PaliGemma-2 at 10B, and the recovery curve at every scale — with
  each row's confounds written down
  (instruct parent; FP8-vs-FP4 experts, so the Base → Flash hop is excluded; MoE; cached-donor
  grafting proven equivalent by the identity gate first). Not addressable in the task's clock.
- The letter readout is a format, not a knowledge oracle; cloze is a second format;
  read-from-passage separates reading from recall.
- 285 items → SE ≈ 0.16 on a restoration fraction; rules use margins; row 4 gets ≥ 570 items.
- Forward-condition parity holds within a row only; across rows I compare normalised drops, never
  raw accuracies across generations.
- The dictionary-blindness question is untested at good fit [C8]; the cheap test ($3) is
  specified.

## 7. How did you use LLMs, which ones, and how did you make sure they weren't giving you slop?
Honestly and centrally: my hands-on time was roughly two hours; Claude (Fable 5.1 in Claude Code)
executed the work under a rigor contract I set — pre-registration with kill conditions,
thresholds frozen on control data, every number read from its run artifact, a different-model
critic pass before belief. I chose the question, the pairs and the standard; reviewed at the
gates; made the calls at forks. The agent wrote and launched everything. The most useful thing I
did was ask a plain question late — "how do we know the crosscoder was right?" — which voided my
own headline. That failure is the honest part of this answer: an artifact-only rule stops numbers
from being wrong, but it did not stop a caveat from being dropped between summaries. The fix is
structural and in the repo now: a claims ledger with statuses that all prose must cite, validity
triples that stamp instrument readouts VOID, and a mandatory audit of prior measurements before
any spec. What I checked hardest: headline numbers and frozen rules. What I checked least:
agent-verified literature (none load-bearing).

## 8. What, if any, prior experience do you have with mechanistic interpretability? (~100 words)
I run a multi-month program on what fine-tuning preserves vs changes, at the weight and activation
level, across public lineages with every stage released: consensus subspaces across a
24-fine-tune family, activation atlases, cross-model causal patching, optimizer-level
interventions. Evidence I can do good research: (1) I found a subspace no fine-tune in the family
moves and established it by matched-null intervention; (2) when an energy-matched null inverted
one of my own headline results ~5×, I reported the inversion and retracted; (3) this application
contains a voided headline, a fired kill condition and a partial redo I caught, all reported.

## 9. (Optional) Anything else important about the project?
Novelty was checked adversarially at the claim level: cross-model patching between a base and its
fine-tune exists (CMAP; one-direction unlearning-depth patching), as do cross-model affine maps for
steering transfer; the bidirectional graft curve on a production fine-tune, the
activation-versus-weight locality contrast, and the letter/content split replicated across two
generations of one lineage appear unclaimed. Full pre-registrations, journals, fired killers,
voided runs and a claims ledger with per-claim status back every number. The matrix program is now
running in the public repo, outside this task's clock; no numbers from it are imported here.
