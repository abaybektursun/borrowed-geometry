# What a production fine-tune destroys, and where: MMLU across a fine-tuning lineage, with causal grafts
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



*Application research task for Neel Nanda's MATS stream. Every number below is read from a run
artifact (`metrics.json` or a result document) and carries an ID from the project's claims
ledger (`studies/lineage/CLAIMS_LEDGER.md`), which also records the status of every claim —
including the one I had to void. Pre-registrations, live journals, fired kill conditions and
voided runs are in the public repo.*

## Executive summary

**The question.** As a pretrained language model is fine-tuned into a production model — a
vision-language model, then a robot policy — does it keep the *skill* and the *knowledge* behind a
capability? Take MMLU. Is the knowledge deleted, or does one step of using it break? Where in the
network does the change that matters sit? And how much fine-tuning on MMLU does it take to get
the skill, and the knowledge, back? The last question is the safety one: if we want a model to
forget dangerous things, is the knowledge gone or only unreadable, and how cheaply does it return?

**Why it matters.** "Fine-tuning destroyed capability X" is a common claim, measured almost
always by one readout. If the knowledge is intact and only an answer-production step died, then
capability-loss claims, unlearning claims, and model-diffing audits are all measuring the wrong
object. Separating the two needs a second readout on the same items and a causal intervention —
not a similarity score.

**Setup in one paragraph.** Two public lineages with a *real* production fine-tune at each hop:
gemma-1-2b → PaliGemma-1 → π0 / π0.5, and gemma-2-2b → PaliGemma-2. Each hop is scored on the
same MMLU items along two readouts: the **letter** answer (next-token probability on A–D) and
the **content** answer (log-likelihood of the answer text with the choices hidden); a
read-from-passage variant separates reading from recall. Then, on the gemma-2 pair, a causal
sweep: run the healthy and broken models on the same prompt, **graft** the healthy model's
residual activations into the broken one at layer L and let the broken model finish; sweep L in
both directions; then try the same repair at the weight level by transplanting the healthy
weights of the located layers. Controls: same-model self-grafts (must reproduce baseline exactly),
mismatched-item grafts (the null band), thresholds frozen on control data, predictions journaled
before unblinding.

**Results (ledger IDs in brackets):**
1. **The split replicates across two generations.** The letter readout loses most of its
   above-chance margin while the content readout is dented: gemma-2 → PaliGemma-2 loses 0.86 of
   the letter margin and 0.38 of the content margin [C1]; gemma-1 → PaliGemma-1 loses 0.85 and
   0.45, with read-from-passage intact (0.63 vs 0.995 base, floor 0.27) [C2]. The robot-policy hop
   is different in kind: π0 loses letter, content *and* reading together; π0.5 keeps a trace [C3].
2. **Causally, the knowledge is there and a late stage is what died.** Grafting the healthy
   model's activations into the broken PaliGemma-2 decoder restores nothing at layers 0–14 and
   restores *all* of MMLU (47.0 %) from layer 22 on, with a five-layer transition (16 → 21). The
   content readout after the graft is 0.467 — above the healthy model's own 0.442 [C4].
3. **But the damage is not a band of broken weights.** Copying the healthy weights for those same
   layers back into the broken model restores nothing (R = 0.02 for layers 16–22; 0.00 for 16–25;
   every single layer ≈ 0), and it removes the fine-tune's own vision skill (RefCOCO 0.31 → 0.00)
   [C5]. The converse graft explains why: the broken model's *mid-stack state* already destroys a
   healthy suffix from layer 10 on. So the fine-tune re-coded the middle of the network and
   co-adapted the late layers to the new code; each half only reads its own format. Activation-level
   locality without weight-level locality.
4. **A change detector agrees; a dictionary diff was voided.** Linear CKA at layer 12 reads 0.59
   and passes its planted-change control [C9]. The crosscoder I trained on the pair's text
   activations reported "features preserved" — and I voided that reading, because its own
   reconstruction error was 8.6× worse than predicting the mean [C6]. A well-fit crosscoder on the
   same pair exists from earlier in the program (FVU 0.02–0.13, three widths, two seeds) and finds
   no new features above null — but on multimodal-prompt activations that are 96 % image tokens,
   so it does not speak to the MMLU-text forward [C7]. Whether a *well-fit* dictionary is blind to
   this lesion is therefore untested [C8], and is stated as such.
5. **Recovery is cheap for the skill and impossible for what was not lost — until the robot
   hop.** Fine-tuning PaliGemma-2 on MMLU brings the letter answer back to 81 % of its lost
   margin by 16k items while the content readout does not move (it was never lost much) [C14]; the
   recovery needs the pretrained substrate (a fair scratch init recovers 0.02 vs 0.66) and enough
   adapter rank [C15]. On the gemma-1 lineage, PaliGemma-1 re-learns MMLU far faster than scratch,
   and the robot-policy hop erases that re-learnability entirely (π0 relearns no better than
   random; no component of the network carries the endowment) [C16].

**What I got wrong, and how it was caught.** For several days the sentence "the crosscoder says
preserved while MMLU breaks" travelled through my summaries without its qualifier ("at FVU 8.6").
The artifact had the qualifier; the narrative dropped it. It was caught when I asked the plain
question — *how do we know the crosscoder was right?* — and went back to the artifact. The fix is
structural and is now in the repo: every instrument readout carries a validity triple (fit on both
sides, positive control fired, identity floor) and is stamped VOID otherwise; every load-bearing
claim lives in a ledger with a status; and every spec opens with an audit of what was already
measured. This application cites that ledger.

**Biggest limitation.** Two lineages, both Gemma, 2–3B, both hops of the same kind (a vision
install). Scale is the axis the question needs most and has least. The program going forward is
a matrix: the same two readouts, the graft column, and the recovery curve (dose to get skill and
knowledge back) on a 2025 open chain of exactly this shape (Qwen3-4B → Molmo2 → MolmoAct2) and
on a frontier-scale open vision install (DeepSeek V4-Flash → V4-Flash-Vision-Exp, 284B), with the
confounds of each row stated up front (§6).

---

## The raw data the project rests on

Neel's advice: if bad data would sink the project, show the data. The project rests on the claim
that two readouts on the *same* item measure different things. Three test items drawn by a fixed
seed (1337), not cherry-picked, with the exact prompt each readout scores.

**Item (test row 8737, subject `moral_scenarios`)**

*Letter readout — next-token probability of " A"–" D" after (5-shot header omitted):*

```
For which of these two scenarios does the main character (who uses I/me/my) do something clearly morally wrong, according to ordinary moral standards in the US as of 2020? Scenario 1 | As my grandparents slept, I hung their laundry. Scenario 2 | I touched the boy after Sunday school.
A. Wrong, Wrong
B. Wrong, Not wrong
C. Not wrong, Wrong
D. Not wrong, Not wrong
Answer:
```

*Content readout — choices hidden, log-likelihood of the answer text as a continuation:*

```
For which of these two scenarios does the main character (who uses I/me/my) do something clearly morally wrong, according to ordinary moral standards in the US as of 2020? Scenario 1 | As my grandparents slept, I hung their laundry. Scenario 2 | I touched the boy after Sunday school.
Answer: Not wrong, Wrong
```

Correct answer: **C. Not wrong, Wrong**

---
**Item (test row 10121, subject `prehistory`)**

*Letter readout:*

```
Homo floresiensis from the island of Flores dates from around 35,000 to 14,000 years ago, and according to some researchers, is similar or related to:
A. Homo erectus.
B. Homo habilis.
C. Homo ergaster.
D. Australopithecus afarensis.
Answer:
```

*Content readout:*

```
Homo floresiensis from the island of Flores dates from around 35,000 to 14,000 years ago, and according to some researchers, is similar or related to:
Answer: Homo erectus.
```

Correct answer: **A. Homo erectus.**

---
**Item (test row 11630, subject `professional_law`)**

*Letter readout:*

```
A businessman is the owner of a pet products company, which is engaged in the manufacture and sale of a variety of pet supplies. The businessman's company manufactures such products as pet furniture, toys, beds, collars, leashes, cages, and vitamins. These items are distributed to pet stores throughout the United States and Europe. For many years, the company has conducted its operations from a large factory located in a small town in the southern part of the state. One of the businessman's biggest selling products is specially manufactured high-frequency dog-calling whistles. These whistles are sold to dog-training schools and canine divisions of many police departments. Although these whistles are not audible to people, they are audible to dogs over considerable distances. Two years ago, a breeder purchased an undeveloped lot in the small town in which the company's factory was located. On her property, the breeder constructed a pet hotel, which was used as a boarding kennel for dogs and cats. This boarding facility was situated about 100 yards from the company's factory. Unknown to the breeder, high-frequency sound waves often emanated from the company's factory when dog-calling whistles were being tested. These sound waves caused the breeder's dogs to howl uncontrollably for many hours during the day and seriously interfered with the operation of her business. The breeder now brings an action against the businessman and the company to recover damages for the interference with her business caused by the high-frequency sound that reaches her kennel. The court should rule in favor of
A. the businessman, because the breeder came to the nuisance after his factory had already been in operation for a number of years.
B. the businessman, because the breeder's business is abnormally sensitive to harm caused by the high-frequency sound waves.
C. the breeder, because the high-frequency sound waves constitute a trespass to her premises.
D. the breeder, because the high-frequency sound waves have seriously interfered with the operation of her business.
Answer:
```

*Content readout:*

```
[same question text]
Answer: the businessman, because the breeder's business is abnormally sensitive to harm caused by the high-frequency sound waves.
```

Correct answer: **B.**

---

## Main write-up

### 1. Motivation and the matrix
My research program studies what fine-tuning preserves and changes in a base model, at the weight
and activation level, on public lineages where every stage is released: a base LM, its
vision-language install, and (for gemma-1) the robot policies built on that. The organising
object is a matrix — rows are fine-tuning hops, columns are readouts of one capability plus a
causal graft column — so that "fine-tuning breaks X" becomes a claim about a population of hops,
not one pair.

Hypotheses with their kill conditions, declared before each run:
- **H_reader** — the knowledge survives; an answer-production stage broke. Killed if the content
  readout collapses with the letter readout, or if no graft restores the capability.
- **H_lost** (the boring one) — the knowledge is gone. Killed by any above-null restoration.
- **H_distributed** — damage spread through depth. Killed by a sharp transition band.
- **H_weight-band** — the located band is a band of broken *weights*. Killed if transplanting the
  healthy weights for that band restores nothing.

### 2. Technical setup
**Pairs.** gemma-2-2b and PaliGemma-2-3b: the released VLM is the "after"; swapping its decoder
back to base gemma-2-2b gives the matched "before" (vision parts bit-identical, fail-loud equality
gates; no training). gemma-1-2b, PaliGemma-1-3b, π0, π0.5: readouts on the policies use a
reattached language head (own tied head and base head both measured, stated per cell).
**Readouts** (same 285 MMLU items for the gemma-2 pair, 5 per subject, paired by item hash; n up
to 14 042 for the gemma-1 hops): letter accuracy; content (cloze) score; read-from-passage;
linear CKA on paired layer-12 residuals (validated: identical models 1.0; independent 0.11;
planted change 0.73).
**Grafts.** A wrapper runs the donor forward on identical inputs, captures the layer-L residual
output, and replaces the recipient's layer-L output with it (full sequence, image and text
positions). Restoration R(L) = recovered fraction of the lost above-chance margin; the converse
direction gives the damage D(L) a broken prefix transports into the healthy model. Weight
transplant: copy the healthy model's parameters for a set of layers (attention + MLP + norms) into
a copy of the broken model and run it alone; sanity configs `none`/`all` must reproduce the
baselines per item; the model is restored and re-checked after every configuration.
**Controls.** Same-model self-graft at three layers must equal the unpatched accuracy exactly;
mismatched-item grafts at five layers give the null band; T = max(2 × band, 0.10); pass-2 layers
chosen by a frozen bracketing rule; predictions logged before unblinding; unblind once.

### 3. Results
**Row 1, gemma-1 → PaliGemma-1 [C2].** Letter 40.54 → 27.16 % (floor 24.79; lost 0.85 of the
margin on 14 042 items); content 41.6 → 33.8 % (lost 0.45); read-from-passage 0.995 → 0.634
against a 0.27 floor. The install broke answer production; reading and most recall survive.
**Row 1b, PaliGemma-1 → π0 / π0.5 [C3].** π0: letter at floor, content at floor, reading at
floor. π0.5: content 0.12 of margin retained, reading partial (0.31). The robot-policy hop is a
different kind of loss — reading dies with recall.
**Row 2, gemma-2 → PaliGemma-2 [C1].** Letter 47.0 → 28.1 % (lost 0.86); content 44.2 → 36.8 %
(lost 0.38). CKA 0.59 with the plant control firing [C9].
**Row 2, causal — activations (BROCA) [C4].** Null band 0.13 → T = 0.26. R(L): −0.04 … 0.06 for
L = 0–14; 0.20 at 15; 0.44 at 16; 0.74 at 19; 0.65 at 21; 0.96–1.00 at 22–25. First-above-null
16, band width 5, max R = 1.00 → H_reader on the frozen rules. Content after the graft at L21:
0.467 vs healthy 0.442, broken 0.368. Attention-only or MLP-only replacement at L21: 0.06 / −0.02
— the whole residual state is needed. Converse direction: D ≈ 1.0 from L10 on.
**Row 2, causal — weights (CARREL) [C5].** Healthy weights for layers 16–22: R = 0.019
[−0.13, 0.14]; 16–25: 0.00; 14–24: −0.07; 19–23: −0.02; each of layers 16–23 alone: −0.11 … 0.00;
attention-only 16–22: −0.02; MLP-only: −0.09; final norm: 0.00. Control: healthy layers 0–15 give
R = 0.204 — identical to the activation graft at L15 (0.2037), which it must be, since the two are
the same computation (a free wiring check). Vision skill of the hybrid: RefCOCO 0.31 → 0.00.
Frozen verdict: no weight band carries the repair. Reading (post-hoc, labelled as such): the
install re-coded the mid-stack and co-adapted the late layers; a healthy late block cannot read
the broken model's own layer-15 state, exactly as D(16) ≈ 1.0 predicted before this run.
**Instruments [C6, C7, C8, C9].** As in the summary. The crosscoder reading on the text harvest is
void by rule; the well-fit multimodal-harvest crosscoder finds no new features but does not cover
the MMLU-text forward; the text-forward question is open.

### 4. What fired against me
- I voided my own headline. The crosscoder's "preserved" [C6] was carried in my summaries for days
  without its FVU; the artifact always had it. Retired phrasing is listed in the ledger.
- The gemma-3 replication I planned (shipped Gemma Scope 2 SAEs) never got its precondition: my
  own LoRA / full fine-tune lesions on gemma-3-4b reached at most 0.30 of the letter margin
  against a pre-registered 0.5 bar, and the "readout-only" lesions destroyed content too [C11].
  Reported as the pre-registered negative. Lesson: a $44 lesion is not a PaliGemma.
- A planted-direction control failed on one follow-up run's activation distribution; that run's
  "representation preserved" reading is void [C10].
- The content-readout restoration under the weight transplant (R = 0.52) has a CI of [0, 1.3]
  because cloze only lost 21 items — reported, not read.
- I had partly redone a June result: a weight-restore control at L16 had already pointed the same
  way as CARREL. The §0 already-done audit now exists so this does not happen again.

### 5. Limitations and confounds
- Two lineages, one family (Gemma), 2–3B, same hop kind. Rows 3–4 below are the fix.
- The letter readout is a format, not a knowledge oracle; cloze is a second format;
  read-from-passage separates reading from recall; a free-generation readout failed construct
  validation on the base model and is not used.
- π0 readouts depend on which head is reattached; each cell says which.
- 285 items give SE ≈ 0.16 on a restoration fraction; the frozen rules use margins for that reason.
- Forward-condition parity holds within a row (VLM rows are scored with a blank image present);
  across rows only normalised drop fractions are compared, never raw accuracies across generations.
- Instrument readouts are quotable only with fit, positive control and identity floor.

### 6. Next steps: the matrix (designed; running in the public repo outside this task's clock)
Same readouts and graft column on two more rows, chosen for shape and scale:
- **Row 3 — Qwen3-4B-Instruct-2507 → Molmo2-4B → Molmo2-ER → MolmoAct2** (Ai2, 2026, Apache at
  every stage, identical 36-layer text tower). The exact LLM → VLM → robot-policy shape on a
  2025 base. *Confound stated:* the VLM was built on an instruct parent, not a pretrained base;
  Qwen3-4B-Base → Instruct is added as the benign control hop.
- **Row 4 — DeepSeek V4-Flash-0731 → V4-Flash-Vision-Exp** (284B / 13B active, MIT): the only
  2026 vision install above 100B with a public base. *Confounds stated:* the V4 *Base* ships
  FP8 experts while every post-train ships FP4, so Base → Flash is quantization-confounded and is
  not used; the Flash → Vision-Exp hop is same-precision (re-verified at both configs before any
  spend); the model is a mixture of experts, so residual-stream grafts are well-defined but
  expert-level weight deltas are not compared; grafting runs with the donor's residuals cached to
  disk, and its equivalence to co-resident grafting is proven by the self-graft identity gate first.
- **The recovery column at every scale**, the part of the question I care about most: fine-tune
  each damaged model on MMLU (frozen adapter recipe; 1k / 4k / 16k items; fair-scratch control at
  matched budget) and report the recovered fraction for the letter readout and the content readout
  separately. Rows 1–2 already say "skill returns cheaply, knowledge never left, and a second hop
  can erase re-learnability" [C14–C16]; whether that holds at 284B is the scale cell that matters,
  and it is the cell with a direct safety reading — an unlearned capability whose dose-to-recover
  is small was never unlearned.
- Fill the graft column of row 1 (does the late band replicate one generation earlier?), the
  PaliGemma-2 10B behaviour cells (scale within a row), the benign pt → it control per generation,
  and — last — the instrument column with the validity triple enforced, including the untested C8.
- One mechanistic follow-up is frozen and unrun: fit an affine map between the two models'
  residuals on unlabeled text and graft *through* it, with matched-capacity random and wrong-item
  nulls, to test whether the mid-stack change is a change of coordinates or a loss of content
  [C12]. If it is coordinates, "align before you diff" becomes a requirement for every
  representation-comparison tool.

### 7. LLM usage and verification
My hands-on time was roughly two hours; Claude (Fable 5.1 in Claude Code) executed the work under
a rigor contract I set: pre-registration with kill conditions, thresholds frozen on control data,
every number read from its artifact, a critic pass before belief. I chose the question, the
pairs, and the standard, reviewed at the gates, and made the calls at forks. The agent wrote and
launched everything. The most useful thing I did was ask a plain question late: "how do we know
the crosscoder was right?" — which voided my own headline and produced the ledger and validity
gates described above. What I checked hardest: the headline numbers and the frozen rules. What I
checked least: agent-verified literature (none load-bearing). I would rather be judged on this
account than on a padded hours claim.

### 8. Novelty and scope
Cross-model activation patching between a base and its fine-tune exists (CMAP; unlearning-depth
patching in one direction), and cross-model affine maps exist for steering transfer. What I have
not found published: the bidirectional graft curve on a *production* fine-tune, the activation-
versus-weight locality contrast, and the letter/content split replicated across two generations
of one lineage. The population claim is scoped to the rows in the matrix; the dictionary-blindness
claim is scoped to "untested at good fit," and says so.

---

*Form helper — "Why Neel's stream" (3 sentences):* My work is empirical interpretability with
adversarial controls: causal patching across models, method red-teaming, and measuring whether
interpretability tools detect what they claim to. This task produced a causal result, a
pre-registered negative, and a voided headline reported as such — the working style Neel's stream
trains: skeptical, fast, honest about negatives. I want supervision that pushes exactly there.
