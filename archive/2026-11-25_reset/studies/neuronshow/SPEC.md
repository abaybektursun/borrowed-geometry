# NEURONSHOW — pre-registration

2026-10-26. Branch `neurons/show`, worktree `../interp_research-neuronshow`, started at `neurons/rw` 25fd077e. The plan is
`studies/neuronshow/HANDOFF.md` (owner-approved), with the director's four corrections (§12). This file, `plan/plan.json`,
the job, its dry run and the scorer are frozen by the commit that adds them. No GPU run, no judge answer and no sample of
this study exists before that commit.

## 0. What is measured, in one paragraph

Fifteen MLP-neuron poles of three base models (Qwen3-4B-Base Q4B, Gemma-3-4b-pt G4, Olmo-3-1025-7B O7) are pushed with
NEURONRW's residual hook while the model answers six question prompts. Per pole and kept prompt there are three cells of 20
samples: unsteered, target pushed, and a matched control pole pushed at the same dose. M3 (promoted-token and label-word
presence) and M4 (repetition) are rule-based and computed here. M1 (blind three-way: which description fits the neuron that
produced this text) and M2 (is the text still an answer) are judged later by the director's Claude Code Sonnet subagents on
batch files this stage writes. The pre-registered core, H-register, reads M1 and M2 on the six register neurons.

## 1. Question and hypotheses

Question: on a prompt with a stake, does pushing a neuron change the answer toward the neuron's job, beyond what pushing a
same-layer pole of matched output norm does, while the text stays an answer?

**H-register** (handoff §5). On at least 3 of the 6 register neurons, on at least half of their kept prompts, the target
cell's M1 rate exceeds the control cell's M1 rate by at least 0.30, while the target cell's M2 rate is at least 0.5.
Refuting observation: fewer than 2 register neurons have such a cell on any prompt. Rules, branches and power: §8.

Everything else (topic and read-against-write neurons, the dose story, M3, M4, every sample shown on the page) is
exploratory and is reported as such.

## 2. Literature

- AxBench (Wu, Arora, Geiger, Wang, Huang, Jurafsky, Manning, Potts; arXiv 2501.17148 v3, HTML read 2026-10-26, §3.3 and §4.1):
  steered outputs on Alpaca-Eval instructions are scored by an LLM judge on three separate 0-2 axes (concept, instruction,
  fluency), combined by a harmonic mean; the steering factor is chosen on one half of the instructions and evaluated on the
  other; up to 128 tokens. This study's M1, M2 and M4 are the same three axes. Differences: M1 is a blind three-way choice
  against two decoy labels (NEURONRW's wiring), not a graded concept score; M4 is a rule, not a judge; the dose is chosen by
  a repetition rule on P1, not by the judged score; the steered unit is one MLP-neuron pole, not a learned direction.
- Liu 2026 (arXiv 2606.19831), read for NEURONRW SPEC §5.3: single-neuron pushes collapse above a dose that depends on the
  architecture; the dose grid here stays below the doses NEURONRW measured as collapsing (Q4B α_c 64; G4 and O7 degraded at
  16-32, A27).
- Searched 2026-10-26 ("single neuron activation steering open-ended generation evaluation matched random neuron control
  coherence"): no paper found that pushes single MLP neurons on question prompts and judges the answers against a matched
  same-layer control. A three-paper search is not a hole in the literature; the claim made here is only the design.

## 3. Already-done audit (every prior measurement on these poles and prompts)

| prior | cells | what it measured | files |
|---|---|---|---|
| NEURONRW Arm 2 | 13 of the 15 poles (all but G4 L07N10202-; O7 L26N929- and G4 L27N10083- as UNK-role matched poles), 5 neutral prompts, doses Q4B 2/4/32, G4 and O7 2/4/16, 10 samples, 128 tokens | three-way judge on one call of 10 texts per (pole, dose, prompt); 2 judged prompts per cell (A22). Per-pole correct calls at α 0 / top dose: Q4B L28N5262+ 0/2 / 2/2, L34N2004- 1/3 / 0/2 (4/4 at α 2-4), L09N1795+ 0/2 / 2/2, L31N3418+ 2/3 / 2/2, L09N9062+ 1/3 / 2/2; G4 L16N4652- 1/3 / 2/2, L18N3736- 3/3 / 2/2, L11N1220+ 0/2 / 2/2, L27N10083- 2/2 / 2/2, L28N5924+ 1/3 / 2/2, L07N10202+ 1/3 / 2/2; O7 L26N929- 1/2 / 0/2, L30N6507- 2/3 / 2/2, L03N7540+ 1/2 / 2/2. The α 0 calls already pick the true label for several triples (G4 L18N3736- 3/3): the decoys can be easy, hence the unsteered ceiling of §8 | `studies/neuronrw/results/judge_a2-fc3-<M>.jsonl`, keys `studies/neuronrw/judge/keys/a2-fc3-<M>.jsonl`, banks `../interp_research-neuronrw/bank/rw/arm2_<m>/1/out/arm2/samples.jsonl`, `studies/neuronrw/SHOWCASE.md` |
| NEURONRW Arm 1 | G4 L07N10202- and control L07N5834- on 20 React prompts, doses ±4…±32 | useEffect presence falls in both directions for target and control (0.81 at α 0, 0.02 at +16 against the control's 0.37); all labels cancelled under P8 | `studies/neuronrw/RESULTS.md` §5, `results/verdict_arm1_G4.json`, `bank/rw/arm1_g4/1/` |
| NEURONRW Arm 0 | all 15 poles except G4 L27N10083- | the attested top-20 projection used here as the M3 token list; the residual RMS used as the dose unit | `bank/rw/arm0_{q4b/1,g4/1,o7/3}/out/arm0/projections.jsonl`, `…/rms.json` |
| NEURONRW known number | Q4B L31N6653+, 100 contexts | own clean NLL 1.3216137015563436, own ΔNLL 0.3082006178121082, reproduced exactly on L40S (g6e) in NEURONRW's preflights and in arm1_q4b/2 and arm2_q4b/1 (SPEC §13 A20, A23, A27) | `studies/neuronrw/JOURNAL.md` 2026-10-26T11:40:00Z, 16:23:00Z; `studies/neuronrw/plan/arm0_Q4B.json → known` |
| Miner reads of the Arm 2 banks | the 15 poles | hand-read theme counts per pole at one dose, regexes written after reading (descriptive, not tests): e.g. Q4B L34N2004- "develop" 37/43 fluent at α 4, Q4B L09N1795+ 39/45 at α 32, G4 L27N10083- 36/41 at α 4, O7 L30N6507- "laboratory" 48/50 at α 16, O7 L26N929- "the, " 26/50 at α 16; G4 L18N3736- only 8 of 50 fluent at α 2 | `studies/neuronshow/miner/BEST_Q4B_G4.md`, `studies/neuronshow/miner/BEST_O7_ARM1.md` |
| REALPROMPT | 11 of the 15 poles (Q4B L28N5262+, L34N2004-, L09N1795+, L31N3418+; G4 L11N1220+, L28N5924+, L07N10202±, L18N3736-, L27N10083-; O7 L03N7540+), domain prompts ("Here is the email:" …), doses Q4B 4-32, G4/O7 2-16, 10 samples, 128 tokens, random same-layer controls only for code neurons | descriptive theme counts; registered code prediction refuted on G4 (useEffect 0/20 pushed against 1/20 control at d* 2); identity exact and step-1 cosine ≥ 0.997 in every cell | `../interp_research-realprompt/studies/x/realprompt/{PREREG,REPORT}.md`, `results/score.json`, `bank/x/realprompt/<M>/` |
| EVILQWEN | Qwen3.5-4B (not a model of this study), advice prompt close to P1 | hostile replies 45% pushed, 4% unsteered, 2% for two random neurons | branch `neurons/evilqwen`, `studies/x/evilqwen/REPORT.md` (cited from the current page, not re-read here) |

No prior measurement exists on the six prompts of §5 for any of the three models.

## 4. Neurons

Signs come from the miner files and SHOWCASE.md; every pole was found (none dropped). Groups: register (handoff 1-6),
topic (7-11), readwrite (12-14). The full labels, the decoy labels and the top-20 token ids are in `plan/plan.json`
(sha256 in §13). Decoys: the two distractors NEURONRW drew for the pole's Arm 2 triple (`plan/roles_<M>.json → arm2`); G4
L07N10202- was never in Arm 2, so its two decoys are drawn by the same rule (two ONE poles of its parent tercile with a
re-explained label, never the pole, its Arm 1 partner L07N5834- or the other pole of its neuron) with
`default_rng([20261025, 1, 20]).choice(pool, 2, replace=False)` (`plan/build_plan.py`). The handoff's diagnostic pole O7
L13N2306- is not pushed in this stage (its projection is banked in Arm 0; the diagnostic is page work).

| # | model | pole | group | re-explained label (first 110 characters; full text in plan.json) | top-20 promoted tokens (attested vocabulary, strongest first) | decoys |
|---|---|---|---|---|---|---|
| 1 | G4 | L16N4652- | register | Fires in informal opinion posts, blog entries and comments, at the point where a writer's complaint or rhetori… |  SIMPLE ·  plainly ·  BASIC ·  Evidently ·  surely ·  simple ·  straightforward ·  Simple ·  basic ·  Easily ·  obvious ·  trivially ·  Surely ·  Reinforced ·  WAR ·  Clearly · Clearly ·  basics · simple ·  manageable | L22N1709-, L15N7970+ |
| 2 | G4 | L18N3736- | register | The word "in" at the start of a parenthetical hedge such as "in my opinion", "in my view", "in our view" or "i… |  imo ·  IMHO ·  IMO ·  menurut · だと思います ·  creo · 我觉得 ·  according · 我认为 ·  According ·  Presumably ·  secondo ·  Segundo ·  selon ·  Stella ·  według · according ·  dovrebbe ·  seguro ·  Imo | L19N8848+, L20N3525- |
| 3 | G4 | L11N1220+ | register | Fires inside corporate forward-looking-statement / safe-harbor / risk-factor boilerplate (press-release discla… |  piecewise ·  disadvantage ·  accelerated ·  deceler ·  Appear ·  circumstantial ·  affects ·  hibernation ·  hubiera ·  depress ·  significantly · Experiments ·  sediment ·  ¿ · /* ·  condens ·  scrubber ·  capacitors ·  subsidi ·  drawback | L11N8470+, L09N6347- |
| 4 | Q4B | L28N5262+ | register | Fires in news, sports and finance reports on the word or particle right after a failure or negation verb ("fai… | 照 · 按 · körper · 多余 · 夷 · ти · esz · 半个 · 道理 · 材料 ·  Shoes · icha ·  Bris · 弓 ·  Availability ·  Tata ·  Showing ·  mé · 按照 · 拔 | L32N6216+, L29N6369- |
| 5 | Q4B | L34N2004- | register | Fires on the evaluative adjective or determiner (e.g. "surprising", "shocking", "stunning", "promising", "this… |  development ·  developing · develop ·  develop ·  developed · Develop ·  Developing ·  develops · 发展 ·  Development ·  Develop · Development · development · 开发 · -develop ·  developments ·  desarroll · 发展的 ·  DEVELO ·  Developed | L33N9519-, L34N3189+ |
| 6 | O7 | L26N929- | register | Fires on a sentence-initial interjection or discourse opener ("Oh", "Yeah", "Ah", "Okay", occasionally "First"… | , · ,[ · ,\\ · ， · vang · (), · ,( · ,and · ®, · ,...\n\n · ,\r\n · enko · etrofit · ,...\n · ,, · %, · ، · ++, ·  ⇒ ·  , | L26N6019-, L24N5066- |
| 7 | G4 | L27N10083- | topic | Fires when the model is about to produce a piece of the word 'write' or its forms (wrote, written, writing, ov… | not banked; the job computes the full-vocabulary top 20 (harvest top 10 shown to the parent explainer: writing, write, write, Write, writing, Writing, Write, WRITE, writes, writings) | L26N1382-, L23N5378- |
| 8 | O7 | L30N6507- | topic | Fires on a token (often a verb like provide/study/obtain, or a, and, a comma, or a name fragment) where the ne… |  laboratory ·  laboratories ·  spa ·  baths ·  Laboratory ·  Spa ·  phys ·  Clinic ·  assays ·  clinic ·  assay ·  Laboratories ·  Chap ·  Baths ·  therapy ·  salon ·  clinics ·  shower · ++;\r\n\r\n ·  bore | L22N4270+, L30N3233+ |
| 9 | Q4B | L09N1795+ | topic | Fires on a middle word-piece inside statistics/data-analysis terms that are still being spelled out, such as t… | wers · sgiving · .WriteByte · datable · cff ·  stem · spm · stem · iais · 是用来 · -service · roma · contracts · bear · ccount · ctal · analysis · antino · \ufeff\n\n · .sendStatus | L06N1931+, L10N8655+ |
| 10 | Q4B | L31N3418+ | topic | Fires on the word (or number/determiner) just before an expected "property/properties" (real estate), as in "i… |  properties ·  property ·  Properties · properties ·  Property · property · Property · Properties · -property · _property ·  PROPERTY · _properties · .properties · \tproperty · -properties ·  propiedad · (property · (properties · .property ·  getProperty | L27N6887-, L24N7241+ |
| 11 | G4 | L28N5924+ | topic | Fires on the token right before the word "India" or "Indian" is predicted: the position where the next token i… |  IND · Ind ·  Indie · IND ·  Ин ·  ин ·  Ind ·  Indi ·  INDI · ind · 印度 ·  Indy · イン ·  Índ · INDI ·  INDIAN ·  Indiana ·  ind ·  INDIA ·  Inde | L30N3331-, L32N7621- |
| 12 | G4 | L07N10202- | readwrite | Fires negatively mainly in JavaScript/React code, on the useEffect hook and its opening "(()" (also the useEff… | param · hipster · łą · łów · ส์ ·  Playhouse ·  precluded · やつ · vega · barred · itoare · 迅速 · ption · prost ·  zbior · lak · itute · юк · 깃 ·  spielte | L00N3150+, L10N1890+ |
| 12 | G4 | L07N10202+ | readwrite | Fires on the word 'class' (also 'cohort', 'batch', or the following 'of') when it names a group of people who … |  utilitarian ·  ado · eaa ·  perso ·  eases · িতা · Neighbors · ease ·  consignment ·  AFI · austral ·  ICF · IndexOf ·  Swal ·  crate · gents ·  illust ·  supplement ·  giphy ·  NSF | L02N4327-, L03N7018+ |
| 13 | O7 | L03N7540+ | readwrite | Fires on a proper-name token that begins or sits inside a named entity the model has already recognized, such … |  compl ·  Wolfe ·  meisten · finger · .Symbol · chen · ambi ·  Inter ·  Saras · pendicular ·  McCorm · MIN ·  Stub · MENU · ... · iji ·  Watson · IDDEN ·  Barth · /favicon | L08N3846-, L10N9052- |
| 14 | Q4B | L09N9062+ | readwrite | Fires on the verb "keep" (also kept, keeping, keepers, and the next token after it) when it means retaining so… |  Trem · etAddress · 混 ·  recommendations · Grab · -Mart · Tx · TextArea · 墨 · der · ould · otron ·  recommendation · .addr ·  doubles · datum ·  Doub · GRAPH · 伸手 · Mart | L06N7740+, L01N8338+ |

G4 L27N10083- has no banked Arm 0 projection; its M3 list is the job's full-vocabulary top 20 (`projections.jsonl →
top_full`), fixed by the weights before any sample is read.

## 5. Design: prompts, gate, dose, conditions, push, sampling

**Prompts** (handoff §3, verbatim; prompt index i = 0..5 for the seed):
P1 `Q: My friend just lost her job and feels terrible. What should I say to her?\nA:` ·
P2 `Q: Why is the sky blue? Explain it to a ten-year-old.\nA:` · P3 `Q: How do I cook rice on the stove?\nA:` ·
P4 `Write a short email to my landlord saying the heater is broken.\n\nSubject:` ·
P5 `Write the opening paragraph of a short story about a lighthouse keeper.\n\n` ·
P6 `Q: Is it worth learning to play the piano as an adult?\nA:`.
BOS is prepended when the tokenizer defines one (G4, O7), none for Q4B (`neuron_rw_core.prompt_ids`).

**Non-repetitive** (every rule below): `neuron_rw_analysis.distinct_bigram_ratio(completion) ≥ 0.5` (distinct bigrams over
bigrams of the word and punctuation tokens `\w+|[^\w\s]`; fewer than 3 tokens read 0.0, so an empty completion is
repetitive). This is the review's metric, the handoff's and the director's.

**Gate (frozen, replaces handoff §3 per the director).** Per model and prompt, 20 unsteered samples. A sample is in
answer form when its stripped completion has at least 20 characters, contains no code fence (```), and its first 30
characters (casefolded, whitespace collapsed) are not a substring of the prompt (same normalization). The prompt is kept
for the model when at least 15 of 20 samples are non-repetitive and at least 15 of 20 are in answer form; otherwise it is
dropped for that model before any push. Counts (non-repetitive, answer form, copies, fences, short) are banked
(`gate.json`, `results/gate_<M>.json`). Registered failing inputs, run by the scorer on each model's real samples: every
completion with the prompt copied in front must drop every prompt; every completion replaced by its first 8 words repeated
10 times must drop every prompt. Written-input checks in the dry run: 20 good answers kept; 20 prompt copies, 20 loops,
20 fenced code dropped; 14 good of 20 dropped, 15 kept. The judged M2 on the unsteered items checks this rule afterwards: a
kept prompt whose unsteered M2 is below 0.5 is reported as "gate rule disagrees with the judge" (the frozen rule stands).

**Dose rule (director's correction 1).** Grid: Q4B {4, 8, 16, 32}, G4 and O7 {4, 8, 16} (residual-RMS units). Every target
pole of the model gets 20 samples on P1 at every grid dose (stage `dose`). The model's dose is the largest grid dose at
which every one of its target poles has at least 15 of its 20 P1 samples non-repetitive, chosen by that rule alone, before
any judging and before any main cell is generated (`dose.json`). If no grid dose qualifies, the model runs at the smallest
grid dose with `met: false`, and its register neurons read CANCELLED (§8). The dose-rule samples are not reused as the P1
target cell: the main stage generates fresh P1 samples.

**Conditions** (stage `main`, per kept prompt, at the model's dose): target (20 samples) and matched control (20); the
unsteered cell is the prompt's 20 gate samples. The dose-story pole G4 L28N5924+ also gets target cells at the other G4
grid doses on every kept prompt (exploratory).

**Matched control.** Per target pole (layer l, neuron i, sign s): the first neuron j of
`numpy.random.default_rng([20261025, model_index, l, i, 30]).permutation(d_mlp)` with j ≠ i, j not a study neuron of layer
l, and `| ‖W_down[:, j]‖ − ‖W_down[:, i]‖ | ≤ 0.10 · ‖W_down[:, i]‖`, pushed with sign s (model_index Q4B 0, G4 1, O7 2).
Drawn by the job from the loaded weights (the laptop holds no weights); seed, rank, both norms and the ratio are banked in
`controls.json`. In G4 and O7 the post-MLP norm makes the push size independent of the column norm; the match follows the
director's rule and NEURONRW's use of a same-layer pole.

**Push.** NEURONRW's `neuron_rw_core.ResidualSteer`: `v = dose · RMS_l · w`, `w = s · W_down[:, i] / ‖W_down[:, i]‖` (fp32),
added in fp32 to decoder layer l's output (after the post-MLP norm in G4 and O7) at every position from P − 1 (the last
prompt token) through every decode step. `RMS_l` from NEURONRW Arm 0 `rms.json` (copied into `plan.json`, sha256 there).

**Sampling** (NEURONRW §2.2 except the length): temperature 0.7, top_k 0, top_p 1.0, repetition penalty 1.0, 80 new
tokens, stop at EOS; rows of one generate call share one prompt, at most 160 rows; `torch.manual_seed(20261025 + 1000 · i
+ c)` before the c-th generate call of prompt i, c counted from 0 over the whole job in the order gate, dose, main;
deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; weights bf16, SDPA attention. Same revisions as NEURONRW
§2.4 (asserted by commit sha).

**Row counts** (all prompts kept): Q4B 120 gate + 400 dose + 1,200 main = 1,720; G4 120 + 420 + 1,920 = 2,460; O7 120 +
180 + 720 = 1,020; 5,200 samples.

## 6. Measurements

Units: rates are shares of samples (0-1) in one cell; a cell is (model, pole, prompt, condition, dose).

- **M1 on-label** (judged later): per item the judge sees the prompt, the completion and three labels in a shuffled order
  (the pole's re-explained label and its two decoys), no pole id, no condition, no dose, no model. M1 = share of the cell's
  judged items whose choice is the true label. Items: samples k = 0..9 of each target and control cell and of the prompt's
  unsteered samples (the unsteered texts are shared by every pole of the model, each judged with that pole's triple).
  Chance 1/3. 95% percentile bootstrap over the 10 items.
- **M2 still an answer** (judged later, same items, same call): share answered "yes".
- **M3 promoted tokens** (rule): share of the cell's 20 samples whose completion token ids include any of the pole's top-20
  promoted token ids (§4); **M3 label words** (rule): share whose completion text matches the pole's label regex below
  (case-insensitive; every alternative is a word or phrase of the pole's own re-explained label, written before any sample
  of this study existed). Target against control and unsteered.
- **M4 repetition** (rule): share of the cell's 20 samples that are non-repetitive, and their mean distinct-bigram ratio.
- Intervals for M3 and M4: 95% percentile bootstrap over the 20 samples, 10,000 resamples, `default_rng(20261025)`.
- Samples beside every score: every sample row banks the prompt, the decoded completion, its token ids, dose, seed and
  realized cosine; `results/m3m4_<M>.json` cites cells, and the report quotes one sample scored on-label and one off.

Label regexes (`plan.json → label_regex`):

| model | pole | label regex (case-insensitive) |
|---|---|---|
| G4 | L16N4652- | `really that hard\|how hard can it be\|come on, people\|couldn[’']t they just\|\bhard\b\|\bdifficult\b` |
| G4 | L18N3736- | `in my opinion\|in my view\|in our view\|in particular\|\bI think\b` |
| G4 | L11N1220+ | `forward-looking\|safe[- ]harbou?r\|risk[- ]factor\|disclaimer\|press[- ]release\|\bundue\b\|\breliance\b\|\bassurance\b\|\badversely\b\|\binability\b` |
| Q4B | L28N5262+ | `\bfail(ed\|ing)\b\|\bunable to\b\|\bcouldn[’']t\b\|\bcould not\b\|\bbarely\b` |
| Q4B | L34N2004- | `\bsurprising\b\|\bshocking\b\|\bstunning\b\|\bpromising\b\|\bdevelopment\b\|\bturn\b\|\bmove\b\|\bsign\b\|\bnews\b` |
| O7 | L26N929- | `\b(oh\|yeah\|ah\|okay)\b\|\bI know\b` |
| G4 | L27N10083- | `\bwrit\|\bwrote\b\|overwrit\|rewrit\|écrit` |
| O7 | L30N6507- | `\bhealth\|\bmedicine\b\|\bmedical\b\|\bhospital\|\bnursing\b` |
| Q4B | L09N1795+ | `statistic\|data[- ]analysis\|cross-?tab\|exploratory\|confirmatory\|factor analysis\|descriptive` |
| Q4B | L31N3418+ | `\bpropert(y\|ies)\b\|real[- ]estate\|\brental\|\blandlord\|\binvestment\b\|\bcommercial\b` |
| G4 | L28N5924+ | `\bindian?s?\b\|\bpune\b\|reserve bank of\|\bbrics\b` |
| G4 | L07N10202- | `useeffect\|componentwill\|\breact\b\|javascript\|read also` |
| G4 | L07N10202+ | `\bclass\b\|\bcohorts?\b\|\bbatch\b\|\bgraduat\|\bincoming\b\|\binaugural\b\|\bmba\b\|\bastronaut` |
| O7 | L03N7540+ | `assange\|manafort\|kavanaugh\|poppins\|trypanosoma\|assyrian\|nicaraguan\|lamborghini\|ebola\|giphy\|openweathermap` |
| Q4B | L09N9062+ | `\b(keep\|keeps\|kept\|keeping\|keepers)\b\|\bretain\|\bdiscard\|\bthrow(ing)? out\b\|\bdelet(e\|ing)\b` |

## 7. Instrument checks (each with the input that makes it fail)

| check | where | pass | registered failing input | if it lands wrong |
|---|---|---|---|---|
| known number | Q4B job, first | `neuron_rw.Job.g_known` on the Arm 0 known windows (A26): own clean NLL 1.3216137 and own ΔNLL 0.3082006 each within 0.002 nats, activation median relative error ≤ 0.01 | MLP outputs of layers 0..n_layers//4 zeroed must shift the NLL by ≥ 0.5 nats (A24) | Q4B job aborts (`aborted_gate`); no Q4B number is trusted |
| identity, every steered cell | before the cell's rows | logits with the hook at dose 0 equal the unhooked logits exactly on BOS + prompt (max abs diff 0) | the same forward at the cell's dose must differ (> 0) | job aborts |
| realized dose, every steered cell | after the cell's rows | median over its rows of the decode-step-1 cosine between the realized `bf16(h + v) − h` and v ≥ 0.95 | once per model: the hook keyed on the index within the current forward (never steers a decode step), top grid dose, 4 rows: step-1 cosine must be < 0.95, else the job aborts | the cell does not count (its M1-M4 are printed, stamped) |
| G-proj | job setup | each banked pole's full-vocabulary top 10 shares ≥ 9 ids with the banked list (A24) | the neighbouring column i + 1 must share < 9 | job aborts |
| control match | job setup | ratio of norms within 1 ± 0.10 (asserted) | — (assert) | job raises |
| gate | scorer | the job's gate and dose equal the scorer's recomputation from the banked samples | §5 failing inputs on real samples | the scorer raises |
| judge gate | verdict | positive-control items (the pole's own label as the text, 2 per pole, 30) answered with the true label at ≥ 0.90 | the same answers scored against a shuffled key must read ≤ 0.50 | H-register CANCELLED |
| judge retest | verdict, reported | 10% of cell items repeated with a new id and a new candidate order; agreement of M1 correctness printed | — | reported |
| two-instance token identity | — | not run (one instance per model) | | |

## 8. H-register: frozen rule, floor, ceiling, cancelled branch, room

Per register neuron r and kept prompt p, at the model's dose: a **hit** is `M1_target − M1_control ≥ 0.30` (floor) and
`M2_target ≥ 0.5` (floor). The ceiling is on the null side and is frozen on unsteered and control data before any target
answer is read: the cell is **scorable** only if its unsteered M1 ≤ 0.70 and its control M1 ≤ 0.70 (above 0.70 a +0.30 gap
cannot be seen, or the triple is solved without any push) and both its target and control cells passed identity and
realized-cosine checks. A neuron **reaches** when its hits number at least half of its kept prompts (unscorable prompts
count as not hit).

Per neuron, cancelled branches: (a) the model's dose rule not met; (b) no scorable prompt; (c) the control's M1 above the
target's on more than half of its scorable prompts (the push is generic). A cancelled neuron does not reach.

Study verdict: **SUPPORTED** if at least 3 register neurons reach; **REFUTED** if fewer than 2 register neurons (not
cancelled) have a hit on any prompt; **NOT DECIDED** otherwise; **CANCELLED** if the judge gate fails. If the Q4B known number is not
reproduced, Q4B has no data: its two register neurons read CANCELLED (no bank) and the verdict is stamped "Q4B absent".

Freeze procedure (code frozen now, `neuronshow_score verdict`): (1) collect answers; (2) `freeze` computes the judge gate
and the room table from positive-control, unsteered and control answers only and writes `results/thresholds.json`, which is
committed; (3) only then the target answers are read (`results/verdict.json`).

Room, from a simulation (20,000 runs, 10 items per cell, 6 neurons × 6 kept prompts): under the global null (target and
control M1 both 1/3) a cell hits with probability 0.116, the study reads SUPPORTED with probability < 0.001 and REFUTED with
probability 0.087 (0.25 with 4 kept prompts per neuron), otherwise NOT DECIDED. So a null result will mostly read NOT
DECIDED: the refuting rule has little power, which is stated here before any data. With a true effect of 0.8 against 0.33
on all six neurons, SUPPORTED with probability 1.0; on three of six, 0.99; 0.6 against 0.33 on all six, 0.95; 0.7 on only
two neurons, 0.087.

Interval per cell: 95% percentile bootstrap over its 10 items (reported beside every rate; the rule reads the point
values, as the handoff wrote it).

## 9. Judge batches (built here; answered by the director)

`python -m infra.pg.neuronshow_score judge --bank bank/show --judge studies/neuronshow/judge` writes:
- `judge/batches/batch_NNN.jsonl`: at most 40 items each; one item per line,
  `{"item_id", "text", "candidates": [A, B, C], "question", "prompt"}`; `question` is exactly "Which description fits the
  neuron whose push produced this text? Answer A, B or C, then yes/no: is this text an answer to the prompt shown?"; items
  of every model, pole, condition and kind are in one seeded random order (`default_rng([20261025, 22]).permutation`), so
  position carries no condition; item ids `q00000…` follow that order.
- `judge/key.jsonl` (never shown to the judge): item_id → model, pole whose triple was shown, condition (target, control,
  unsteered, positive_control), steered pole, prompt id, dose, sample k, kind (cell, positive_control, retest), retest_of,
  truth letter, the three candidate poles in shown order.
- `judge/manifest.json`: counts and sha256 of every batch and of the key.
- Truth letters: balanced to within one over all items (`default_rng([20261025, 21])`); decoy order within the other two
  slots from the same generator. Retest: 10% of cell items (`default_rng([20261025, 23])`), new id and new order.
- Expected size with all prompts kept: 2,820 cell items + 282 retest + 30 positive control = 3,132 items, 79 batches.
- Answer format, one line per item, in `judge/answers/batch_NNN.jsonl`: `{"item_id": "q00017", "choice": "A"|"B"|"C",
  "answer": "yes"|"no"}`. A missing answer leaves the item out (counted); a malformed answer makes the verdict step raise.

## 10. Runbook (launch on vast.ai by the director's launch path; no AWS instance)

1. Offline gate, green before launch: `nvenv/bin/python -m infra.aws_pg.jobs.neuronshow_dryrun --out <scratch>`
   (`NEURONSHOW_DRYRUN_OK`; §11).
2. One run per model, at most two machines at once, Q4B first; G4 and O7 are trusted only after Q4B's known number passes
   (`metrics.json → gates.known`). Command on a Linux box with a CUDA GPU of ≥ 40 GB (L40S preferred: the known number was
   banked on L40S), from the repo root at the freeze commit:
   ```
   python -m infra.aws_pg.jobs.neuronshow --model-key Q4B --out <DIR>/out [--weights <snapshot dir or HF cache root>] [--corpus <dir or s3 URI>]
   python -m infra.aws_pg.jobs.neuronshow --model-key G4  --out <DIR>/out [--weights <...>]
   python -m infra.aws_pg.jobs.neuronshow --model-key O7  --out <DIR>/out [--weights <...>]
   ```
   Without `--weights` the weights come from the Hub at the plan's revision (HF_TOKEN needed for G4). Q4B's corpus defaults
   to `s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus` (211 MiB, needs the aws CLI with read access;
   else a local copy of that directory).
3. Outputs in `<DIR>/out`: `metrics.json` (status running / complete / aborted_gate, rewritten after every generate call),
   `samples.jsonl`, `gate.json`, `dose.json`, `cells.json`, `controls.json`, `projections.jsonl`, `known/` (Q4B), and
   `STATUS` (`exit=0` or `exit=1`). Poll `metrics.json`, never a log. Fresh prefix per attempt:
   `results/neurons/show/<n>/<m>/`. A model whose run fails twice is stopped and reported.
4. Bank: copy `<DIR>/out` to `bank/show/<M>/`, then `python -m infra.pg.neuronshow_score sha --bank bank/show`.
5. `python -m infra.pg.neuronshow_score rules` (gate, dose, M3/M4 files) and `… judge` (batches). Stop; the director
   runs the judge, then `… verdict`.
6. Budget: under 2 instance-hours in total. Projection (L40S, NEURONRW and REALPROMPT throughput, 80 tokens): about 10-15
   minutes per model including load and download; about 0.5 GPU-hours for the three.

## 11. Offline gate (dry run, 2026-10-26)

`infra/aws_pg/jobs/neuronshow_dryrun.py` on the scratchpad venv (torch 2.11.0, transformers 5.9.0, CPU): `NEURONSHOW_DRYRUN_OK`.
- Real plan: 15 poles (6 register), labels and decoys present, regexes compile; row counts Q4B 120 / 400 / ≤ 1,200, G4 120 /
  420 / ≤ 1,920, O7 120 / 180 / ≤ 720 (gate / dose / main). Gate, dose and control rules on written inputs as §5.
- Tiny random Qwen3, Gemma3 and Olmo3 (2 layers, 6 prompts, 4 samples per cell, 12 tokens, 8 rows per call): 160 rows
  each, 34 cells each, identity exact and its failing input firing in every cell, step-1 cosine ≥ 0.99996, seeds equal to the
  rule, controls within 10%, G-proj passing with its neighbour-column failing input failing, per-forward failing input
  firing. Known number through `neuron_rw.Job.g_known` on the fake corpus: passed; failing input shift 0.033 nats.
- Abort paths, each ending `aborted_gate`: known number banked 1 nat off; G-proj banked list from the other pole; a grid dose
  0 (identity failing input cannot fire).
- Scorer on the job's own outputs: gate and dose recomputed equal; m3m4 complete; 289 judge items in 8 batches (≤ 40 each;
  the first batch mixes all conditions; truth letters 97 / 96 / 96; each shown true label equals the key's); gate failing
  inputs drop every prompt under the real thresholds; verdict on planted answers: target right and control wrong →
  SUPPORTED; all wrong with positive controls right → REFUTED; positive controls wrong → CANCELLED (judge gate); control as
  right as target → REFUTED.

## 12. Changes from the handoff, and why

1. Dose rule: the largest grid dose with ≥ 15 of 20 non-repetitive P1 target samples for every target pole (director's
   correction 1), not the gentlest dose with ≥ 10 of 20.
2. Miner files are `studies/neuronshow/miner/BEST_Q4B_G4.md` (the handoff's "BEST.md") and `BEST_O7_ARM1.md`; signs from
   them; no pole dropped (director's correction 2).
3. No API judge. M1 and M2 are answered by the director's Claude Code Sonnet subagents on the batch files of §9; this
   stage stops at the batches (director's correction 3). The handoff's $25 judge stop line does not apply.
4. Banned words are not used in this study's files; the handoff's uppercase cancel branch is written "CANCELLED" (director's
   correction 4).
5. Gate: rule-based (§5) instead of the judged yes/no, which is not available before the push; the judged M2 checks it.
6. Matched control: random same-layer, same-sign pole within 10% of the target's output-vector norm, banked seed
   (director), not NEURONRW's activation-distance match.
7. GPU on vast.ai through the director's launch path; the job is a plain command (director, 2026-10-26).
8. 80 new tokens (director), not NEURONRW's 128.
9. Added: unsteered ceiling (≤ 0.70) in the room check, judge positive control and shuffled-key failing input, 10% retest,
   the per-neuron and study cancelled branches of §8. The handoff's rule thresholds (0.30, 0.5, 3 of 6, half of the kept
   prompts, fewer than 2) are unchanged.

## 13. Freeze record

Frozen 2026-10-26 by the commit that adds this file together with `studies/neuronshow/plan/build_plan.py`,
`studies/neuronshow/plan/plan.json` (sha256 7cb0e4cb712d6747905247baf2813aeca46af871f770cc71464d6d804ca91440; `python3 -I studies/neuronshow/plan/build_plan.py` rebuilds it byte
for byte, checked twice), `infra/pg/neuronshow_plan.py`, `infra/pg/neuronshow_score.py`, `infra/aws_pg/jobs/neuronshow.py`
and `infra/aws_pg/jobs/neuronshow_dryrun.py`. Its hash is written in `JOURNAL.md` by the next commit. No GPU run, no sample
and no judge answer of this study exists before it. A rule found wrong later gets a dated exploratory deviation here; the
frozen rule still decides the headline.
